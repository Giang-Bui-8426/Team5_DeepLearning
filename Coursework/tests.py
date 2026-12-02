"""CNN-Transformer checks; every training/inference fixture uses temporary outputs."""
import contextlib,io,json,shutil,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import train, Predict
from data import load_data,make_loaders,prediction_frame,TASK,FIRST_TARGET
from metrics import sha256,write_json,measure,group_metrics
from model import CNNTransformerRegressor,CNNTransformerClassifier

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.data=load_data(train.ROOT/"data")
    def fixture(self):
        d=self.data
        return dict(d,frame=d["frame"].iloc[:480].copy(),x=d["x"][:480],y=d["y"][:480],delta=d["delta"][:480],train_end=400,val_end=480)
    def test_shapes_gradients_and_pooling(self):
        model=CNNTransformerRegressor(num_features=10).eval();x=torch.randn(3,12,10)
        self.assertEqual(model.cnn(x.transpose(1,2)).shape,(3,64,6))
        y,attention=model(x,return_attention=True)
        self.assertEqual(y.shape,(3,1));self.assertFalse(hasattr(model,"classifier"))
        y.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with torch.inference_mode():torch.testing.assert_close(y,model(x),rtol=1e-5,atol=1e-6)
        for a in attention:
            self.assertEqual(a.shape,(3,4,6,6));torch.testing.assert_close(a.sum(-1),torch.ones(3,4,6))
        with self.assertRaises(ValueError):model(torch.randn(2,12,34))
    def test_classifier_and_losses(self):
        x=torch.randn(3,12,10);model=CNNTransformerClassifier().eval()
        logits=model(x);self.assertEqual(logits.shape,(3,3));self.assertFalse(hasattr(model,'regressor'))
        logits.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        y=torch.tensor([0,1,2]);weights=torch.tensor(self.data['class_weights'],dtype=torch.float32)
        n,d=train.loss_terms(logits,y,dict(loss='weighted_ce'),weights)
        torch.testing.assert_close(n.sum()/d.sum(),torch.nn.functional.cross_entropy(logits,y,weight=weights))
        n,d=train.loss_terms(logits,y,dict(loss='focal',gamma=2.),weights)
        ce=torch.nn.functional.cross_entropy(logits,y,reduction='none')
        torch.testing.assert_close(n/d,(1-torch.exp(-ce))**2*ce)
        reg=CNNTransformerRegressor(num_features=10)
        self.assertTrue(all(a is not b for a,b in zip(model.parameters(),reg.parameters())))
    def test_data_and_delta(self):
        from data import class_labels
        np.testing.assert_array_equal(class_labels([0,49,-50,199,200,-200]),[0,0,1,1,2,2])
        d=self.data;tr,_,val,_=make_loaders(d)
        self.assertEqual(d['class_counts'],[11825,1234,599])
        frequency=np.asarray(d['class_counts'])/sum(d['class_counts'])
        self.assertAlmostEqual(float(frequency@d['class_weights']),1)
        _,_,cv,_=make_loaders(d,task='classification')
        self.assertEqual(len(cv.dataset.tensors),2);self.assertEqual(cv.dataset.tensors[1].dtype,torch.int64)
        self.assertEqual(len(tr.dataset),13658);self.assertEqual(len(val.dataset),2960)
        self.assertEqual(len(val.dataset.tensors),4)
        np.testing.assert_array_equal(val.dataset.tensors[0][0],d["x"][13802:13814])
        np.testing.assert_allclose(d["x"][144:13814].mean(0),0,atol=1e-5)
        f=prediction_frame(d,dict(delta=d["delta"][13814:16774]))
        self.assertEqual(measure(f.target,f.prediction)["mae"],0)
        np.testing.assert_allclose(d["y"][FIRST_TARGET:13814].mean(),0,atol=1e-6)
        self.assertFalse(any(c.startswith("class_") for c in f))
        g=group_metrics(f,d["frame"].T6.to_numpy()[:13814])
        self.assertEqual(g.query("kind=='event_class' and method=='model'").n.sum(),2960)
    def test_resume_exact_and_early_stop(self):
        for run in (train.Config_parameter[0],train.Config_parameter[2]):
            with self.subTest(run=run['name']):self.check_resume(run)
    def check_resume(self,run):
        config={**train.DEFAULTS,**run,"epochs":2}
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            root=Path(folder);d=self.fixture()
            if config['num_features']==35:
                full=load_data(train.ROOT/'data',num_features=35)
                d=dict(full,frame=full['frame'].iloc[:480].copy(),x=full['x'][:480],y=full['y'][:480],delta=full['delta'][:480],train_end=400,val_end=480)
            train.run_training(config,d,root/"full",torch.device("cpu"))
            original=train.train_epoch;calls=0
            def stop(*a,**kw):
                nonlocal calls
                calls+=1
                if calls==2:raise KeyboardInterrupt()
                return original(*a,**kw)
            with patch.object(train,"train_epoch",side_effect=stop):
                with self.assertRaises(KeyboardInterrupt):train.run_training(config,d,root/"resume",torch.device("cpu"))
            train.run_training(config,d,root/"resume",torch.device("cpu"),resume=True)
            states=[torch.load(root/p/"checkpoints"/config["name"]/"last.pt",weights_only=False) for p in ("full","resume")]
            for k,v in states[0]["model_state_dict"].items():torch.testing.assert_close(v,states[1]["model_state_dict"][k],rtol=0,atol=0)
            with patch.object(train,"train_epoch",side_effect=AssertionError("must skip")):train.run_training(config,d,root/"full",torch.device("cpu"))
            h=train.run_training(dict(config,epochs=5,lr=0.,patience=1),d,root/"stop",torch.device("cpu"))
            self.assertEqual(h["status"],"early_stopped");self.assertEqual(h["best_epoch"],1);self.assertEqual(len(h["epochs"]),2)
    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_amp(self):
        model=CNNTransformerRegressor(num_features=10).cuda();optimizer=torch.optim.AdamW(model.parameters());amp=torch.amp.GradScaler("cuda")
        with contextlib.redirect_stdout(io.StringIO()):m,_=train.train_epoch(model,make_loaders(self.fixture())[0],optimizer,amp,torch.device("cuda"),0,1.)
        self.assertTrue(np.isfinite(m["loss"]))
    def test_train_predict_and_reports(self):
        from PredictReport import build_report
        from TrainReport import embedded_data
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            root=Path(folder);fixture=root/"source";data=fixture/"data";data.mkdir(parents=True);output=root/"output"
            for p in train.ROOT.glob("*.py"):shutil.copy2(p,fixture/p.name)
            self.data["frame"].iloc[:3000].to_csv(data/"energydata_complete.csv",index=False)
            splits={name:dict(start_row=a,end_row_exclusive=b,rows=b-a) for name,a,b in [("train",0,2880),("val",2880,2960),("test",2960,3000)]}
            write_json(data/"splits.json",dict(csv_sha256=sha256(data/"energydata_complete.csv"),splits=splits))
            (fixture/"reports").mkdir(exist_ok=True)
            rf=json.loads((train.ROOT/"reports/eda_rf_feature_importance.json").read_text(encoding="utf-8"))
            rf.update(csv_sha256=sha256(data/"energydata_complete.csv"),split_sha256=sha256(data/"splits.json"))
            write_json(fixture/"reports/eda_rf_feature_importance.json",rf)
            with patch.object(train,"ROOT",fixture),patch.object(train,"DEFAULTS",dict(train.DEFAULTS,epochs=1)),patch.object(sys,"argv",["train.py","--output-root",str(output),"--device","cpu"]):train.main()
            with patch.object(Predict,"ROOT",fixture):
                Predict.run_test(output,torch.device("cpu"))
                with patch.object(Predict,"infer",side_effect=AssertionError("test cache must skip")):Predict.run_test(output,torch.device("cpu"))
                self.data["frame"].iloc[:156].to_csv(root/"history.csv",index=False)
                Predict.predict_csv(output,root/"history.csv",root/"forecast.csv",torch.device("cpu"))
            html,pdf=build_report(output)
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            report,_=embedded_data(output/'reports/regression_results.html');self.assertEqual(len(report['runs']),1);self.assertEqual(len(report['attention']),5)
            classifier,_=embedded_data(output/'reports/classification_results.html');self.assertEqual(len(classifier['runs']),2)
            self.assertIn('iframe',html.read_text(encoding='utf-8'))
            with patch.object(Predict,'ROOT',fixture):
                Predict.run_test(output,torch.device('cpu'),'classification')
                with patch.object(Predict,'infer',side_effect=AssertionError('cache must skip')):Predict.run_test(output,torch.device('cpu'),'classification')
                Predict.predict_csv(output,root/'history.csv',root/'classes.csv',torch.device('cpu'),'classification')
            _,class_pdf=build_report(output,'classification');self.assertTrue(class_pdf.read_bytes().startswith(b'%PDF'))
            self.assertNotEqual(class_pdf,pdf)
            for kind in ('classification','regression'):
                self.assertTrue((output/'reports'/('selection_'+kind+'.json')).exists())
            reg_hash=sha256(output/'checkpoints/cnn_regression/best.pt')
            train.restart_runs(output,[{**train.DEFAULTS,**c} for c in train.Config_parameter],'cnn_focal')
            self.assertEqual(sha256(output/'checkpoints/cnn_regression/best.pt'),reg_hash)
            self.assertTrue((output/'reports/selection_regression.json').exists())
            predictions=pd.read_csv(output/"reports/test/regression/cnn_regression/predictions.csv")
            self.assertEqual(len(predictions),40);np.testing.assert_allclose(predictions.prediction,predictions.persistence+predictions.delta_prediction)
            metrics=pd.read_csv(output/"reports/test/regression/metrics.csv")
            measured=metrics[metrics.method.eq("cnn_regression") & metrics.split.eq("test")].iloc[0]
            physical_mse=float(np.square(predictions.prediction-predictions.target).mean())
            self.assertAlmostEqual(measured.mse_wh2,physical_mse,places=7)
            self.assertAlmostEqual(measured.rmse,np.sqrt(physical_mse),places=7)
            with np.load(output/"reports/test/regression/attention/cnn_regression/weights.npz") as archive:
                weights={key:archive[key] for key in archive.files}
            np.testing.assert_array_equal(weights["lags"],[1.5,3.5,5.5,7.5,9.5,11.5]);self.assertEqual(weights["mean"].shape,(2,4,6))

if __name__=="__main__":unittest.main(verbosity=2)
