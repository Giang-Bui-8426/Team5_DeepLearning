"""Evaluate independent CNN-Transformer classification or regression; no training."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metrics import compatible_config, task_of, group_metrics, largest_errors, measure, selection_score, sha256, timestamp, write_json
from model import CNNTransformerClassifier, CNNTransformerRegressor, CNNTransformerGuidedRegressor, CNNLSTMClassifier, CNNLSTMGuidedRegressor
from data import TASK, TARGET_SCHEMA, CLASS_SCHEMA, FIRST_TARGET, transform_features

ROOT = Path(__file__).resolve().parent



def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved["config"]
    kind=task_of(config)
    if config.get('target_schema')!=(CLASS_SCHEMA if kind=='classification' else TARGET_SCHEMA):
        raise ValueError('Checkpoint target schema mismatch')
    cls=CNNTransformerGuidedRegressor if config.get('guided') else CNNTransformerClassifier if kind=='classification' else CNNTransformerRegressor
    if config['model']=='cnn_lstm':
        cls=CNNLSTMGuidedRegressor if config.get('guided') else CNNLSTMClassifier
    keys=('num_features','window','d_model','num_layers','dropout','cnn_kernel') if config['model']=='cnn_lstm' else ('num_features','window','d_model','n_heads','num_layers','dim_ff','dropout','cnn_kernel')
    model=cls(**{k:config[k] for k in keys})
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval(), saved


def features(frame, saved):
    return transform_features(frame,saved["feature_names"],saved["scaler"])


def windows(values, rows, window):
    rows = np.asarray(rows, dtype=int)
    if not len(rows) or rows.min() < window or rows.max() > len(values):
        raise ValueError("Không đủ lịch sử trước target")
    return values[rows[:, None] - np.arange(window, 0, -1)[None, :]].copy()


@torch.inference_mode()
def infer(model, x, scaler, device):
    if not np.isfinite(x).all():raise ValueError('Nonfinite input history')
    if isinstance(model,(CNNTransformerClassifier,CNNLSTMClassifier)):
        return np.concatenate([model(torch.from_numpy(x[i:i+256]).to(device)).softmax(-1).cpu().numpy() for i in range(0,len(x),256)])
    deltas = []
    for offset in range(0,len(x),256):
        delta=model(torch.from_numpy(x[offset:offset+256]).to(device))
        deltas.append(delta.cpu().numpy().reshape(-1))
    return dict(delta=np.concatenate(deltas).astype(np.float64)*scaler["delta_std"]+scaler["delta_mean"])


@torch.inference_mode()
def attention_summary(model, x, device, probe=1480):
    if not 0 <= probe < len(x):
        raise ValueError("Probe attention ngoài cohort")
    total, heatmap, predictions = None, None, []
    maximum_difference = 0.0
    for offset in range(0, len(x), 256):
        batch = torch.from_numpy(x[offset:offset+256]).to(device)
        normal = model(batch)
        prediction,weights = model(batch, return_attention=True)
        torch.testing.assert_close(normal, prediction, rtol=1e-5, atol=1e-6)
        maximum_difference = max(maximum_difference, (normal - prediction).abs().max().item())
        predictions.append(normal.cpu().numpy().reshape(-1))
        array = np.stack([w.cpu().numpy() for w in weights])
        np.testing.assert_allclose(array.sum(-1), 1, rtol=1e-5, atol=1e-6)
        summed = array[:, :, :, -1, :].astype(np.float64).sum(axis=1)
        total = summed if total is None else total + summed
        if offset <= probe < offset + len(batch):
            heatmap = array[:, probe-offset].copy()
    return total / len(x), heatmap, np.concatenate(predictions), maximum_difference


def prediction_frame(frame, rows, prediction):
    from data import prediction_frame as assemble
    rows=np.asarray(rows,dtype=int)
    if not np.array_equal(rows,np.arange(rows[0],rows[-1]+1)):
        raise ValueError("Require contiguous target rows")
    return assemble(dict(frame=frame),prediction,start=int(rows[0]),end=int(rows[-1]+1))


def validate_artifacts(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("task") != TASK or manifest.get("status") != "completed":
        raise ValueError("Bộ test chưa hoàn tất hoặc thuộc thiết kế khác")
    for filename, digest in manifest["artifact_hashes"].items():
        path = folder / filename
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Artifact thiếu hoặc sai hash: {filename}")
    return manifest


def registered_models(output,task='regression'):
    reports=output/'reports'
    manifest=json.loads((reports/'run_manifest.json').read_text(encoding='utf-8'))
    selection=json.loads((reports/('selection_'+task+'.json')).read_text(encoding='utf-8'))
    configs=[c for c in manifest['runs'] if task_of(c)==task]
    if manifest.get('task')!=TASK or not configs or selection['fingerprint']!=manifest['fingerprint']:
        raise ValueError('Missing task selection or mismatched fingerprint')
    from data import load_data,make_loaders
    from train import evaluate
    data=load_data(ROOT/'data');runs=[]
    if data['fingerprint']!=manifest['fingerprint']:raise ValueError('Dataset/RF changed')
    for c in configs:
        data=load_data(ROOT/"data",num_features=c["num_features"])
        name=c['name'];history_path=reports/name/'history.json'
        h=json.loads(history_path.read_text(encoding='utf-8'));path=output/'checkpoints'/name/'best.pt'
        if h['status'] not in ('completed','early_stopped') or not compatible_config(h['config'],c) or h['fingerprint']!=manifest['fingerprint'] or sha256(path)!=h['checkpoint_sha256']:
            raise ValueError('Invalid training artifacts: '+name)
        model,saved=load_model(path,torch.device('cpu'))
        if saved['fingerprint']!=data['fingerprint'] or saved['feature_names']!=data['features'] or any(saved['scaler'][k]!=data['scaler'][k] for k in saved['scaler']):raise ValueError('Checkpoint preprocessing mismatch')
        if saved['source_hashes']!=h['source_hashes'] or not compatible_config(saved['config'],c):raise ValueError('Checkpoint provenance mismatch')
        _,_,val,_=make_loaders(data,task=task)
        metric,pred=evaluate(model,val,torch.device('cpu'),data['scaler'],config=c,weights=torch.tensor(data['class_weights'],dtype=torch.float32))
        keys=('accuracy','f1') if task=='classification' else ('mae','rmse')
        if any(not np.isclose(metric[k],h['validation_metrics'][k],rtol=1e-5,atol=1e-5) for k in keys):raise ValueError('Validation does not reproduce saved checkpoint')
        csv=pd.read_csv(reports/name/'validation_predictions.csv')
        if not np.array_equal(csv.row,np.arange(data['train_end'],data['val_end'])):raise ValueError('Validation cohort changed')
        expected=csv[['p0','p1','p2']].to_numpy() if task=='classification' else csv.delta_prediction.to_numpy()
        np.testing.assert_allclose(pred if task=='classification' else pred['delta'],expected,rtol=1e-5,atol=1e-3)
        filenames=['validation_predictions.csv']+(['group_metrics.csv','examples.csv'] if task=='regression' else [])
        runs.append(dict(name=name,config=c,checkpoint_sha256=sha256(path),best_epoch=h['best_epoch'],feature_names=h['feature_names'],scaler=h['scaler'],history_sha256=sha256(history_path),validation_hashes={f:sha256(reports/name/f) for f in filenames}))
    chosen=next(r for r in runs if r['name']==selection['run'])
    if chosen['checkpoint_sha256']!=selection['checkpoint_sha256'] or sha256(output/'checkpoints'/('checkpoint_best_'+task+'.pt'))!=selection['checkpoint_sha256']:raise ValueError('Task selection mismatch')
    return selection,manifest['fingerprint'],runs


def _test_regression(output, device):
    selection, fingerprint, runs = registered_models(output)
    if sha256(ROOT / "data/energydata_complete.csv") != fingerprint["csv_sha256"] or sha256(
            ROOT / "data/splits.json") != fingerprint["split_sha256"]:
        raise ValueError("Dữ liệu/split khác training")
    rf=ROOT/"reports/eda_rf_feature_importance.json"
    metadata=json.loads(rf.read_text(encoding="utf-8"))
    data_features=[r["feature"] for r in sorted(metadata["ranking"],key=lambda r:r["rank"])[:10]]
    if sha256(rf)!=fingerprint["rf_sha256"]:raise ValueError("RF ranking changed")
    identity = dict(task=TASK, kind='regression', fingerprint=fingerprint, selection=selection, runs=runs,
                    inference_sha256=sha256(Path(__file__)))
    folder = output / "reports/test/regression"
    if (folder / "manifest.json").exists():
        old = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if old.get("task") == TASK:
            if old.get("identity") != identity:
                raise ValueError("Bộ test hiện có khác checkpoint/source; không tự chạy lại")
            validate_artifacts(folder)
            print("Bộ test hợp lệ đã có: bỏ qua inference.", flush=True)
            return folder
    if folder.exists() and any(folder.iterdir()):raise ValueError('Existing test artifacts are incompatible; use another output root')
    folder.mkdir(parents=True, exist_ok=True)
    locked = dict(task=TASK, identity=identity, status="running", locked_at=timestamp(),
                  environment=dict(device=str(device), torch=torch.__version__, precision="FP32"))
    write_json(folder / "manifest.json", locked)
    split = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))["splits"]
    raw = pd.read_csv(ROOT / "data/energydata_complete.csv")
    train_end = split["train"]["end_row_exclusive"]
    val_rows = np.arange(split["val"]["start_row"], split["val"]["end_row_exclusive"])
    test_rows = np.arange(split["test"]["start_row"], split["test"]["end_row_exclusive"])
    if len(raw) != split["test"]["end_row_exclusive"] or len(test_rows) != split["test"]["rows"]:
        raise ValueError("Cohort test không đúng đặc tả")
    train_temperature = raw.T6.to_numpy()[:train_end]
    metrics, grouped, examples = [], [], []
    try:
        for run in runs:
            name, config = run["name"], run["config"]
            path = output / "checkpoints" / name / "best.pt"
            model, saved = load_model(path, device)
            if saved["feature_names"] != run["feature_names"] or saved["scaler"] != run["scaler"]:
                raise ValueError("Feature order/scaler không khớp training")
            frame, values = features(raw, saved)
            from data import candidate_features
            expected_features=data_features if config['num_features']==10 else [c for c in candidate_features(raw) if c not in ('T_inside_mean','RH_inside_mean')]
            if saved['feature_names']!=expected_features:raise ValueError('Input feature order changed')
            prediction = infer(model, windows(values, test_rows, config["window"]), saved["scaler"], device)
            test = prediction_frame(frame, test_rows, prediction)
            destination = folder / name
            destination.mkdir(exist_ok=True)
            test["checkpoint_epoch"],test["checkpoint_sha256"]=saved["epoch"],run["checkpoint_sha256"]
            test.to_csv(destination / "predictions.csv", index=False)
            validation = pd.read_csv(output / "reports" / name / "validation_predictions.csv")
            if not np.array_equal(validation.row, val_rows):
                raise ValueError("Cohort validation lưu trước không khớp")
            for split_name, data in [("validation", validation), ("test", test)]:
                for method, column in [(name, "prediction"), ("persistence", "persistence")]:
                    if method == "persistence" and name != runs[0]["name"]:
                        continue
                    measured = measure(data.target,data[column])
                    measured["mse_wh2"] = measured["rmse"]**2
                    persistence = measure(data.target, data.persistence)
                    metrics.append(dict(split=split_name, method=method,
                        window=config["window"] if method != "persistence" else None,
                        selected=method == selection["run"], score=selection_score(measured, persistence),
                        mae_gain=100*(1-measured["mae"]/persistence["mae"]),
                        rmse_gain=100*(1-measured["rmse"]/persistence["rmse"]), **measured))
                groups = group_metrics(data, train_temperature)
                groups["method"] = groups.method.replace({"model": name})
                grouped.append(groups.assign(split=split_name, run=name, window=config["window"]))
                worst = largest_errors(data)
                worst["prediction"] = np.where(worst.method.eq("persistence"), worst.persistence, worst.prediction)
                worst["method"] = worst.method.replace({"model": name})
                examples.append(worst.assign(split=split_name, run=name, window=config["window"]))
            print(f"{name}: test N={len(test)} MAE={measure(test.target, test.prediction)['mae']:.3f} Wh; checkpoint giữ nguyên.", flush=True)
            if config["model"] == "cnn_transformer":
                probe=min(1480,len(val_rows)-1)
                mean, heatmap, z, difference = attention_summary(model, windows(values, val_rows, config["window"]), device,probe=probe)
                wh = frame.Appliances.to_numpy()[val_rows-1]+z.astype(np.float64)*saved["scaler"]["delta_std"]+saved["scaler"]["delta_mean"]
                np.testing.assert_allclose(wh, validation.prediction, rtol=1e-5, atol=1e-3)
                attention_dir = folder / "attention" / name
                attention_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(attention_dir/"weights.npz", mean=mean, heatmap=heatmap,
                                    sample=heatmap[:, :, -1, :], lags=np.arange(1.5, config["window"],2.))
                centered = raw.Appliances.to_numpy()[:train_end] - raw.Appliances.iloc[:train_end].mean()
                acf = {str(lag): float(np.dot(centered[:-lag], centered[lag:]) / np.dot(centered, centered))
                       for lag in range(1, config["window"]+1)}
                metadata = dict(run=name, window=config["window"], split="validation", n=len(val_rows),
                    probe_index=probe, row=int(val_rows[probe]), timestamp=str(frame.iloc[val_rows[probe]].date),
                    key_to_lag="pooled token j: center lag = W-(2*j+0.5); CNN receptive field input indices [2*j-1,2*j+2], clipped to history", num_tokens=model.num_tokens, max_prediction_difference_wh=difference*saved["scaler"]["delta_std"],
                    acf=acf, checkpoint_sha256=run["checkpoint_sha256"])
                write_json(attention_dir/"metadata.json", metadata)
            if sha256(path) != run["checkpoint_sha256"]:
                raise ValueError("Weights thay đổi khi test")
        table = pd.DataFrame(metrics)
        for key in ("mae", "rmse"):
            reference = table[table.split.eq("validation")].set_index("method")[key]
            table[key+"_shift"] = np.where(table.split.eq("test"),
                100*(table[key]/table.method.map(reference)-1), np.nan)
        table.to_csv(folder/"metrics.csv", index=False)
        pd.concat(grouped, ignore_index=True).to_csv(folder/"group_metrics.csv", index=False)
        pd.concat(examples, ignore_index=True).to_csv(folder/"examples.csv", index=False)
        write_json(folder/"manifest.json", {**locked, "status": "completed", "completed_at": timestamp(),
            "artifact_hashes": {str(p.relative_to(folder)).replace("\\", "/"): sha256(p)
                               for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "manifest.json"}})
    except (KeyboardInterrupt, Exception) as error:
        write_json(folder/"manifest.json", {**locked, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                          "error": str(error), "updated_at": timestamp()})
        raise
    return folder


def _test_classification(output,device):
    from train import evaluate
    from data import load_data,classification_frame,WINDOW
    from torch.utils.data import DataLoader,TensorDataset
    selection,fingerprint,runs=registered_models(output,'classification')
    identity=dict(kind='classification',selection=selection,fingerprint=fingerprint,runs=runs,inference_sha256=sha256(Path(__file__)))
    folder=output/'reports/test/classification';manifest_path=folder/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        if old.get('task')==TASK:
            if old['identity']!=identity:raise ValueError('Test identity changed; no automatic rerun')
            validate_artifacts(folder);print('Test cached: skip inference.',flush=True);return folder
    if folder.exists():
        archive=output/'archives'/('test_'+timestamp().replace(':','').replace('+','_'))
        archive.mkdir(parents=True,exist_ok=False)
        if not folder.resolve().is_relative_to(output.resolve()):raise ValueError('Test folder outside output root')
        shutil.move(str(folder),str(archive/'test'))
    folder.mkdir(parents=True,exist_ok=True)
    locked=dict(task=TASK,status='running',identity=identity,locked_at=timestamp());write_json(manifest_path,locked)
    try:
        metrics=[]
        for run in runs:
            data=load_data(ROOT/'data',include_test=True,num_features=run['config']['num_features'])
            if data['fingerprint']!=fingerprint:raise ValueError('Test data/RF changed')
            rows=np.arange(data['val_end'],len(data['frame']));idx=rows[:,None]-np.arange(WINDOW,0,-1)
            loader=DataLoader(TensorDataset(torch.from_numpy(data['x'][idx].copy()),torch.from_numpy(data['labels'][rows].copy())),batch_size=256)
            model,saved=load_model(output/'checkpoints'/run['name']/'best.pt',device)
            if saved['feature_names']!=data['features'] or any(saved['scaler'][k]!=data['scaler'][k] for k in saved['scaler']):raise ValueError('Feature/scaler mismatch')
            metric,p=evaluate(model,loader,device,data['scaler'],config=saved['config'],weights=torch.tensor(data['class_weights'],device=device,dtype=torch.float32))
            csv=classification_frame(data,p,start=int(rows[0]),end=int(rows[-1]+1));csv['checkpoint_sha256']=run['checkpoint_sha256']
            destination=folder/run['name'];destination.mkdir();csv.to_csv(destination/'predictions.csv',index=False)
            metrics.append(dict(run=run['name'],n=len(rows),**metric))
            print(f"{run['name']} | test Macro-F1 {metric['f1']:.4f}",flush=True)
        write_json(folder/'metrics.json',metrics)
        pd.DataFrame([{k:v for k,v in m.items() if k not in ('cm','per_class')} for m in metrics]).to_csv(folder/'metrics.csv',index=False)
        write_json(manifest_path,{**locked,'status':'completed','completed_at':timestamp(),'artifact_hashes':{str(p.relative_to(folder)).replace('\\','/'):sha256(p) for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    except (KeyboardInterrupt,Exception) as error:
        write_json(manifest_path,{**locked,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','error':str(error)});raise
    return folder


def run_test(output,device,task='regression'):
    return (_test_classification if task=='classification' else _test_regression)(output,device)


def predict_csv(output, source, destination, device, task="regression"):
    selection, _, _ = registered_models(output,task)
    if destination.resolve().is_relative_to((output/"reports/test").resolve()):
        raise ValueError("CSV mới không được ghi vào bộ test")
    if destination.exists() or destination.suffix.lower() != ".csv":
        raise ValueError("Đích phải là file .csv mới, chưa tồn tại")
    model, saved = load_model(output/"checkpoints"/("checkpoint_best_"+task+".pt"), device)
    raw = pd.read_csv(source)
    window = saved["config"]["window"]
    if len(raw) < FIRST_TARGET:
        raise ValueError(f"Cần ít nhất {FIRST_TARGET} dòng quan sát để tạo daily lag")
    frame, values = features(raw, saved)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_values = infer(model, values[-window:][None], saved["scaler"], device)
    if task=='classification':
        p=output_values[0]
        pd.DataFrame([dict(run=selection['run'],timestamp=frame.date.iloc[-1]+pd.Timedelta(minutes=10),class_prediction=int(p.argmax()),**{f'p{i}':float(v) for i,v in enumerate(p)})]).to_csv(destination,index=False)
        return
    delta = output_values["delta"][0]
    result = float(frame.Appliances.iloc[-1])+delta
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(run=selection["run"], window=window, last_timestamp=frame.date.iloc[-1],
        timestamp=frame.date.iloc[-1]+pd.Timedelta(minutes=10), prediction=result,
        persistence=frame.Appliances.iloc[-1],delta_prediction=delta)]).to_csv(destination, index=False)
    print(f"Dự báo: {result:.3f} Wh → {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=["regression","classification"],default="regression")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    output = args.output_root.resolve()
    torch.set_num_threads(2)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.input_csv:
        if not args.out or args.report_only:
            parser.error("--input-csv cần --out và không dùng --report-only")
        predict_csv(output, args.input_csv, args.out, device, args.task)
        return
    if args.report_only:
        validate_artifacts(output/"reports/test"/args.task)
    else:
        run_test(output, device, args.task)
    from PredictReport import build_report
    html, pdf = build_report(output, args.task)
    print(f"HTML: {html}\nPDF: {pdf}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except KeyboardInterrupt:
        print("Đã ngắt. Bộ test chưa hoàn tất không được coi là kết quả chính thức.")
        raise SystemExit(130)

