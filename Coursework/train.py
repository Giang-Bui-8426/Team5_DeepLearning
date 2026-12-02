"""Train independent CNN-Transformer classifiers and regressor; completed runs are verified and skipped."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import platform
import random
import shutil
import sys
import time
from uuid import uuid4
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from data import CLASS_SCHEMA, FIRST_TARGET, TASK, TARGET_SCHEMA, classification_frame, load_data, make_loaders, prediction_frame
from metrics import compatible_config, task_of, classification_metrics, group_metrics, largest_errors, measure, selection_score, sha256, timestamp, write_json
from model import CNNTransformerClassifier,CNNTransformerRegressor,CNNTransformerGuidedRegressor,CNNLSTMClassifier,CNNLSTMGuidedRegressor
from TrainReport import build_report

ROOT = Path(__file__).resolve().parent
Config_parameter = [dict(name="cnn_weighted_ce",model="cnn_transformer",window=12,task="classification",loss="weighted_ce",gamma=2.,target_schema=CLASS_SCHEMA),
                    dict(name="cnn_focal",model="cnn_transformer",window=12,task="classification",loss="focal",gamma=2.,target_schema=CLASS_SCHEMA),
                    dict(name="cnn_regression",model="cnn_transformer",window=12,task="regression",num_features=35),
                    dict(name="cnn_regression_guided",model="cnn_transformer",window=12,task="regression",num_features=10,guided=True),
                    dict(name="cnn_classifier35",model="cnn_transformer",window=12,task="classification",num_features=35,loss="weighted_ce",target_schema=CLASS_SCHEMA),
                    dict(name="cnn_regression_guided35",model="cnn_transformer",window=12,task="regression",num_features=35,guided=True,classifier_parent="cnn_classifier35"),
                    dict(name="cnn_lstm_classifier35",model="cnn_lstm",window=12,task="classification",num_features=35,loss="weighted_ce",target_schema=CLASS_SCHEMA),
                    dict(name="cnn_lstm_regression_guided35",model="cnn_lstm",window=12,task="regression",num_features=35,guided=True,classifier_parent="cnn_lstm_classifier35"),
                    dict(name="cnn_lstm_classifier10",model="cnn_lstm",window=12,task="classification",num_features=10,loss="weighted_ce",target_schema=CLASS_SCHEMA),
                    dict(name="cnn_lstm_regression_guided10",model="cnn_lstm",window=12,task="regression",num_features=10,guided=True,classifier_parent="cnn_lstm_classifier10")]
DEFAULTS = dict(seed=42, epochs=100, batch_size=64, eval_batch_size=256, lr=1e-3,
                weight_decay=1e-4, patience=10, clip=1.0, dropout=0.1,
                num_features=10, d_model=64, n_heads=4, num_layers=2, dim_ff=128,
                horizon=1, loss="mse", cnn_kernel=3,
                scheduler_patience=4, target_schema=TARGET_SCHEMA)
FINISHED = {"completed", "early_stopped"}
def restart_runs(output, pipeline, selected):
    """Giữ output cũ trong archive; reset cả stage phụ thuộc weights được train lại."""
    output = Path(output).resolve()
    names = {c["name"] for c in pipeline if selected in ("all", c["name"])}
    for c in pipeline:
        if c.get("parent") in names:
            names.add(c["name"])
    paths = [output/section/name for section in ("reports","checkpoints","logs") for name in sorted(names)]
    kinds = {task_of(c) for c in pipeline if c['name'] in names}
    paths += [output/'reports'/('selection_'+k+'.json') for k in kinds]
    paths += [output/'checkpoints'/('checkpoint_best_'+k+'.pt') for k in kinds]
    paths += [output/'reports'/'test'/k for k in kinds]
    paths += [output/'reports'/('Predict_Report_'+k+'.pdf') for k in kinds]
    paths = [p for p in paths if p.exists()]
    if not all(p.resolve().is_relative_to(output) for p in paths):
        raise ValueError("Restart target nằm ngoài output root")
    archive = output/"archives"/("restart_"+time.strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:6])
    for path in paths:
        destination = archive/path.relative_to(output)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(path),str(destination))
    print("Restart từ đầu: "+", ".join(sorted(names)),flush=True)
    if paths:
        print(f"Kết quả cũ được giữ tại: {archive}",flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def atomic_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def build_model(config):
    if config['model']=='cnn_lstm':
        cls=CNNLSTMGuidedRegressor if config.get('guided') else CNNLSTMClassifier
        return cls(**{k:config[k] for k in ('num_features','window','d_model','num_layers','dropout','cnn_kernel')})
    cls=CNNTransformerGuidedRegressor if config.get('guided') else CNNTransformerClassifier if task_of(config)=='classification' else CNNTransformerRegressor
    return cls(**{k:config[k] for k in ('num_features','window','d_model','n_heads','num_layers','dim_ff','dropout','cnn_kernel')})


def initialize_classifier(model,data,output,config):
    parent=config.get('classifier_parent')
    histories=[]
    for path in (output/'reports').glob('*/history.json'):
        h=json.loads(path.read_text(encoding='utf-8'))
        c=h['config']
        if (not parent or c['name']==parent) and c.get('model')==config['model'] and c.get('loss') in ('weighted_ce','focal') and c['num_features']==model.num_features and h['fingerprint']==data['fingerprint'] and h['status'] in FINISHED:
            histories.append(h)
    if not histories:raise ValueError(f"Train {parent or 'matching classifier'} to completion before guided regression")
    best=max(histories,key=lambda h:h['validation_metrics']['f1'])
    path=output/'checkpoints'/best['config']['name']/'best.pt'
    digest=sha256(path)
    if digest!=best['checkpoint_sha256']:raise ValueError('Classifier best checkpoint hash mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if task_of(saved['config'])!='classification' or saved['config']['num_features']!=model.num_features or saved['config']['target_schema']!=CLASS_SCHEMA:raise ValueError('Classifier input/schema mismatch')
    if saved['fingerprint']!=data['fingerprint'] or saved['feature_names']!=data['features'] or any(saved['scaler'][k]!=data['scaler'][k] for k in ('mean','std')):raise ValueError('Classifier and regression input/scaler mismatch')
    model.classifier_model.load_state_dict(saved['model_state_dict'],strict=True)
    return dict(run=best['config']['name'],checkpoint_sha256=digest,epoch=saved['epoch'])


def loss_terms(logits,target,config,weights):
    ce=nn.functional.cross_entropy(logits.float(),target,reduction='none')
    if config['loss']=='weighted_ce':return ce*weights[target],weights[target]
    return (1-ce.neg().exp()).pow(config['gamma'])*ce,torch.ones_like(ce)


def train_epoch(model, loader, optimizer, amp, device, global_step, clip, writer=None, progress="Train", config=None, weights=None):
    model.train()
    total, count = 0., 0
    batches = tqdm(loader,desc=progress,unit="batch",dynamic_ncols=True,file=sys.stdout,mininterval=.5)
    for batch in batches:
        x,y=batch[:2]
        x,y=x.to(device),y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
            output=model(x)
            if config and task_of(config)=='classification':
                numerator,normalizer=loss_terms(output,y,config,weights);loss=numerator.sum()/normalizer.sum()
            else:
                numerator=nn.functional.mse_loss(output.float(),y.float(),reduction='none');normalizer=torch.ones_like(numerator);loss=numerator.mean()
        if not torch.isfinite(loss):raise FloatingPointError("Loss không hữu hạn")
        amp.scale(loss).backward();amp.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=not amp.is_enabled())
        amp.step(optimizer);amp.update()
        global_step+=1;total+=numerator.detach().sum().item();count+=normalizer.sum().item()
        batches.set_postfix(train_loss=f"{total/count:.4f}",refresh=False)
        if writer and global_step%50==0:writer.add_scalar("Loss/train_batch",loss.item(),global_step)
    return dict(loss=total/count),global_step


@torch.inference_mode()
def evaluate(model, loader, device, scaler, target_wh=None, progress=None, config=None, weights=None):
    model.eval()
    predictions,anchors,targets=[],[],[]
    total,count=0.,0
    is_class=config is not None and task_of(config)=='classification'
    for batch in tqdm(loader,desc=progress,unit='batch',dynamic_ncols=True,file=sys.stdout,mininterval=.5,disable=progress is None):
        x,y=batch[:2];out=model(x.to(device))
        if is_class:
            numerator,normalizer=loss_terms(out,y.to(device),config,weights)
            total+=numerator.sum().item();count+=normalizer.sum().item()
            predictions.append(out.softmax(-1).cpu().numpy());targets.append(y.numpy())
        else:
            anchor,target=batch[2:];delta=out.cpu()
            total+=nn.functional.mse_loss(delta,y,reduction='sum').item();count+=len(x)
            predictions.append(delta.numpy().reshape(-1));anchors.append(anchor.numpy());targets.append(target.numpy())
    if is_class:
        p=np.concatenate(predictions);metric=classification_metrics(np.concatenate(targets),p);metric['loss']=total/count
        return metric,p
    delta=np.concatenate(predictions).astype(np.float64)*scaler["delta_std"]+scaler["delta_mean"]
    target=np.concatenate(targets) if target_wh is None else np.asarray(target_wh,dtype=np.float64)
    metric=measure(target,np.concatenate(anchors)+delta)
    metric["loss"]=total/count
    metric["mse_wh2"]=metric["rmse"]**2
    return metric,dict(delta=delta)


def run_training(config, data, output, device, resume=False):
    name = config["name"]
    report_dir, checkpoint_dir = output / "reports" / name, output / "checkpoints" / name
    report_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path, last_path, best_path = report_dir / "history.json", checkpoint_dir / "last.pt", checkpoint_dir / "best.pt"
    hashes = {f: sha256(ROOT / f) for f in ["model.py", "data.py", "metrics.py", "train.py"]}
    old = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None
    is_class=task_of(config)=='classification'
    if old:
        if not compatible_config(old['config'],config) or old['fingerprint']!=data['fingerprint'] or old['feature_names']!=data['features']:raise ValueError(f"{name}: config/data changed; use --restart or another root")
        if old['status'] in FINISHED:
            if not best_path.exists() or sha256(best_path)!=old['checkpoint_sha256']:raise ValueError('Missing/changed best checkpoint')
            saved=torch.load(best_path,map_location='cpu',weights_only=False);model=build_model(config).to(device);model.load_state_dict(saved['model_state_dict'],strict=True)
            if any(saved['scaler'][k]!=data['scaler'][k] for k in saved['scaler']):raise ValueError('Scaler mismatch')
            _,_,val,_=make_loaders(data,eval_batch_size=config['eval_batch_size'],task=task_of(config))
            metric,_=evaluate(model,val,device,data['scaler'],config=config,weights=torch.tensor(data['class_weights'],device=device,dtype=torch.float32))
            keys=('accuracy','f1') if is_class else ('mae','rmse')
            if any(not np.isclose(metric[k],old['validation_metrics'][k],rtol=1e-5,atol=1e-5) for k in keys):raise ValueError('Completed checkpoint validation mismatch')
            print(f"{name}: đã hoàn tất; checkpoint tương thích được xác nhận, bỏ qua train.",flush=True)
            return old
        if old.get('source_hashes')!=hashes:raise ValueError('Unfinished run source changed; choose restart/root')
        if not resume:raise ValueError('Use --resume for unfinished run')
    seed_everything(config['seed']);model=build_model(config).to(device)
    classifier_source = (old or {}).get('classifier_source')
    if config.get('guided') and not (last_path.exists() and resume):
        classifier_source=initialize_classifier(model,data,output,config)
        print(f"Classifier init: {classifier_source['run']} | best epoch {classifier_source['epoch']} | fine-tune enabled",flush=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max" if is_class else "min", factor=.5,
                patience=config["scheduler_patience"], threshold=0, min_lr=1e-5)
    amp = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train, train_eval, val, generator = make_loaders(data, config["window"], config["batch_size"],
                              config["eval_batch_size"], config["seed"], device.type == "cuda", task=task_of(config))
    weights=torch.tensor(data["class_weights"],device=device,dtype=torch.float32)
    frame = prediction_frame(data, dict(delta=np.zeros(data["val_end"]-data["train_end"])))
    persistence = measure(frame.target, frame.persistence)
    environment = dict(python=platform.python_version(), torch=torch.__version__, device=str(device),
                       gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       precision="AMP FP16 train / FP32 eval" if device.type == "cuda" else "FP32",
                       deterministic=True, threads=torch.get_num_threads())
    history = dict(config=config, fingerprint=data["fingerprint"], feature_names=data["features"],
                   scaler=data["scaler"], source_hashes=hashes, classifier_source=classifier_source, environment=environment,
                   n_params=sum(p.numel() for p in model.parameters()), epochs=[], status="running",
                   started_at=timestamp(), best_epoch=0, best_score=None, best_metrics=None,
                   persistence=persistence,class_counts=data["class_counts"],class_weights=data["class_weights"],elapsed_seconds=0.0)
    start_epoch, global_step, best_score, patience = 0, 0, (-float("inf") if is_class else float("inf")), 0
    if last_path.exists() and resume:
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        amp.load_state_dict(saved["amp_state_dict"])
        history = saved["history"]
        start_epoch, global_step = saved["epoch"], saved["global_step"]
        best_score, patience = saved["best_score"], saved["patience_counter"]
        generator.set_state(saved["train_generator_state"])
        restore_rng(saved["rng_state"])
        print(f"{name}: resume sau epoch {start_epoch}.", flush=True)
    history.update(config=config,status="running", stop_reason=None, updated_at=timestamp())
    write_json(history_path, history)
    build_report(output / "reports")
    writer = SummaryWriter(str(output / "logs" / name), purge_step=start_epoch + 1)
    begin, previous_elapsed = time.perf_counter(), history["elapsed_seconds"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"\n{name} | {environment['device']} | {history['n_params']:,} tham số | train={len(train.dataset)} val={len(val.dataset)}", flush=True)
    try:
        for epoch in range(start_epoch + 1, config["epochs"] + 1):
            if patience >= config["patience"]:
                break
            tick, lr = time.perf_counter(), optimizer.param_groups[0]["lr"]
            print(f"\n{name} | Epoch {epoch}/{config['epochs']} | LR {lr:.2g} | patience {patience}/{config['patience']}", flush=True)
            batch_loss, global_step = train_epoch(model, train, optimizer, amp, device, global_step, config["clip"], writer, progress=f"{name} | Train {epoch}",config=config,weights=weights)
            train_metric, _ = evaluate(model, train_eval, device, data["scaler"],
                                      data["frame"].Appliances.to_numpy()[FIRST_TARGET:data["train_end"]], progress="Train eval",config=config,weights=weights)
            val_metric, _ = evaluate(model, val, device, data["scaler"], frame.target.to_numpy(), progress="Validation",config=config,weights=weights)
            score = val_metric["f1"] if is_class else selection_score(val_metric,persistence)
            improved = score > best_score if is_class else score < best_score
            best_score, patience = (score, 0) if improved else (best_score, patience + 1)
            if improved:
                history.update(best_epoch=epoch, best_score=score, best_metrics=val_metric)
            scheduler.step(score)
            entry = dict(epoch=epoch, train_batch_loss=batch_loss["loss"], train_eval=train_metric,
                         validation=val_metric, score=score, lr=lr, is_best=improved,
                         seconds=time.perf_counter() - tick)
            history["epochs"].append(entry)
            history.update(elapsed_seconds=previous_elapsed + time.perf_counter() - begin, updated_at=timestamp())
            saved = dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                         scheduler_state_dict=scheduler.state_dict(), amp_state_dict=amp.state_dict(),
                         epoch=epoch, global_step=global_step, best_epoch=history["best_epoch"],
                         best_score=best_score, best_metrics=history["best_metrics"], patience_counter=patience,
                         config=config, seed=config["seed"], feature_names=data["features"], scaler=data["scaler"],
                         fingerprint=data["fingerprint"], rng_state=rng_state(), train_generator_state=generator.get_state(),
                         source_hashes=hashes,classifier_source=history.get("classifier_source"),class_counts=data["class_counts"],class_weights=data["class_weights"],history=history)
            if improved:
                atomic_checkpoint(best_path, {key:saved[key] for key in ("model_state_dict","config","seed","feature_names","scaler","fingerprint","epoch","best_epoch","best_score","best_metrics","source_hashes","classifier_source","class_counts","class_weights")})
            atomic_checkpoint(last_path, saved)
            write_json(history_path, history)
            for section, metric in [("Train_eval", train_metric), ("Validation", val_metric)]:
                for key in ("mae", "rmse", "r2", "bias", "peak_mae", "mse_wh2", "accuracy","precision","recall","f1", "loss"):
                    if metric.get(key) is not None:
                        writer.add_scalar(f"{section}/{key}", metric[key], epoch)
            for component,value in batch_loss.items():
                writer.add_scalar("Loss/train_"+component,value,epoch)
            writer.add_scalar("Optimization/lr", lr, epoch)
            writer.add_scalar("Selection/score", score, epoch)
            writer.flush()
            build_report(output / "reports")
            if is_class:
                print(f"{epoch}/{config['epochs']} | Loss Train {batch_loss['loss']:.4f} | Loss Val {val_metric['loss']:.4f} | F1 Macro Val {score:.4f} | best {history['best_epoch']} | patience {patience}/{config['patience']}",flush=True)
            else:
                print(f"  {epoch:03d}/{config['epochs']} | MSE Train (z) {batch_loss['loss']:.4f} | MSE Val (Wh²) {val_metric['mse_wh2']:.3f} | RMSE Val (Wh) {val_metric['rmse']:.3f} | S {score:.5f} | best {history['best_epoch']} | patience {patience}/{config['patience']} | {entry['seconds']:.1f}s",flush=True)

        saved = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        verified, prediction = evaluate(model, val, device, data["scaler"], frame.target.to_numpy(),config=config,weights=weights)
        for key in (("accuracy","precision","recall","f1","loss") if is_class else ("mae","rmse","r2","bias","peak_mae")):
            if not np.isclose(verified[key], history["best_metrics"][key], atol=1e-5, rtol=1e-6):
                raise ValueError(f"Nạp best không tái tạo {key}")
        # Metrics xuất báo cáo dùng nhãn Wh gốc; sai số inverse float32 chỉ ở mức số học.
        exact = verified
        frame = classification_frame(data,prediction) if is_class else prediction_frame(data,prediction)
        frame["checkpoint_epoch"],frame["checkpoint_sha256"] = saved["epoch"],sha256(best_path)
        frame.to_csv(report_dir / "validation_predictions.csv", index=False)
        if not is_class:group_metrics(frame, data["frame"].T6.to_numpy()[:data["train_end"]]).to_csv(report_dir / "group_metrics.csv", index=False)
        if not is_class:largest_errors(frame).to_csv(report_dir / "examples.csv", index=False)
        (report_dir / "figures").mkdir(exist_ok=True)
        history.update(status="early_stopped" if patience >= config["patience"] else "completed",
                       stop_reason="patience" if patience >= config["patience"] else "max_epochs",
                       validation_metrics=exact, checkpoint_sha256=sha256(best_path),
                       updated_at=timestamp(), elapsed_seconds=previous_elapsed + time.perf_counter() - begin,
                       peak_rss_bytes=getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss),
                       peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        write_json(history_path, history)
        print(f"{name}: {history['status']}; best epoch {history['best_epoch']}.", flush=True)
    except (KeyboardInterrupt, Exception) as error:
        history.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       stop_reason=type(error).__name__, error=str(error), updated_at=timestamp())
        write_json(history_path, history)
        raise
    finally:
        writer.close()
        build_report(output / "reports")
    return history


def select_completed(configs,output,fingerprint):
    for kind in ('classification','regression'):
        group=[c for c in configs if task_of(c)==kind]
        paths=[output/'reports'/c['name']/'history.json' for c in group]
        if not group or not all(p.exists() for p in paths):continue
        histories=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
        if not all(h['status'] in FINISHED for h in histories):continue
        for c,h in zip(group,histories):
            if not compatible_config(h['config'],c) or h['fingerprint']!=fingerprint or sha256(output/'checkpoints'/c['name']/'best.pt')!=h['checkpoint_sha256']:raise ValueError('Task selection artifacts mismatch')
        best=min(histories,key=lambda h:((-h['best_score'] if kind=='classification' else h['best_score']),h['config']['name']))
        source=output/'checkpoints'/best['config']['name']/'best.pt'
        target=output/'checkpoints'/('checkpoint_best_'+kind+'.pt')
        if not target.exists() or sha256(target)!=sha256(source):shutil.copy2(source,target)
        path=output/'reports'/('selection_'+kind+'.json')
        selection=dict(run=best['config']['name'],task=kind,score=best['best_score'],metrics=best['validation_metrics'],checkpoint_sha256=sha256(source),fingerprint=fingerprint)
        old=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if any(old.get(k)!=v for k,v in selection.items()):write_json(path,dict(selection,selected_at=timestamp()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pipeline = [{**DEFAULTS,**c} for c in Config_parameter]
    parser.add_argument("--run", default="all", choices=["all"] + [r["name"] for r in pipeline])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--restart", action="store_true", help="Archive output của run và stage phụ thuộc, rồi train từ đầu")
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    if args.restart and (args.resume or args.report_only):
        parser.error("--restart không dùng cùng --resume hoặc --report-only")
    if args.report_only:
        build_report(args.output_root.resolve()/"reports"); return 0
    torch.set_num_threads(2)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    output = args.output_root.resolve()
    data = load_data(ROOT / "data")
    configs = pipeline
    manifest = dict(task=TASK,runs=configs, fingerprint=data["fingerprint"])
    reports = output / "reports"
    manifest_path = reports / "run_manifest.json"
    previous_manifest=json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    comparable = previous_manifest
    if previous_manifest and comparable!=manifest and previous_manifest.get("task")==TASK:
        old_configs={c['name']:c for c in previous_manifest['runs']}
        if previous_manifest['fingerprint']!=manifest['fingerprint'] or any(c['name'] in old_configs and not compatible_config(old_configs[c['name']],c) for c in configs):
            raise ValueError('Output root has a different training configuration; choose --output-root')
    if previous_manifest!=manifest:
        archive=output/"archives"/("before_independent_tasks_"+time.strftime("%Y%m%d_%H%M%S"))
        shared=[reports/name for name in ("run_manifest.json","report_all_models.html","run_summary.csv","selection.json")]
        shared.append(output/"checkpoints/checkpoint_best_global.pt")
        for path in shared:
            if path.exists():
                destination=archive/path.relative_to(output)
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,destination)
        write_json(manifest_path,manifest)
    if args.restart:
        restart_runs(output,pipeline,args.run)
    try:
        for config in pipeline:
            if args.run in ("all", config["name"]):
                if config.get('guided'):select_completed(configs,output,data['fingerprint'])
                run_training(config, data if config["num_features"]==10 else load_data(ROOT/"data",num_features=config["num_features"]), output, device, args.resume)
                build_report(reports)
    except KeyboardInterrupt:
        build_report(reports)
        print("\nĐã dừng. Checkpoint cuối epoch hoàn chỉnh được giữ; dùng --resume khi cần.", flush=True)
        return 130
    finally:
        build_report(reports)
    select_completed(configs,output,data['fingerprint'])
    build_report(reports)
    print(f"Báo cáo: {reports / 'report_all_models.html'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
