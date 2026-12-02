"""Recorder artifacts → báo cáo HTML offline, tùy biến form LAB1 cho hồi quy."""
from html import escape
import base64
import io
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import sha256, timestamp, write_json, compatible_config, task_of
from data import TASK

PREVIOUS_PAGE = "previous_results.html"


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def embedded_data(path):
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r'<script\b[^>]*id="data"[^>]*>(.*?)</script>', text, re.S)
    if not match:
        raise ValueError(f"Không có dữ liệu báo cáo nhúng: {path}")
    return json.loads(match.group(1)), text


def write_dashboard(path, data):
    for run in data["runs"]:
        for key in ("predictions", "groups", "examples", "images"):
            run.pop(key, None)  # Các bảng/hình đã nằm trong cohorts; tránh nhúng hai lần.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    temporary = path.with_suffix(".html.tmp")
    other = ("report_all_models.html", "Xem CNN-Transformer →") if data["mode"] == "previous" else (PREVIOUS_PAGE, "← Transformer 2 giờ đã lưu")
    html = HTML.replace("__PAYLOAD__", payload).replace('<a id="otherPage" class="page-link"></a>',
        f'<a id="otherPage" class="page-link" href="{other[0]}">{other[1]}</a>')
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(path)
    return path


def attention_images(folder, runs):
    images = []
    for run in runs:
        name = run["name"]
        for path in sorted((folder / "figures").glob(f"attention_*{name}*.png")):
            images.append(dict(run=name, title=path.stem.replace("_", " "),
                               src="data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()))
    return images


def attach_test(report_dir, manifest, runs):
    """Chỉ đọc bộ test cùng giao thức và cùng best checkpoint với training."""
    folder = report_dir / "test/regression"
    path = folder / "manifest.json"
    if not path.exists():
        return [], []
    test = json.loads(path.read_text(encoding="utf-8"))
    if test.get("task") != manifest.get("task") or test.get("status") != "completed":
        return [], []
    identity = test["identity"]
    if identity["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Test và training khác fingerprint")
    for name, digest in test["artifact_hashes"].items():
        if sha256(folder/name) != digest:
            raise ValueError(f"Artifact test đã đổi: {name}")
    metrics = records(pd.read_csv(folder/"metrics.csv"))
    groups, examples = pd.read_csv(folder/"group_metrics.csv"), pd.read_csv(folder/"examples.csv")
    for run in runs:
        source = next((r for r in identity["runs"] if r["name"] == run["name"]),None)
        if source is None:
            continue
        if source["checkpoint_sha256"] != run["history"].get("checkpoint_sha256"):
            raise ValueError(f"Checkpoint test khác best training: {run['name']}")
        if sha256(report_dir/run["name"]/"validation_predictions.csv") != source["validation_hashes"]["validation_predictions.csv"]:
            raise ValueError(f"CSV validation đã đổi: {run['name']}")
        name = run["name"]
        metric = next(dict(m) for m in metrics if m["method"] == name and m["split"] == "test")
        run["cohorts"]["test"] = dict(metrics=metric,
            predictions=records(pd.read_csv(folder/name/"predictions.csv")),
            groups=records(groups[groups.run.eq(name)&groups.split.eq("test")].replace({"method":{name:"model"}})),
            examples=records(examples[examples.run.eq(name)&examples.split.eq("test")].replace({"method":{name:"model"}})), images={})
        run["csv"]["test_predictions.csv"] = (folder/name/"predictions.csv").read_text(encoding="utf-8")
    return metrics, attention_images(folder, runs)


def build_previous_report(report_dir, *, rebuild=False):
    """Gom duy nhất Transformer W=12 cũ từ artifact nhúng, không inference."""
    report_dir = Path(report_dir)
    target = report_dir/PREVIOUS_PAGE
    if target.exists() and not rebuild:
        return target
    sources = [report_dir/"report_all_models.html", *sorted((report_dir.parent/"archives").glob("*/reports/report_all_models.html"))]
    candidates = []
    for path in sources:
        if not path.exists():
            continue
        data, _ = embedded_data(path)
        for run in data.get("runs", []):
            config = run["config"]
            if config.get("model") == "transformer" and config.get("window") == 12 and not config.get("method") and run.get("predictions"):
                candidates.append((path, data, run))
    if not candidates:
        raise ValueError("Không tìm thấy kết quả Transformer 2 giờ cũ đã hoàn tất")
    source, old, run = candidates[-1]
    test_source = report_dir/"Predict_Report.html"
    test, text = embedded_data(test_source)
    name = run["name"]
    identity = next(r for r in test["runs"] if r["name"] == name)
    if identity["checkpoint_sha256"] != run["history"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint cũ của training và test không khớp")
    frame = pd.read_csv(io.StringIO(test["csv"][name+"_test.csv"]))
    groups = pd.read_csv(io.StringIO(test["csv"]["group_metrics.csv"]))
    examples = pd.read_csv(io.StringIO(test["csv"]["examples.csv"]))
    run["cohorts"] = {"validation":dict(metrics=run["history"]["validation_metrics"],
        predictions=run["predictions"], groups=run["groups"], examples=run["examples"], images=run["images"]),
        "test":dict(metrics=next(m for m in test["metrics"] if m["method"]==name and m["split"]=="test"),
        predictions=records(frame), groups=records(groups[groups.run.eq(name)&groups.split.eq("test")].replace({"method":{name:"model"}})),
        examples=records(examples[examples.run.eq(name)&examples.split.eq("test")].replace({"method":{name:"model"}})), images={})}
    run["csv"]["test_predictions.csv"] = test["csv"][name+"_test.csv"]
    from metrics import measure
    for split in ("validation", "test"):
        f = pd.DataFrame(run["cohorts"][split]["predictions"])
        measured = measure(f.target, f.prediction)
        for key in ("mae", "rmse", "r2", "bias", "peak_mae"):
            if not np.isclose(measured[key], run["cohorts"][split]["metrics"][key], rtol=1e-10, atol=1e-10):
                raise ValueError(f"Metric cũ không khớp CSV: {split}/{key}")
    attention = []
    for section in re.findall(r'<section\b[^>]*>.*?</section>', text, re.S):
        if 'data-window="12"' in section:
            title = re.search(r'<h2>(.*?)</h2>', section, re.S)
            if title and any(k in title.group(1) for k in ("Heatmap", "Attention theo lag", "Đối chiếu ACF")):
                attention.extend(dict(run=name, title=title.group(1), src=src)
                                 for src in re.findall(r'<img\b[^>]*src="([^"]+)"', section))
    data = dict(mode="previous", runs=[run], manifest={**old["manifest"],"runs":[run["config"]]},
        generated=timestamp(), selection=None, metrics=[m for m in test["metrics"] if m["method"] in (name,"persistence")],
        attention=attention, sources=[dict(path=str(p.relative_to(report_dir.parent)),sha256=sha256(p)) for p in (source,test_source)],
        summary_csv=pd.DataFrame([m for m in test["metrics"] if m["method"] in (name,"persistence")]).to_csv(index=False))
    return write_dashboard(target, data)


def make_figures(run, folder):
    """Hình từ artifact đã lưu; không nạp model hoặc dữ liệu test."""
    if not run.get("predictions"):
        return {}
    destination = folder / "figures"
    destination.mkdir(exist_ok=True)
    signature = {name: sha256(folder / name) for name in
                 ("history.json", "validation_predictions.csv", "group_metrics.csv", "examples.csv")}
    signature["renderer"] = sha256(Path(__file__))
    meta = destination / "manifest.json"
    names = ("learning", "residuals", "events")
    if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")) != signature:
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.grid": True, "grid.alpha": .18})
        h, frame = run["history"], pd.DataFrame(run["predictions"])
        model_color = "#2563EB"
        model_name = "CNN-Transformer"
        epochs = h["epochs"]
        x = [e["epoch"] for e in epochs]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for ax, key, title in zip(axes.flat[:2], ("mae", "rmse"), ("MAE (Wh)", "RMSE (Wh)")):
            for field, label, color in [("train_eval", "Train eval", "#2563EB"), ("validation", "Validation", "#EA580C")]:
                ax.plot(x, [e[field][key] for e in epochs], label=label, color=color, lw=1.7)
            ax.set(title=title, xlabel="Epoch", ylabel="Wh")
            ax.legend()
        ax = axes[1, 0]
        for key, label, color in [("train_batch_loss", "Train: Dropout bật", "#64748B"),
                                   ("train_eval", "Train eval", "#2563EB"), ("validation", "Validation", "#EA580C")]:
            ax.plot(x, [e[key] if key == "train_batch_loss" else e[key]["loss"] for e in epochs], label=label, color=color)
        ax.set(title="MSE delta_z", xlabel="Epoch", ylabel="Total loss")
        ax.legend(fontsize=8)
        for phase,color in (("train_eval","#2563EB"),("validation","#EA580C")):
            axes[1,1].plot(x,[e[phase]["bias"] for e in epochs],label=phase,color=color)
        axes[1,1].set(title="Bias (Wh)",xlabel="Epoch",ylabel="Wh");axes[1,1].legend()
        for ax in axes.flat:
            ax.axvline(h["best_epoch"], ls="--", color="#059669", lw=1, label="Best")
        fig.suptitle(f"{run['name']} · best epoch {h['best_epoch']}", fontweight="bold")
        fig.savefig(destination / "learning.png", dpi=140)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        errors = np.r_[frame.prediction - frame.target, frame.persistence - frame.target]
        bins = np.linspace(errors.min() - 1, errors.max() + 1, 70)
        for column, label, color in [("persistence", "Persistence", "#94A3B8"), ("prediction", model_name, model_color)]:
            axes[0].scatter(frame.target, frame[column], s=9, alpha=.3, label=label, color=color)
            axes[1].hist(frame[column] - frame.target, bins=bins, alpha=.55, label=label, color=color)
        limits = [min(frame.target.min(), frame.prediction.min()), max(frame.target.max(), frame.prediction.max())]
        axes[0].plot(limits, limits, "--", color="#334155", lw=1)
        axes[0].set(title="Thực tế và dự báo", xlabel="Target (Wh)", ylabel="Dự báo (Wh)")
        axes[1].axvline(0, color="#334155", lw=1)
        axes[1].set(title="Phân phối residual", xlabel="Dự báo − thực tế (Wh)", ylabel="Số mẫu")
        for ax in axes:
            ax.legend()
        fig.savefig(destination / "residuals.png", dpi=140)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
        for ax, sign, label in zip(axes, (1, -1), ("Bước tăng lớn nhất", "Bước giảm lớn nhất")):
            center = int((frame.delta * sign).to_numpy().argmax())
            subset = frame.iloc[max(0, center - 12):min(len(frame), center + 13)]
            dates = pd.to_datetime(subset.timestamp)
            for column, title, color in [("target", "Thực tế", "#0F172A"), ("persistence", "Persistence", "#94A3B8"),
                                          ("prediction", model_name, model_color)]:
                ax.plot(dates, subset[column], label=title, color=color, lw=1.5)
            ax.axvline(pd.Timestamp(frame.iloc[center].timestamp), color="#DC2626", ls="--", lw=1)
            ax.set(title=f"{label}: Δ = {frame.iloc[center].delta:.0f} Wh", ylabel="Wh")
            ax.legend(ncol=3, fontsize=8)
            ax.tick_params(axis="x", rotation=15)
        fig.savefig(destination / "events.png", dpi=140)
        plt.close(fig)
        write_json(meta, signature)
    return {name: "data:image/png;base64," + base64.b64encode((destination / f"{name}.png").read_bytes()).decode()
            for name in names}


def load_runs(report_dir):
    manifest = json.loads((report_dir / "run_manifest.json").read_text(encoding="utf-8"))
    runs = []
    manifest["runs"] = [c for c in manifest["runs"] if task_of(c)=="regression"]
    # Keep the completed top10 regression as a report comparison, outside training selection.
    saved_path=report_dir/'cnn_regression_top10/history.json'
    if saved_path.exists() and not any(c['name']=='cnn_regression_top10' for c in manifest['runs']):
        saved=json.loads(saved_path.read_text(encoding='utf-8'))
        if saved['status'] in ('completed','early_stopped') and saved['fingerprint']==manifest['fingerprint']:
            manifest['runs'].append(saved['config'])
    for config in manifest["runs"]:
        folder = report_dir / config["name"]
        history_path = folder / "history.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else {}
        if history and (not compatible_config(history["config"],config) or history["fingerprint"] != manifest["fingerprint"]):
            raise ValueError(f"Artifact không khớp manifest: {config['name']}")
        run = dict(name=config["name"], config=config, history=history, predictions=[], groups=[], examples=[], csv={})
        if history.get("validation_metrics"):
            for filename, key in [("validation_predictions.csv", "predictions"),
                                  ("group_metrics.csv", "groups"), ("examples.csv", "examples")]:
                frame = pd.read_csv(folder / filename)
                run[key] = json.loads(frame.to_json(orient="records", double_precision=15))
                run["csv"][filename] = (folder / filename).read_text(encoding="utf-8")
        rows = []
        for e in history.get("epochs", []):
            row = {k: e[k] for k in ("epoch", "train_batch_loss", "score", "lr", "seconds")}
            for phase in ("train_eval", "validation"):
                row.update({f"{phase}_{k}": v for k, v in e[phase].items() if k!="classification"})
            rows.append(row)
        run["csv"]["history.csv"] = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
        run["images"] = make_figures(run, folder)
        runs.append(run)
    return manifest, runs


def _regression_report(report_dir):
    from data import TASK
    report_dir = Path(report_dir)
    if not (report_dir / "run_manifest.json").exists():
        return
    registered=json.loads((report_dir/"run_manifest.json").read_text(encoding="utf-8"))
    if registered.get("task") != TASK or any(c.get("model") not in ("cnn_transformer","cnn_lstm") for c in registered["runs"]):
        build_previous_report(report_dir)
        from train import DEFAULTS, Config_parameter
        from data import TASK
        finals = [{**DEFAULTS,**c} for c in Config_parameter if task_of(c)=="regression"]
        manifest = dict(task=TASK, runs=finals, fingerprint=registered["fingerprint"])
        runs = [dict(name=c["name"],config=c,history={},predictions=[],groups=[],examples=[],images={},csv={}) for c in manifest["runs"]]
    else:
        manifest, runs = load_runs(report_dir)
    if not runs:
        return
    for run in runs:
        run["cohorts"] = {"validation":dict(metrics=run["history"].get("validation_metrics") or run["history"].get("best_metrics") or {},
            predictions=run["predictions"],groups=run["groups"],examples=run["examples"],images=run["images"])}
    metrics, attention = attach_test(report_dir, manifest, runs)
    previous_path = report_dir/PREVIOUS_PAGE
    if previous_path.exists():
        old, _ = embedded_data(previous_path)
        if any(old["manifest"]["fingerprint"][key] != manifest["fingerprint"][key] for key in ("csv_sha256","split_sha256")):
            raise ValueError("Kết quả cũ và mới khác dữ liệu/split; không thể gộp so sánh")
        for run in old["runs"]:
            run["legacy"] = True
        runs.extend(old["runs"])
        metrics.extend(old["metrics"])
        attention.extend(old["attention"])
    summary = []
    for run in runs:
        h = run["history"]
        m = h.get("validation_metrics") or h.get("best_metrics") or {}
        summary.append(dict(run=run["name"], window=run["config"]["window"], status=h.get("status", "pending"),
                            best_epoch=h.get("best_epoch"), score=h.get("best_score"),
                            **m))
    baseline = next((r["history"]["persistence"] for r in runs if r["history"].get("persistence")), None)
    if baseline:
        summary.append(dict(run="persistence", window=None, status="no_training", best_epoch=None, score=1.0, **baseline))
    summary_csv = pd.DataFrame(summary).to_csv(index=False, lineterminator="\n")
    if registered.get("task") == manifest.get("task"):
        (report_dir / "run_summary_regression.csv").write_text(summary_csv, encoding="utf-8")
    selection = report_dir / "selection_regression.json"
    chosen = json.loads(selection.read_text(encoding="utf-8")) if selection.exists() else None
    if chosen and (chosen.get("run") not in {c["name"] for c in manifest["runs"]} or chosen.get("fingerprint") != manifest["fingerprint"]):
        chosen = None
    data = dict(mode="current",manifest=manifest, runs=runs, generated=timestamp(), summary_csv=summary_csv,
                metrics=metrics,attention=attention,sources=[],
                selection=chosen if registered.get("task")==manifest.get("task") else None)
    return write_dashboard(report_dir / "regression_results.html", data)



def _classification_report(report_dir):
    folder=Path(report_dir);manifest_path=folder/'run_manifest.json'
    if not manifest_path.exists():return
    registered=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest = dict(registered,runs=[c for c in registered['runs'] if task_of(c)=='classification'])
    if not manifest['runs']:return
    runs=[]
    for c in manifest['runs']:
        path=folder/c['name']/'history.json'
        h=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if h and not compatible_config(h['config'],c):raise ValueError('History config mismatch: '+c['name'])
        csv={}
        for name in ['validation_predictions.csv','history.json']:
            path=folder/c['name']/name
            if path.exists():csv[name]=path.read_text(encoding='utf-8')
        rows=[]
        for e in h.get('epochs',[]):
            rows.append(dict(epoch=e['epoch'],train_loss=e['train_batch_loss'],val_loss=e['validation']['loss'],val_f1=e['validation']['f1'],val_accuracy=e['validation']['accuracy'],lr=e['lr']))
        csv['history.csv']=pd.DataFrame(rows).to_csv(index=False)
        runs.append(dict(name=c['name'],config=c,history=h,csv=csv))
    tests=[];test_path=folder/'test/classification/manifest.json'
    if test_path.exists():
        t=json.loads(test_path.read_text(encoding='utf-8'))
        if t.get('task')==TASK and t.get('status')=='completed':
            for name,digest in t['artifact_hashes'].items():
                if sha256(folder/'test/classification'/name)!=digest:raise ValueError('Test artifact changed: '+name)
            for source in t['identity']['runs']:
                history=next(r['history'] for r in runs if r['name']==source['name'])
                if history.get('checkpoint_sha256')!=source['checkpoint_sha256']:raise ValueError('Test checkpoint differs from training')
            tests=json.loads((folder/'test/classification/metrics.json').read_text(encoding='utf-8'))
    data=dict(task=TASK,runs=runs,test=tests,generated=timestamp())
    target=folder/'classification_results.html'
    data['previous']=(folder/'regression_results.html').exists()
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    temporary=target.with_suffix('.html.tmp');temporary.write_text(CLASS_HTML.replace('__DATA__',payload),encoding='utf-8');temporary.replace(target)
    return target


CLASS_HTML = r'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Coursework · CNN-Transformer classifier</title><style>
:root{--bg:#f4f6f9;--surface:#fff;--ink:#1f2430;--muted:#6b7280;--line:#e5e7eb;--blue:#2563eb;--hl:#eff6ff;--green:#15803d;--orange:#c2410c}
[data-theme=dark]{--bg:#0e1117;--surface:#171b24;--ink:#e6e9ef;--muted:#9aa3b2;--line:#2a3140;--blue:#80b0ff;--hl:#1c2a43;--green:#86dca4;--orange:#ffb080}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Segoe UI",Arial,sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.top{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--line)}.top-inner{max-width:1540px;margin:auto;padding:13px 24px;display:flex;align-items:center;justify-content:space-between;gap:18px}.brand{display:flex;align-items:center;gap:11px}.brand-icon{width:32px;height:32px;border-radius:8px;background:var(--blue);color:var(--surface);display:grid;place-items:center;font-weight:750}.brand strong{font-size:15px}.sub,small{color:var(--muted);font-size:12px}.page-link{font-size:12px}.actions,.controls,.tabs,.seg,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
main{max-width:1540px;margin:auto;padding:24px 24px 60px}h1{font-size:25px;letter-spacing:-.6px;margin:0 0 6px}h2{font-size:15px;margin:0 0 14px}h3{font-size:14px;margin:0 0 8px}p{margin:8px 0}button,select,input{font:inherit;font-size:12px;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 10px}button,select{cursor:pointer}button:hover,select:hover{border-color:var(--blue)}button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--blue);outline-offset:3px}button.active{background:var(--hl);border-color:var(--blue);color:var(--blue)}button:disabled{cursor:default;opacity:.45}label{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--muted)}
.heading{display:flex;justify-content:space-between;align-items:start;gap:20px;margin-bottom:20px}.eyebrow{font-size:11px;letter-spacing:1.4px;text-transform:uppercase;font-weight:650;color:var(--blue);margin-bottom:7px}.controls{padding:12px 0;gap:18px}.controls select{max-width:340px}.tabs{gap:0;border-bottom:1px solid var(--line);margin:10px 0 20px;overflow:auto;flex-wrap:nowrap}.tabs button{border:0;border-radius:0;white-space:nowrap;padding:12px 17px;background:none;border-bottom:2px solid transparent;color:var(--muted);font-weight:600}.tabs button.active{color:var(--blue);border-bottom-color:var(--blue);background:none}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:20px}.kpi{padding:15px 18px;background:var(--surface);border:1px solid var(--line);border-radius:10px}.kpi strong{font-size:27px;letter-spacing:-.8px;display:block;font-variant-numeric:tabular-nums;margin:4px 0}.kpi .unit{font-size:11px;color:var(--muted);font-weight:400}.gain{font-size:11px;color:var(--green)}.gain.negative{color:var(--orange)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:16px;min-width:0;box-shadow:0 1px 2px #00000003}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;align-items:start}.grid>.card{margin-bottom:0}.grid{margin-bottom:16px}.scroll{overflow:auto;max-height:440px}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th,td{padding:9px 11px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:600;font-size:11px;background:var(--surface);position:sticky;top:0;z-index:1}th:first-child,td:first-child{text-align:left}tr.chosen{background:var(--hl)}tbody tr:hover{background:var(--hl)}.note{padding:11px 14px;background:var(--hl);border-radius:6px;font-size:12px;margin:12px 0;color:var(--ink)}.badge{display:inline-block;border-radius:30px;padding:3px 9px;background:var(--hl);font-size:11px;color:var(--blue)}.warn{color:var(--orange)}.good{color:var(--green)}.insights{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:16px}.insight{border-left:2px solid var(--blue);padding:4px 14px;font-size:12px}.insight b{display:block;font-size:13px;margin-bottom:5px}.empty{padding:35px 12px;text-align:center;color:var(--muted);font-size:13px}.empty strong{display:block;color:var(--ink);font-size:16px;margin-bottom:7px}.hash,pre{font:11px/1.6 Consolas,monospace;overflow-wrap:anywhere;white-space:pre-wrap}details{margin-top:12px}summary{cursor:pointer;font-weight:600;font-size:12px;padding:5px 0}img{width:100%;height:auto;border-radius:6px}figure{margin:0}footer{font-size:11px;color:var(--muted);border-top:1px solid var(--line);margin-top:24px;padding-top:14px;display:flex;justify-content:space-between;gap:12px}
.chart svg{width:100%;height:auto;display:block;touch-action:none}.chart-tools{display:flex;gap:7px;align-items:center;justify-content:flex-end;margin-bottom:4px}.chart-tools span{font-size:10px;color:var(--muted);margin-right:auto}.chart-tools button{padding:3px 7px;font-size:10px}.legend{gap:6px;margin-top:6px}.legend button{padding:3px 5px;font-size:11px;border-color:transparent;background:none}.legend button.off{opacity:.35;text-decoration:line-through}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}.chart-tooltip{position:fixed;z-index:100;pointer-events:none;display:none;background:#111827;color:#f8fafc;padding:10px 12px;border-radius:7px;font-size:11px;box-shadow:0 6px 24px #0003;max-width:360px}.chart-tooltip span{display:block;margin-top:4px}.chart-tooltip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px}.hint{font-size:11px;color:var(--muted);margin:6px 0 10px}.seg{margin:0 0 12px}.cm{max-width:480px;margin:auto}.metric-switch{display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:12px}[hidden]{display:none!important}
@media(max-width:800px){main{padding:18px 12px 40px}.top-inner{padding:11px 12px}.brand-icon{display:none}.heading{display:block}.heading>.badge{margin-top:10px}.grid{grid-template-columns:1fr}.insights{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.controls{gap:10px}.controls label{flex-wrap:wrap}.controls select{max-width:240px}.tabs button{padding:10px 12px}.card{padding:14px}.actions{justify-content:flex-end}.page-link{max-width:150px}footer{display:block}.kpi strong{font-size:24px}}
@media print{.top,.controls,.tabs,.chart-tools,.legend button,footer{display:none}.card,.kpi{break-inside:avoid;box-shadow:none}body{background:white}}

.matrix td{text-align:center;font-size:16px;font-weight:600}.matrix th{text-align:center}.chart svg{max-height:310px}.chart circle{opacity:0}.chart circle:hover{opacity:1}.legend span{font-size:11px;margin-right:14px}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
</style></head><body><header class="top"><div class="top-inner"><div><strong>CNN–Transformer · Phân lớp biến động</strong><div class="sub">10/35 feature · 2 giờ · Weighted CE và Focal Loss</div></div><a id="previous" href="regression_results.html">Kết quả hồi quy</a></div></header><main>
<div class="heading"><div><div class="eyebrow">Phân loại 3 mức biến động 10 phút tới</div><h1>So sánh hai loss</h1><div class="sub">Best và early stopping theo validation Macro-F1; không chọn bằng test</div></div></div>
<div class="controls"><label>Run <select id="run"></select></label><span id="status" class="sub"></span></div><nav class="tabs"><button data-tab="overview">So sánh</button><button data-tab="learning">Quá trình học</button><button data-tab="confusion">Confusion matrix</button><button data-tab="details">Checkpoint & CSV</button></nav><div id="kpis" class="kpis"></div><div id="view"></div><footer id="stamp"></footer></main>
<script id="data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),names=['Nhẹ','Vừa','Mạnh'];
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const fmt=(v,n=4)=>v==null?'—':(+v).toLocaleString('vi-VN',{minimumFractionDigits:n,maximumFractionDigits:n});
const label=r=>(r.config.model==='cnn_lstm'?'CNN–LSTM · ':'CNN–Transformer · ')+(r.config.loss==='focal'?'Focal γ=2':'Weighted CE')+' · '+r.config.num_features+' feature',color=r=>r.config.model==='cnn_lstm'?'#db2777':r.config.num_features===35?'#059669':r.config.loss==='focal'?'#f97316':'#2563eb',metric=r=>r.history.validation_metrics||r.history.best_metrics||{};
let selected=D.runs[0].name,tab='overview';const current=()=>D.runs.find(r=>r.name===selected);
const card=(t,b)=>'<section class="card"><h2>'+esc(t)+'</h2>'+b+'</section>',row=a=>'<tr>'+a.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
function table(headers,rows){return '<div class="scroll"><table><thead>'+row(headers.map(esc))+'</thead><tbody>'+rows.join('')+'</tbody></table></div>'}
function plot(series,labels,unit){const W=1000,H=290,L=65,T=16,B=45,w=W-L-20,h=H-T-B,values=series.flatMap(s=>s.y.filter(v=>v!=null));if(!values.length)return '<div class="empty">Chưa có epoch hoàn chỉnh</div>';const hi=Math.max(...values,0)*1.08||1,x=i=>L+i/Math.max(1,labels.length-1)*w,y=v=>T+h-v/hi*h;let s='<div class="chart"><svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+esc(unit)+'">';for(let i=0;i<=4;i++){let v=hi*i/4;s+='<line x1="'+L+'" x2="980" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#e5e7eb"/><text x="55" y="'+(y(v)+4)+'" text-anchor="end" fill="#6b7280" font-size="11">'+fmt(v,2)+'</text>'}for(let i=0;i<labels.length;i++)if(i%Math.max(1,Math.ceil(labels.length/8))===0||i===labels.length-1)s+='<text x="'+x(i)+'" y="273" text-anchor="middle" fill="#6b7280" font-size="11">'+esc(labels[i])+'</text>';series.forEach(line=>{let path='';line.y.forEach((v,i)=>{if(v!=null)path+=(path?'L':'M')+x(i)+','+y(v)});s+='<path d="'+path+'" fill="none" stroke="'+line.color+'" stroke-width="1.8"/>';line.y.forEach((v,i)=>{if(v!=null)s+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="5" fill="'+line.color+'"><title>'+esc(line.name+' · '+labels[i]+': '+fmt(v))+'</title></circle>'})});return s+'</svg><div class="legend">'+series.map(l=>'<span><i style="background:'+l.color+'"></i>'+esc(l.name)+'</span>').join('')+'</div></div>'}
function confusion(m,normalized){if(!m?.cm)return '<div class="empty">Chưa có best checkpoint</div>';return '<table class="matrix"><thead>'+row(['Thật / Dự đoán',...names])+'</thead><tbody>'+m.cm.map((a,i)=>'<tr><th>'+names[i]+'</th>'+a.map(v=>{let total=a.reduce((x,y)=>x+y,0),p=total?v/total:0;return '<td style="background:rgba(37,99,235,'+(.06+.8*p)+');color:'+(p>.6?'white':'#16324d')+'">'+(normalized?(total?fmt(p*100,1)+'%':'—'):fmt(v,0))+'</td>'}).join('')+'</tr>').join('')+'</tbody></table>'}
function overview(){let html=card('Validation · cùng split, seed và ngân sách',table(['Loss','Epoch','Best epoch','Val loss','Macro-F1 ↑','Accuracy','Macro-Precision','Macro-Recall'],D.runs.map(r=>{let h=r.history,m=metric(r);return row([label(r),h.epochs?.length||0,h.best_epoch||'—',fmt(m.loss),fmt(m.f1),fmt(m.accuracy),fmt(m.precision),fmt(m.recall)])}))+'<p class="hint">Loss Weighted CE và Focal có định nghĩa khác nhau; so chất lượng bằng Macro-F1 và từng lớp.</p>');let n=Math.max(0,...D.runs.map(r=>r.history.epochs?.length||0));html+=card('Validation Macro-F1 · hai run',plot(D.runs.map(r=>({name:label(r),color:color(r),y:(r.history.epochs||[]).map(e=>e.validation.f1)})),Array.from({length:n},(_,i)=>'E'+(i+1)),'Macro-F1'));if(D.test.length)html+=card('Test · checkpoint đã khóa bằng validation',table(['Run','N','Loss','Macro-F1','Accuracy','Precision','Recall'],D.test.map(m=>row([esc(m.run),m.n,fmt(m.loss),fmt(m.f1),fmt(m.accuracy),fmt(m.precision),fmt(m.recall)]))));return html}
function learning(){const r=current(),E=r.history.epochs||[],labels=E.map(e=>'E'+e.epoch);return '<div class="grid">'+card(label(r)+' · loss',plot([{name:'Train batch',color:'#94a3b8',y:E.map(e=>e.train_batch_loss)},{name:'Train eval',color:'#2563eb',y:E.map(e=>e.train_eval.loss)},{name:'Validation',color:'#f97316',y:E.map(e=>e.validation.loss)}],labels,'Loss'))+card(label(r)+' · Macro-F1',plot([{name:'Train',color:'#2563eb',y:E.map(e=>e.train_eval.f1)},{name:'Validation',color:'#f97316',y:E.map(e=>e.validation.f1)}],labels,'F1'))+'</div>'+card('Từng epoch',table(['Epoch','Train loss','Val loss','F1 Macro Val','Accuracy Val','LR','Giây'],E.map(e=>row([String(e.epoch)+(e.epoch===r.history.best_epoch?' ★':''),fmt(e.train_batch_loss),fmt(e.validation.loss),fmt(e.validation.f1),fmt(e.validation.accuracy),fmt(e.lr,6),fmt(e.seconds,1)]))))}
function matrices(){let m=metric(current()),html='<div class="grid">'+card('Best validation · số mẫu',confusion(m,false))+card('Best validation · tỷ lệ theo lớp thật',confusion(m,true))+'</div>';if(m.per_class)html+=card('Từng lớp · validation',table(['Lớp','Support','Precision','Recall','F1'],m.per_class.map(p=>row([names[p.label],fmt(p.support,0),fmt(p.precision),fmt(p.recall),fmt(p['f1-score'])]))));let test=D.test.find(t=>t.run===selected);if(test)html+='<div class="grid">'+card('Test · số mẫu',confusion(test,false))+card('Test · theo lớp thật',confusion(test,true))+'</div>';return html}
function details(){let r=current(),h=r.history;return card('Input và cân bằng lớp','<p class="hash">'+esc((h.feature_names||[]).join(', '))+'</p>'+table(['Lớp','N Train','Trọng số CE'],names.map((n,i)=>row([n,h.class_counts?.[i]??'—',fmt(h.class_weights?.[i],6)])))+'<p class="hint">w ∝ 1/√frequency, chuẩn hóa Σ p·w=1; Focal γ=2 không dùng trọng số này.</p>')+card('Config / provenance','<pre>'+esc(JSON.stringify({config:r.config,scaler:h.scaler,fingerprint:h.fingerprint,checkpoint:h.checkpoint_sha256},null,2))+'</pre>')+card('CSV / history nhúng','<div class="actions">'+Object.keys(r.csv).map(n=>'<button data-csv="'+esc(n)+'">'+esc(n)+'</button>').join('')+'</div>')}
function render(){let r=current(),m=metric(r);$('run').innerHTML=D.runs.map(r=>'<option value="'+r.name+'"'+(r.name===selected?' selected':'')+'>'+label(r)+'</option>').join('');$('status').textContent=(r.history.status||'Chưa chạy')+' · best epoch '+(r.history.best_epoch||'—');$('kpis').innerHTML=[['Macro-F1','f1'],['Accuracy','accuracy'],['Macro-Precision','precision'],['Macro-Recall','recall']].map(([t,k])=>'<div class="kpi"><div class="sub">'+t+'</div><strong>'+fmt(m[k])+'</strong><div class="sub">Validation · best checkpoint</div></div>').join('');$('view').innerHTML=({overview,learning,confusion:matrices,details}[tab])();document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab));document.querySelectorAll('[data-csv]').forEach(b=>b.onclick=()=>{let a=document.createElement('a'),u=URL.createObjectURL(new Blob(['\ufeff'+r.csv[b.dataset.csv]],{type:'text/plain;charset=utf-8'}));a.href=u;a.download=r.name+'_'+b.dataset.csv;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)})}
$('run').onchange=e=>{selected=e.target.value;render()};document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;render()});$('stamp').textContent='HTML offline · '+D.generated;$('previous').hidden=!D.previous;render();
</script></body></html>'''


def build_report(report_dir):
    folder=Path(report_dir)
    if not (folder/'run_manifest.json').exists():return
    pages=[('classification','Phân loại',_classification_report(folder)),('regression','Hồi quy',_regression_report(folder))]
    pages=[(key,title,path) for key,title,path in pages if path]
    buttons=''.join(f'<button onclick="show(\'{key}\')">{title}</button>' for key,title,_ in pages)
    frames=''.join(f'<iframe id="{key}" title="{title}" srcdoc="{escape(path.read_text(encoding="utf-8"),quote=True)}"></iframe>' for key,title,path in pages)
    index=folder/'report_all_models.html'
    html='<!doctype html><html lang="vi"><meta charset="utf-8"><title>Coursework · Các model</title><style>body{margin:0;font-family:Segoe UI,Arial;background:#f4f6f9}nav{height:48px;display:flex;align-items:center;gap:12px;padding:0 20px;border-bottom:1px solid #e5e7eb;background:white}button{padding:7px 18px;cursor:pointer;border:1px solid #cbd5e1;background:white;border-radius:6px}button.active{background:#eff6ff;color:#2563eb;border-color:#2563eb}iframe{width:100%;height:calc(100vh - 49px);border:0;display:none}iframe.active{display:block}</style><nav><strong>CNN–Transformer</strong>'+buttons+'</nav>'+frames+"<script>function show(key){document.querySelectorAll('iframe').forEach(f=>f.classList.toggle('active',f.id===key));document.querySelectorAll('button').forEach(b=>b.classList.toggle('active',b.getAttribute('onclick').includes(key)))}show('"+(pages[0][0] if pages else '')+"');</script></html>"
    temporary=index.with_suffix('.html.tmp');temporary.write_text(html,encoding='utf-8');temporary.replace(index)
    return index


HTML = r'''<!doctype html>
<html lang="vi" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coursework · Kết quả thực nghiệm</title><style>
:root{--bg:#f4f6f9;--surface:#fff;--ink:#1f2430;--muted:#6b7280;--line:#e5e7eb;--blue:#2563eb;--hl:#eff6ff;--green:#15803d;--orange:#c2410c}
[data-theme=dark]{--bg:#0e1117;--surface:#171b24;--ink:#e6e9ef;--muted:#9aa3b2;--line:#2a3140;--blue:#80b0ff;--hl:#1c2a43;--green:#86dca4;--orange:#ffb080}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Segoe UI",Arial,sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.top{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--line)}.top-inner{max-width:1540px;margin:auto;padding:13px 24px;display:flex;align-items:center;justify-content:space-between;gap:18px}.brand{display:flex;align-items:center;gap:11px}.brand-icon{width:32px;height:32px;border-radius:8px;background:var(--blue);color:var(--surface);display:grid;place-items:center;font-weight:750}.brand strong{font-size:15px}.sub,small{color:var(--muted);font-size:12px}.page-link{font-size:12px}.actions,.controls,.tabs,.seg,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
main{max-width:1540px;margin:auto;padding:24px 24px 60px}h1{font-size:25px;letter-spacing:-.6px;margin:0 0 6px}h2{font-size:15px;margin:0 0 14px}h3{font-size:14px;margin:0 0 8px}p{margin:8px 0}button,select,input{font:inherit;font-size:12px;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 10px}button,select{cursor:pointer}button:hover,select:hover{border-color:var(--blue)}button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--blue);outline-offset:3px}button.active{background:var(--hl);border-color:var(--blue);color:var(--blue)}button:disabled{cursor:default;opacity:.45}label{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--muted)}
.heading{display:flex;justify-content:space-between;align-items:start;gap:20px;margin-bottom:20px}.eyebrow{font-size:11px;letter-spacing:1.4px;text-transform:uppercase;font-weight:650;color:var(--blue);margin-bottom:7px}.controls{padding:12px 0;gap:18px}.controls select{max-width:340px}.tabs{gap:0;border-bottom:1px solid var(--line);margin:10px 0 20px;overflow:auto;flex-wrap:nowrap}.tabs button{border:0;border-radius:0;white-space:nowrap;padding:12px 17px;background:none;border-bottom:2px solid transparent;color:var(--muted);font-weight:600}.tabs button.active{color:var(--blue);border-bottom-color:var(--blue);background:none}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:20px}.kpi{padding:15px 18px;background:var(--surface);border:1px solid var(--line);border-radius:10px}.kpi strong{font-size:27px;letter-spacing:-.8px;display:block;font-variant-numeric:tabular-nums;margin:4px 0}.kpi .unit{font-size:11px;color:var(--muted);font-weight:400}.gain{font-size:11px;color:var(--green)}.gain.negative{color:var(--orange)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:16px;min-width:0;box-shadow:0 1px 2px #00000003}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;align-items:start}.grid>.card{margin-bottom:0}.grid{margin-bottom:16px}.scroll{overflow:auto;max-height:440px}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th,td{padding:9px 11px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:600;font-size:11px;background:var(--surface);position:sticky;top:0;z-index:1}th:first-child,td:first-child{text-align:left}tr.chosen{background:var(--hl)}tbody tr:hover{background:var(--hl)}.note{padding:11px 14px;background:var(--hl);border-radius:6px;font-size:12px;margin:12px 0;color:var(--ink)}.badge{display:inline-block;border-radius:30px;padding:3px 9px;background:var(--hl);font-size:11px;color:var(--blue)}.warn{color:var(--orange)}.good{color:var(--green)}.insights{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:16px}.insight{border-left:2px solid var(--blue);padding:4px 14px;font-size:12px}.insight b{display:block;font-size:13px;margin-bottom:5px}.empty{padding:35px 12px;text-align:center;color:var(--muted);font-size:13px}.empty strong{display:block;color:var(--ink);font-size:16px;margin-bottom:7px}.hash,pre{font:11px/1.6 Consolas,monospace;overflow-wrap:anywhere;white-space:pre-wrap}details{margin-top:12px}summary{cursor:pointer;font-weight:600;font-size:12px;padding:5px 0}img{width:100%;height:auto;border-radius:6px}figure{margin:0}footer{font-size:11px;color:var(--muted);border-top:1px solid var(--line);margin-top:24px;padding-top:14px;display:flex;justify-content:space-between;gap:12px}
.chart svg{width:100%;height:auto;display:block;touch-action:none}.chart-tools{display:flex;gap:7px;align-items:center;justify-content:flex-end;margin-bottom:4px}.chart-tools span{font-size:10px;color:var(--muted);margin-right:auto}.chart-tools button{padding:3px 7px;font-size:10px}.legend{gap:6px;margin-top:6px}.legend button{padding:3px 5px;font-size:11px;border-color:transparent;background:none}.legend button.off{opacity:.35;text-decoration:line-through}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}.chart-tooltip{position:fixed;z-index:100;pointer-events:none;display:none;background:#111827;color:#f8fafc;padding:10px 12px;border-radius:7px;font-size:11px;box-shadow:0 6px 24px #0003;max-width:360px}.chart-tooltip span{display:block;margin-top:4px}.chart-tooltip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px}.hint{font-size:11px;color:var(--muted);margin:6px 0 10px}.seg{margin:0 0 12px}.cm{max-width:480px;margin:auto}.metric-switch{display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:12px}[hidden]{display:none!important}
@media(max-width:800px){main{padding:18px 12px 40px}.top-inner{padding:11px 12px}.brand-icon{display:none}.heading{display:block}.heading>.badge{margin-top:10px}.grid{grid-template-columns:1fr}.insights{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.controls{gap:10px}.controls label{flex-wrap:wrap}.controls select{max-width:240px}.tabs button{padding:10px 12px}.card{padding:14px}.actions{justify-content:flex-end}.page-link{max-width:150px}footer{display:block}.kpi strong{font-size:24px}}
@media print{.top,.controls,.tabs,.chart-tools,.legend button,footer{display:none}.card,.kpi{break-inside:avoid;box-shadow:none}body{background:white}}
</style></head><body>
<header class="top"><div class="top-inner"><div class="brand"><span class="brand-icon">A</span><div><strong>Appliances forecasting</strong><div class="sub">Coursework · kết quả thực nghiệm</div></div></div><div class="actions"><a id="otherPage" class="page-link"></a><a href="classification_results.html" id="classifiers" class="page-link">Kết quả classifier</a><button id="theme" aria-label="Đổi giao diện sáng tối">Sáng / Tối</button></div></div></header>
<main><div class="heading"><div><div class="eyebrow" id="eyebrow"></div><h1 id="title"></h1><div class="sub" id="description"></div></div><span id="reportState" class="badge"></span></div>
<div class="controls"><label>Model <select id="run"></select></label><label>Tập <select id="split"><option value="validation">Validation</option><option value="test">Test</option></select></label><span id="status" class="sub"></span></div>
<nav class="tabs" aria-label="Nội dung báo cáo"><button data-tab="overview" class="active">Tổng quan</button><button data-tab="learning">Quá trình học</button><button data-tab="predictions">Dự báo</button><button data-tab="diagnostics">Phân tích lỗi</button><button data-tab="attention">Attention</button><button data-tab="provenance">Chi tiết & CSV</button></nav>
<div id="kpis" class="kpis"></div><div id="view"></div>
<footer><span>Chọn checkpoint bằng validation · Test chỉ dùng đánh giá · CSV giữ độ chính xác gốc</span><span id="stamp"></span></footer></main><div id="tooltip" class="chart-tooltip"></div>
<script id="data" type="application/json">__PAYLOAD__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),previous=D.mode==='previous';
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const valid=v=>v!==null&&v!==undefined&&Number.isFinite(+v),fmt=(v,n=3)=>valid(v)?(+v).toLocaleString('vi-VN',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const names={pending:'Chưa chạy',running:'Đang chạy',completed:'Hoàn tất',early_stopped:'Early stopping',interrupted:'Bị ngắt',failed:'Lỗi'};
const label=r=>r.legacy||previous?'Transformer 2 giờ · cũ':r.config.model==='cnn_lstm'?'CNN–LSTM · '+r.config.num_features+' feature + classifier':r.config.guided?'CNN-Transformer · '+r.config.num_features+' feature + classifier':'CNN-Transformer · '+r.config.num_features+' feature';
const color=r=>r.legacy||previous?'#9333ea':r.config.model==='cnn_lstm'?'#db2777':r.config.guided?'#059669':r.config.num_features===10?'#ea580c':'#2563eb';
const current=()=>D.runs.find(r=>r.name===selected),metric=r=>r.cohorts[$('split').value]?.metrics||{},palette=['#2563eb','#f97316','#16a34a','#9333ea'];
let selected=((D.runs.some(r=>r.name===D.selection?.run)?D.selection.run:null)||D.runs.find(r=>valid(r.history.best_score))?.name||D.runs[0].name),tab='overview',kind='change',groupMetric='mae',scope='first',charts=[];
function table(headers,rows){return '<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table></div>'}
const row=(values,cls='')=>'<tr class="'+cls+'">'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
const cell=(v,n=3)=>'<span title="'+esc(v)+'">'+fmt(v,n)+'</span>';
const card=(title,body)=>'<section class="card"><h2>'+esc(title)+'</h2>'+body+'</section>';
const empty=(title,text='')=>'<div class="empty"><strong>'+esc(title)+'</strong>'+esc(text)+'</div>';
function download(name,text,type='text/csv;charset=utf-8'){const a=document.createElement('a'),url=URL.createObjectURL(new Blob([type.startsWith('text/csv')?'\ufeff':'',text],{type}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function persistence(){const m=D.metrics.find(m=>m.method==='persistence'&&m.split===$('split').value);return m||($('split').value==='validation'?current().history.persistence:null)}
function plot(series,labels,unit='Wh',bars=false,mark=null){if(!series.some(s=>s.y.some(valid)))return empty('Chưa có số liệu');let id='chart'+charts.length;charts.push({id,series,labels,unit,bars,mark,hidden:new Set(),range:[0,labels.length-1]});return '<div class="chart" id="'+id+'"><div class="chart-tools"><span>'+(bars?'Di chuột để xem giá trị':'Rê chuột xem số liệu · kéo ngang để phóng to')+'</span><button data-reset>Đặt lại</button><button data-svg>SVG</button></div><div class="plot"></div><div class="legend"></div></div>'}
function draw(c){
 const el=$(c.id);if(!el)return;const series=c.series.filter(s=>!c.hidden.has(s.name)),[a,b]=c.range,W=1000,H=300,L=66,R=20,T=18,B=54,w=W-L-R,h=H-T-B;
 const values=series.flatMap(s=>s.y.slice(a,b+1).filter(valid));let lo=Math.min(0,...values),hi=Math.max(0,...values);if(hi===lo)hi=lo+1;let pad=(hi-lo)*.07;hi+=pad;if(lo<0)lo-=pad;
 const x=i=>L+(c.bars?(i-a+.5)/(b-a+1):(i-a)/Math.max(1,b-a))*w,y=v=>T+(hi-v)/(hi-lo)*h;
 let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+esc(c.unit)+'"><rect width="1000" height="300" fill="var(--surface)"/>';
 for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4,Y=y(v);svg+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+Y+'" y2="'+Y+'" stroke="var(--line)"/><text x="'+(L-10)+'" y="'+(Y+4)+'" text-anchor="end" fill="var(--muted)" font-size="11">'+fmt(v,Math.abs(hi)<.01?5:1)+'</text>'}
 let step=Math.max(1,Math.ceil((b-a+1)/7));for(let i=a;i<=b;i++){if((i-a)%step===0||i===b)svg+='<text x="'+x(i)+'" y="'+(H-B+23)+'" text-anchor="middle" fill="var(--muted)" font-size="10">'+esc(c.labels[i])+'</text>'}
 if(c.mark!==null&&c.mark>=a&&c.mark<=b)svg+='<line x1="'+x(c.mark)+'" x2="'+x(c.mark)+'" y1="'+T+'" y2="'+(H-B)+'" stroke="#16a34a" stroke-dasharray="4 4"/>';
 series.forEach((s,j)=>{if(c.bars){let bw=Math.min(65,w/(b-a+1)*.76/Math.max(1,series.length));for(let i=a;i<=b;i++){let v=s.y[i];if(valid(v))svg+='<rect x="'+(x(i)+(j-(series.length-1)/2)*bw-bw*.45)+'" y="'+y(Math.max(v,0))+'" width="'+bw*.9+'" height="'+Math.max(.8,Math.abs(y(v)-y(0)))+'" rx="2" fill="'+s.color+'"/>'}}
 else{let path='',pen=false;for(let i=a;i<=b;i++){let v=s.y[i];if(!valid(v)){pen=false;continue}path+=(pen?'L':'M')+x(i).toFixed(2)+','+y(v).toFixed(2);pen=true}svg+='<path d="'+path+'" fill="none" stroke="'+s.color+'" stroke-width="1.6"/>'}});
 svg+='<text x="'+L+'" y="'+(H-5)+'" fill="var(--muted)" font-size="11">'+esc(c.unit)+'</text><g data-hover></g><rect data-brush y="'+T+'" height="'+h+'" fill="#2563eb22" hidden/><rect data-overlay x="'+L+'" y="'+T+'" width="'+w+'" height="'+h+'" fill="transparent" style="cursor:crosshair"/></svg>';
 el.querySelector('.plot').innerHTML=svg;el.querySelector('.legend').innerHTML=c.series.map(s=>'<button class="'+(c.hidden.has(s.name)?'off':'')+'" data-series="'+esc(s.name)+'"><i style="background:'+s.color+'"></i>'+esc(s.name)+'</button>').join('');
 el.querySelectorAll('[data-series]').forEach(b=>b.onclick=()=>{const n=b.dataset.series;c.hidden.has(n)?c.hidden.delete(n):c.hidden.add(n);draw(c)});
 el.querySelector('[data-reset]').onclick=()=>{c.range=[0,c.labels.length-1];draw(c)};
 el.querySelector('[data-svg]').onclick=()=>{let out=el.querySelector('svg').outerHTML;const css=getComputedStyle(document.documentElement);for(let key of ['surface','muted','line'])out=out.replaceAll('var(--'+key+')',css.getPropertyValue('--'+key).trim());download(c.unit.replace(/\W/g,'_')+'.svg',out,'image/svg+xml')};
 const ov=el.querySelector('[data-overlay]'),hov=el.querySelector('[data-hover]'),br=el.querySelector('[data-brush]'),tip=$('tooltip');let drag=null;
 const mx=e=>Math.max(L,Math.min(W-R,(e.clientX-el.querySelector('svg').getBoundingClientRect().left)*W/el.querySelector('svg').getBoundingClientRect().width));
 const index=e=>Math.max(a,Math.min(b,c.bars?Math.floor(a+(mx(e)-L)/w*(b-a+1)):Math.round(a+(mx(e)-L)/w*(b-a))));
 ov.onpointermove=e=>{if(drag!==null){br.removeAttribute('hidden');br.setAttribute('x',Math.min(drag,mx(e)));br.setAttribute('width',Math.abs(mx(e)-drag));return}let i=index(e);hov.innerHTML='<line x1="'+x(i)+'" x2="'+x(i)+'" y1="'+T+'" y2="'+(H-B)+'" stroke="var(--muted)" stroke-dasharray="3 3"/>';tip.innerHTML='<b>'+esc(c.labels[i])+'</b>'+series.map(s=>'<span><i style="background:'+s.color+'"></i>'+esc(s.name)+': '+fmt(s.y[i])+ ' '+esc(c.unit)+'</span>').join('');tip.style.display='block';tip.style.left=Math.min(e.clientX+15,innerWidth-tip.offsetWidth-12)+'px';tip.style.top=Math.max(8,Math.min(e.clientY+14,innerHeight-tip.offsetHeight-10))+'px'};
 ov.onpointerleave=()=>{hov.innerHTML='';tip.style.display='none';drag=null;br.setAttribute('hidden','')};
 if(!c.bars){ov.onpointerdown=e=>{drag=mx(e);ov.setPointerCapture(e.pointerId)};ov.onpointerup=e=>{if(drag===null)return;let end=mx(e);if(Math.abs(end-drag)>10){let lo=Math.round(a+(Math.min(drag,end)-L)/w*(b-a)),hi=Math.round(a+(Math.max(drag,end)-L)/w*(b-a));c.range=[lo,Math.max(lo+1,hi)];draw(c)}drag=null;br.setAttribute('hidden','')};ov.ondblclick=()=>{c.range=[0,c.labels.length-1];draw(c)}}
}
function overview(){
 const baseVal=D.metrics.find(m=>m.method==='persistence'&&m.split==='validation')||D.runs.find(r=>r.history.persistence)?.history.persistence;
 const baseTest=D.metrics.find(m=>m.method==='persistence'&&m.split==='test');
 const cohort=(r,split)=>r.cohorts[split]?.metrics||{};
 const gain=(m,b,k)=>valid(m[k])&&valid(b?.[k])?fmt(100*(1-m[k]/b[k]),2)+'%':'—';
 let rows=D.runs.map(r=>{const v=cohort(r,'validation'),t=cohort(r,'test');return row([esc(label(r)),String(r.config.num_features),r.legacy||previous?'Mức tải':'Delta',cell(v.mae),cell(v.rmse),cell(t.mae),cell(t.rmse),cell(t.peak_mae),gain(t,baseTest,'mae'),gain(t,baseTest,'rmse')],r.name===selected?'chosen':'')});
 rows.push(row(['Persistence','—','Giữ A(t)',cell(baseVal?.mae),cell(baseVal?.rmse),cell(baseTest?.mae),cell(baseTest?.rmse),cell(baseTest?.peak_mae),'0,00%','0,00%']));
 let html=card('So sánh chung · validation và test cạnh nhau',table(['Model','Feature','Target','Val MAE ↓','Val RMSE ↓','Test MAE ↓','Test RMSE ↓','Test Peak MAE ↓','Giảm MAE test','Giảm RMSE test'],rows)+'<p class="hint">Đơn vị Wh. — = chưa có kết quả. Cùng CSV/split và target timestamps; cấu hình cũ/mới khác feature và mục tiêu học. Đây là so sánh hệ thống, không quy chênh lệch riêng cho kiến trúc. Cũ không tham gia chọn best mới.</p><button id="downloadSummary">CSV tổng hợp</button>');
 html+='<div class="grid">'+['validation','test'].map(split=>{const base=split==='test'?baseTest:baseVal;return card(split+' · MAE và RMSE',plot([{name:'MAE',color:'#2563eb',y:[...D.runs.map(r=>cohort(r,split).mae),base?.mae]},{name:'RMSE',color:'#f97316',y:[...D.runs.map(r=>cohort(r,split).rmse),base?.rmse]}],[...D.runs.map(label),'Persistence'],'Wh',true))}).join('')+'</div>';
 html+=card('Theo dõi từng model',table(['Model','Trạng thái','Epoch đã chạy','Best epoch','S validation ↓','Train loss cuối','Val loss cuối'],D.runs.map(r=>{let h=r.history,e=h.epochs?.at(-1);return row([esc(label(r)),esc(names[h.status||'pending']),cell(h.epochs?.length||0,0),cell(h.best_epoch,0),cell(h.best_score,5),cell(e?.train_batch_loss,4),cell(e?.validation?.loss,4)])}))+'<p class="hint">Loss cũ và mới khác định nghĩa; dùng MAE/RMSE Wh để so chất lượng. Chọn model để xem checkpoint và lỗi hồi quy; kết quả classifier ở trang riêng.</p>');

 return html;
}
function learning(){
 const all=D.runs.filter(r=>r.history.epochs?.length),maxEpoch=Math.max(0,...all.map(r=>r.history.epochs.length));
 let compare='<div class="grid">'+['mae','rmse'].map(k=>card('So sánh validation '+k.toUpperCase()+' · mọi model',plot(all.map(r=>({name:label(r),color:color(r),y:r.history.epochs.map(e=>e.validation[k])})),Array.from({length:maxEpoch},(_,i)=>'Epoch '+(i+1)),'Wh'))).join('')+'</div>';

 const h=current().history,E=h.epochs||[];if(!E.length)return compare+card('Quá trình học · '+label(current()),empty('Model này chưa có epoch hoàn chỉnh'));const labels=E.map(e=>'Epoch '+e.epoch),line=(field,k,name,color)=>({name,color,y:E.map(e=>k?e[field]?.[k]:e[field])});
 let html=compare+'<div class="grid">'+['mae','rmse'].map(k=>card(k.toUpperCase()+' · cùng đơn vị Wh',plot([line('train_eval',k,'Train eval','#2563eb'),line('validation',k,'Validation','#f97316')],labels,'Wh',false,h.best_epoch-1))).join('')+'</div>';
 html+=card(previous||current().legacy?'MSE trên target chuẩn hóa':'MSE delta_z',plot([line('train_batch_loss',null,'Train batch','#94a3b8'),line('train_eval','loss','Train eval','#2563eb'),line('validation','loss','Validation','#f97316')],labels,'Loss',false,h.best_epoch-1));

 return html+card('Từng epoch · ★ best theo hồi quy',table(['Epoch','Train MAE','Val MSE (Wh²)','Train RMSE','Val RMSE (Wh)','Train MSE (z)','LR','S ↓','Giây'],E.map(e=>row([String(e.epoch)+(e.epoch===h.best_epoch?' ★':''),cell(e.train_eval.mae),cell(e.validation.mse_wh2??e.validation.rmse**2),cell(e.train_eval.rmse),cell(e.validation.rmse),cell(e.train_batch_loss,5),cell(e.lr,6),cell(e.score,5),cell(e.seconds,1)],e.epoch===h.best_epoch?'chosen':'')))+'<p class="hint">Train/validation metric ở chế độ eval. Đường batch loss có dropout; không so trực tiếp với sai số Wh.</p>')}
function predictions(){const usable=D.runs.filter(r=>r.predictions.length),ref=usable[0]?.predictions;if(!ref)return card('Dự báo',empty('Chưa có CSV dự đoán '+$('split').value));let rows=ref,a=0,b=ref.length;
 if(scope==='first')b=Math.min(432,b);if(scope==='rise'||scope==='fall'){let sign=scope==='rise'?1:-1,center=ref.reduce((j,p,i)=>p.delta*sign>ref[j].delta*sign?i:j,0);a=Math.max(0,center-18);b=Math.min(ref.length,center+19)}rows=ref.slice(a,b);
 let html=card('Thực tế và dự báo · '+$('split').value,'<div class="seg">'+[['first','Ba ngày đầu'],['full','Toàn tập'],['rise','Quanh bước tăng lớn nhất'],['fall','Quanh bước giảm lớn nhất']].map(([k,t])=>'<button data-scope="'+k+'" class="'+(scope===k?'active':'')+'">'+t+'</button>').join('')+'</div>'+plot([{name:'Thực tế',color:'#64748b',y:rows.map(p=>p.target)},{name:'Persistence',color:'#a3a3a3',y:rows.map(p=>p.persistence)},...usable.map(r=>({name:label(r),color:color(r),y:r.predictions.slice(a,b).map(p=>p.prediction)}))],rows.map(p=>p.timestamp.slice(5,16).replace('T',' ')),'Wh')+'<p class="hint">Hiển thị '+fmt(rows.length,0)+' / '+fmt(ref.length,0)+' target. Giữ nguyên mọi mốc, không làm mịn; kéo trên hình để xem chi tiết.</p>');
 html+=card('Độ thay đổi · thực tế và dự báo',plot([{name:'Δ thật',color:'#64748b',y:rows.map(p=>p.delta)},...usable.map(r=>({name:label(r),color:color(r),y:r.predictions.slice(a,b).map(p=>valid(p.delta_prediction)?p.delta_prediction:p.prediction-p.persistence)}))],rows.map(p=>p.timestamp.slice(5,16).replace('T',' ')),'Δ Wh'));
 return html;
}
const kinds={change:'Thay đổi tải',event_class:'Bốn mức biến động',load:'Mức tải',hour:'Giờ',weekday:'Thứ',temperature:'Nhiệt độ',examples:'Lỗi lớn'};
function diagnostics(){const r=current();if(!r.groups.length)return card('Phân tích lỗi',empty('Chưa có phân tích theo nhóm'));let available=Object.entries(kinds).filter(([k])=>k==='examples'||r.groups.some(g=>g.kind===k));if(!available.some(([k])=>k===kind))kind=available[0][0];let html='<div class="controls"><label>Nhóm <select id="kind">'+available.map(([k,t])=>'<option value="'+k+'"'+(kind===k?' selected':'')+'>'+t+'</option>').join('')+'</select></label><label>Metric <select id="groupMetric">'+['mae','rmse','bias','peak_mae'].map(k=>'<option'+(k===groupMetric?' selected':'')+'>'+k+'</option>').join('')+'</select></label></div>';
 if(kind==='examples')return html+card('Năm lỗi lớn nhất mỗi phương pháp',table(['Phương pháp','Target time','Thực tế','Dự báo','Δ thật','|Lỗi|'],r.examples.map(e=>row([e.method==='model'?esc(label(r)):'Persistence',esc(e.timestamp),cell(e.target),cell(e.method==='model'?e.prediction:e.persistence),cell(e.delta),cell(e.absolute_error)]))));
 const groups=r.groups.filter(g=>g.kind===kind&&g.method==='persistence'),peers=D.runs.filter(q=>q.groups.length&&(kind!=='temperature'||!!q.legacy===!!r.legacy));let series=[{name:'Persistence',color:'#94a3b8',y:groups.map(g=>g[groupMetric])},...peers.map(q=>({name:label(q),color:color(q),y:q.groups.filter(g=>g.kind===kind&&g.method==='model').map(g=>g[groupMetric])}))];
 html+=card(kinds[kind]+(kind==='temperature'?(previous?' · T_out(t)':' · T6(t)'):'')+' · '+groupMetric.toUpperCase(),plot(series,groups.map(g=>g.group),'Wh',true)+'<p class="hint">Nhiệt độ chỉ so model dùng cùng cảm biến (cũ: T_out; mới: T6). Nhóm có N=0 hiển thị —. Các nhóm thay đổi có thể chồng lấn; không cộng N giữa nhóm.</p>');
 let entries=groups.flatMap(b=>[row([esc(b.group),'Persistence',cell(b.n,0),...(kind==='temperature'?[cell(b.n_train,0)]:[]),cell(b.mae),cell(b.rmse),cell(b.bias),cell(b.peak_mae)]),...peers.map(q=>{let g=q.groups.find(g=>g.kind===kind&&g.method==='model'&&g.group===b.group);return g?row([esc(g.group),esc(label(q)),cell(g.n,0),...(kind==='temperature'?[cell(g.n_train,0)]:[]),cell(g.mae),cell(g.rmse),cell(g.bias),cell(g.peak_mae)],q.name===selected?'chosen':''):''})]);
 return html+card('Số liệu từng nhóm',table(['Nhóm','Phương pháp','N',...(kind==='temperature'?['N Train']:[]),'MAE Wh','RMSE Wh','Bias Wh','Peak MAE Wh'],entries))}
function attention(){if(current().config.model==='cnn_lstm')return card('CNN–LSTM','Mô hình này không sử dụng attention.');let items=D.attention.filter(p=>p.run===selected);return card('Đọc attention trên validation','<p class="sub">'+(current().config.model==='cnn_lstm'?'CNN–LSTM không sử dụng attention.':previous||current().legacy?'Transformer cũ: 12 token; lag = W − key index.':'CNN/pooling: 12 mốc → 6 token; tâm lag = W − (2j+0,5). Mỗi token chứa nhiều lag gốc.')+' Attention chưa phải mức quan trọng hay bằng chứng nhân quả.</p>')+(items.length?items.map(p=>card(p.title,'<img loading="lazy" alt="'+esc(p.title)+'" src="'+p.src+'">')).join(''):card('Attention',empty('Chưa có hình attention','Được tạo từ best checkpoint khi chạy bước đánh giá.')))}
function provenance(){const r=current(),h=r.history;let html='<div class="grid">'+card('Cấu hình',table(['Tham số','Giá trị'],Object.entries(r.config).map(([k,v])=>row([esc(k),esc(typeof v==='object'?JSON.stringify(v):v)]))))+card('Thực thi',table(['Thông tin','Giá trị'],[['Run',r.name],['Trạng thái',names[h.status||'pending']],['Epoch đã chạy',h.epochs?.length||0],['Best epoch',h.best_epoch],['Số tham số',h.n_params],['Thời gian giây',fmt(h.elapsed_seconds,1)],['Lý do dừng',h.stop_reason]].map(([k,v])=>row([esc(k),esc(v)]))))+'</div>';
 html+=card('Dữ liệu và checkpoint','<div class="hash">CSV SHA-256: '+esc(D.manifest.fingerprint.csv_sha256)+'<br>Split SHA-256: '+esc(D.manifest.fingerprint.split_sha256)+'<br>Best SHA-256: '+esc(h.checkpoint_sha256)+'</div><details><summary>Feature order, scaler và hash source</summary><pre>'+esc(JSON.stringify({features:h.feature_names,scaler:h.scaler,source_hashes:h.source_hashes,report_sources:D.sources},null,2))+'</pre></details>');
 return html+card('CSV nhúng · xem được offline','<div class="actions">'+Object.keys(r.csv).map(k=>'<button data-csv="'+esc(k)+'">'+esc(k)+'</button>').join('')+'</div><p class="hint">Số liệu gốc của run đang chọn; tải CSV không cần kết nối mạng.</p>')}
function render(){charts=[];$('tooltip').style.display='none';let split=$('split').value;D.runs.forEach(r=>{let c=r.cohorts[split]||{};r.predictions=c.predictions||[];r.groups=c.groups||[];r.examples=c.examples||[];r.images=c.images||{}});let r=current(),m=metric(r),base=persistence();
 $('status').textContent=names[r.history.status||'pending']+' · '+(r.history.epochs?.length||0)+' epoch · best '+(r.history.best_epoch||'—');
 $('run').innerHTML=D.runs.map(r=>'<option value="'+r.name+'"'+(r.name===selected?' selected':'')+'>'+esc(label(r))+'</option>').join('');
 $('kpis').innerHTML=[['MAE','mae','Wh'],['RMSE','rmse','Wh'],['R²','r2',''],['Peak MAE','peak_mae','Wh']].map(([title,key,unit])=>{let gain=base&&valid(m[key])&&valid(base[key])&&base[key]!==0&&key!=='r2'?100*(1-m[key]/base[key]):null;return '<div class="kpi"><div class="sub">'+title+' <span class="unit">'+unit+'</span></div><strong>'+fmt(m[key])+'</strong>'+(gain!==null?'<div class="gain '+(gain<0?'negative':'')+'">'+(gain>=0?'↓ ':'↑ ')+fmt(Math.abs(gain),2)+'% lỗi so Persistence</div>':'<div class="sub">'+(valid(m[key])?split:'Chưa có kết quả')+'</div>')+'</div>'}).join('');
 $('view').innerHTML=({overview,learning,predictions,diagnostics,attention,provenance}[tab])();
 document.querySelectorAll('[data-tab]').forEach(b=>{b.classList.toggle('active',b.dataset.tab===tab);b.setAttribute('aria-selected',String(b.dataset.tab===tab))});
 document.querySelectorAll('[data-scope]').forEach(b=>b.onclick=()=>{scope=b.dataset.scope;render()});
 document.querySelectorAll('[data-csv]').forEach(b=>b.onclick=()=>download(r.name+'_'+b.dataset.csv,r.csv[b.dataset.csv]));
 if($('kind'))$('kind').onchange=e=>{kind=e.target.value;render()};if($('groupMetric'))$('groupMetric').onchange=e=>{groupMetric=e.target.value;render()};
 if($('downloadSummary'))$('downloadSummary').onclick=()=>download('summary.csv',D.summary_csv);
 $('split').disabled=['learning','attention'].includes(tab);
 charts.forEach(draw);
}
$('run').onchange=e=>{selected=e.target.value;render()};$('split').onchange=()=>render();
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;if(['learning','attention'].includes(tab))$('split').value='validation';render()});
$('theme').onclick=()=>{document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark';charts.forEach(draw)};
$('eyebrow').textContent=previous?'Kết quả đã lưu':'Thực nghiệm hiện tại';$('title').textContent=previous?'Transformer · Lịch sử 2 giờ':'CNN-Transformer và baseline';
$('description').textContent=previous?'28 feature · hồi quy Appliances · validation và test của cùng best checkpoint':'Cùng lịch sử 2 giờ · Cũ: 28 feature, hồi quy mức tải · CNN-Transformer: 10 feature, delta regression';
$('otherPage').hidden=!previous;$('otherPage').textContent=previous?'Xem bảng so sánh chung →':'';$('otherPage').href=previous?'report_all_models.html':'previous_results.html';
$('reportState').textContent=previous?'Đã có train + test':D.runs.every(r=>r.cohorts.test)?'Đã có train + test':D.runs.some(r=>r.history.epochs?.length)?'Đang cập nhật':'Chưa chạy';
$('stamp').textContent='HTML offline · '+D.generated;render();
</script></body></html>'''

if __name__ == "__main__":
    arguments = [arg for arg in sys.argv[1:] if arg != "--previous"]
    folder = Path(arguments[0]) if arguments else Path(__file__).resolve().parent / "reports"
    print(build_previous_report(folder, rebuild=True) if "--previous" in sys.argv else build_report(folder))

