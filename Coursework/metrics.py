"""Metric Wh, phân tích nhóm validation và ghi artifact dùng chung."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def timestamp():
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def measure(y, prediction):
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != prediction.shape or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Nhãn/dự đoán cần cùng shape và hữu hạn")
    n = len(y)
    if not n:
        return dict(n=0, mae=None, rmse=None, r2=None, bias=None, peak_mae=None, peak_n=0)
    error = prediction - y
    sst = np.square(y - y.mean()).sum()
    peak = y >= 196
    return dict(n=n, mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                r2=float(1 - np.square(error).sum() / sst) if n > 1 and sst > 0 else None,
                bias=float(error.mean()), peak_mae=float(np.abs(error[peak]).mean()) if peak.any() else None,
                peak_n=int(peak.sum()))


def selection_score(metric, persistence):
    return max(metric["mae"] / persistence["mae"], metric["rmse"] / persistence["rmse"])


def group_metrics(frame, train_temperature):
    y, delta, temp = frame.target.to_numpy(), frame.delta.to_numpy(), frame.t6.to_numpy()
    groups = [("load", label, mask, None) for label, mask in [
        ("Thấp: ≤100 Wh", y <= 100), ("Vừa: 100–196 Wh", (y > 100) & (y < 196)), ("Cao: ≥196 Wh", y >= 196)]]
    groups += [("change", label, mask, None) for label, mask in [
        ("Không đổi", delta == 0), ("Có thay đổi", delta != 0),
        ("Tăng ≥200 Wh", delta >= 200), ("Giảm ≤−200 Wh", delta <= -200)]]
    magnitude = np.abs(delta)
    groups += [("event_class", label, mask, None) for label, mask in [
        ("0: Đổi nhẹ", magnitude<50),
        ("1: Đổi trung bình", (magnitude>=50)&(magnitude<200)), ("2: Đổi mạnh", magnitude>=200)]]
    groups += [("hour", f"{h:02d}h", frame.hour.to_numpy() == h, None) for h in range(24)]
    weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"]
    groups += [("weekday", label, frame.weekday.to_numpy() == h, None) for h, label in enumerate(weekdays)]
    thresholds = np.quantile(train_temperature, [0, .25, .5, .75, 1])
    boundaries = np.r_[-np.inf, thresholds, np.inf]
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        # Max train thuộc nhóm [Q3,max]; ngoài miền bắt đầu tại >max.
        mask = ((temp >= lo) & (temp < hi)) if i < 4 else (
            (temp >= lo) & (temp <= hi) if i == 4 else temp > lo)
        train_mask = ((train_temperature >= lo) & (train_temperature < hi)) if i < 4 else (
            (train_temperature >= lo) & (train_temperature <= hi) if i == 4 else train_temperature > lo)
        label = (f"< {hi:.2f}°C" if i == 0 else f"> {lo:.2f}°C" if i == 5
                 else f"[{lo:.2f}, {hi:.2f}{']' if i == 4 else ')'}°C")
        groups.append(("temperature", label, mask, int(train_mask.sum())))
    rows = []
    for kind, label, mask, n_train in groups:
        for method, column in [("model", "prediction"), ("persistence", "persistence")]:
            metric = measure(y[mask], frame[column].to_numpy()[mask])
            rows.append(dict(kind=kind, group=label, method=method, n_train=n_train,
                             peak_fraction=float((y[mask] >= 196).mean()) if mask.any() else None, **metric))
    return pd.DataFrame(rows)


def largest_errors(frame):
    rows = []
    for method, column in [("model", "prediction"), ("persistence", "persistence")]:
        selected = frame.assign(absolute_error=np.abs(frame[column] - frame.target))
        selected = selected.sort_values(["absolute_error", "row"], ascending=[False, True]).head(5)
        rows.append(selected.assign(method=method))
    return pd.concat(rows, ignore_index=True)




def classification_metrics(target,probability):
    from sklearn.metrics import classification_report,confusion_matrix
    y=np.asarray(target);p=np.asarray(probability)
    if p.shape!=(len(y),3) or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):raise ValueError("Invalid class probabilities")
    pred=p.argmax(1);r=classification_report(y,pred,labels=[0,1,2],output_dict=True,zero_division=0)
    return dict(accuracy=float((y==pred).mean()),precision=r['macro avg']['precision'],recall=r['macro avg']['recall'],f1=r['macro avg']['f1-score'],cm=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),per_class=[dict(label=i,**r[str(i)]) for i in range(3)])


def task_of(config):
    return config.get('task','regression' if config['loss']=='mse' else 'classification')


def compatible_config(old,new):
    def normalize(c):
        c=dict(c);c.pop('task',None)
        if c['loss']!='focal':c.pop('gamma',None)
        return c
    return normalize(old)==normalize(new)


