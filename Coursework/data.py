"""Top-10 RF features and signed next-step delta; Train-only scalers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from metrics import sha256

WINDOW = 12
TASK = "appliances_cnn_transformer_top10_tasks"
TARGET_SCHEMA = dict(kind="signed_delta", horizon=1, window=12)
CLASS_SCHEMA = dict(kind="absolute_delta_class",horizon=1,window=12,thresholds=[50,200],classes=["Nhẹ","Vừa","Mạnh"])
WARMUP = 144
FIRST_TARGET = WARMUP + WINDOW


def build_features(frame):
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame.date.isna().any() or not frame.date.diff().dropna().eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("Timestamps must be unique, increasing and spaced by 10 minutes")
    columns = ["Appliances","lights"] + [c for i in range(1,10) for c in (f"T{i}",f"RH_{i}")] + ["Press_mm_hg","Windspeed","Tdewpoint"]
    values = frame[columns].astype(np.float64).copy()
    h = frame.date.dt.hour+frame.date.dt.minute/60
    values["hour_sin"], values["hour_cos"] = np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)
    values["T_inside_minus_T6"] = frame[[f"T{i}" for i in (1,2,3,4,5,7,8,9)]].mean(axis=1)-frame.T6
    weekday = frame.date.dt.dayofweek
    for name, mask in [("monday",weekday==0),("saturday",weekday==5),("other_days",~weekday.isin([0,5]))]:
        for component in ("sin","cos"):
            values[f"{name}_hour_{component}"] = mask*values[f"hour_{component}"]
    if values.shape[1]!=32 or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Require 32 finite features")
    frame["hour"],frame["weekday"] = frame.date.dt.hour,weekday
    return frame, values



def candidate_features(frame):
    _, values = build_features(frame)
    values['Appliances_lag144'] = frame.Appliances.shift(144)
    values['Appliances_direction_2h'] = np.sign(frame.Appliances.diff(12))
    values['Appliances_volatility_2h'] = frame.Appliances.rolling(13,min_periods=13).std(ddof=0)
    indoor=(1,2,3,4,5,7,8,9)
    values['T_inside_mean'] = frame[[f'T{i}' for i in indoor]].mean(axis=1)
    values['RH_inside_mean'] = frame[[f'RH_{i}' for i in indoor]].mean(axis=1)
    return values



def class_labels(delta):
    d=np.abs(np.asarray(delta,dtype=np.float64))
    if not np.isfinite(d).all():raise ValueError("Nonfinite delta")
    return np.where(d<50,0,np.where(d<200,1,2)).astype(np.int64)


def transform_features(frame, feature_names, scaler):
    frame,_=build_features(frame)
    values=candidate_features(frame)[feature_names].to_numpy()
    mean,std=np.asarray(scaler['mean']),np.asarray(scaler['std'])
    if len(feature_names) not in (10,35) or mean.shape!=(len(feature_names),) or std.shape!=(len(feature_names),) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError("Invalid feature order/scaler")
    return frame,((values-mean)/std).astype(np.float32)


def load_data(folder, include_test=False, num_features=10):
    folder=Path(folder);csv=folder/'energydata_complete.csv';split_path=folder/'splits.json'
    split=json.loads(split_path.read_text(encoding='utf-8'))
    ranking_path=folder.parent/'reports/eda_rf_feature_importance.json'
    ranking=json.loads(ranking_path.read_text(encoding='utf-8'))
    fingerprint=dict(csv_sha256=sha256(csv),split_sha256=sha256(split_path),rf_sha256=sha256(ranking_path))
    if fingerprint['csv_sha256']!=split['csv_sha256'] or any(ranking[k]!=fingerprint[k] for k in ('csv_sha256','split_sha256')):
        raise ValueError("CSV/split/RF ranking fingerprint mismatch")
    features=[r['feature'] for r in sorted(ranking['ranking'],key=lambda r:r['rank'])[:10]]
    if len(features)!=10 or len(set(features))!=10:raise ValueError("Require ten unique RF features")
    train_end=split['splits']['train']['end_row_exclusive'];val_end=split['splits']['val']['end_row_exclusive']
    end=split['splits']['test']['end_row_exclusive'] if include_test else val_end
    frame,_=build_features(pd.read_csv(csv,nrows=end,parse_dates=['date']))
    candidates=candidate_features(frame)
    if num_features==35:
        features=[c for c in candidates if c not in ('T_inside_mean','RH_inside_mean')]
    elif num_features!=10:raise ValueError('Require 10 or 35 input features')
    if len(features)!=num_features:raise ValueError('Input feature count mismatch')
    raw=candidates[features].to_numpy()
    if len(frame)!=end or not np.isfinite(raw[WARMUP:]).all():raise ValueError("Missing/invalid features after warmup")
    mean,std=raw[WARMUP:train_end].mean(0),raw[WARMUP:train_end].std(0,ddof=0)
    if (std<=0).any():raise ValueError("Constant Train feature")
    delta=np.r_[0.,np.diff(frame.Appliances.to_numpy(dtype=np.float64))]
    delta_mean=float(delta[FIRST_TARGET:train_end].mean());delta_std=float(delta[FIRST_TARGET:train_end].std(ddof=0))
    if delta_std<=0:raise ValueError("Constant Train delta")
    labels=class_labels(delta);counts=np.bincount(labels[FIRST_TARGET:train_end],minlength=3)
    if (counts==0).any():raise ValueError("Train requires three classes")
    frequency=counts/counts.sum();weights=1/np.sqrt(frequency);weights/=frequency@weights
    return dict(labels=labels,class_counts=counts.tolist(),class_weights=weights.tolist(),frame=frame,x=((raw-mean)/std).astype(np.float32),y=((delta-delta_mean)/delta_std).astype(np.float32),delta=delta,
        features=features,scaler=dict(mean=mean.tolist(),std=std.tolist(),delta_mean=delta_mean,delta_std=delta_std),fingerprint=fingerprint,
        train_end=train_end,val_end=val_end)


def make_loaders(data, window=12, batch_size=64, eval_batch_size=256, seed=42, pin_memory=False, task="regression"):
    if window!=WINDOW:raise ValueError("Require W12")
    rows=np.arange(FIRST_TARGET,data['val_end']);indices=rows[:,None]-np.arange(window,0,-1)
    tensors=(torch.from_numpy(data['x'][indices].copy()),torch.from_numpy(data['y'][rows,None].copy()),torch.from_numpy(data['frame'].Appliances.to_numpy(dtype=np.float64)[rows-1].copy()),torch.from_numpy(data['frame'].Appliances.to_numpy(dtype=np.float64)[rows].copy()))
    if task=='classification':tensors=(tensors[0],torch.from_numpy(data['labels'][rows].copy()))
    cut=data['train_end']-FIRST_TARGET
    train=TensorDataset(*(v[:cut] for v in tensors));val=TensorDataset(*(v[cut:] for v in tensors))
    generator=torch.Generator().manual_seed(seed);options=dict(num_workers=0,pin_memory=pin_memory,drop_last=False)
    return (DataLoader(train,batch_size=batch_size,shuffle=True,generator=generator,**options),
            DataLoader(train,batch_size=eval_batch_size,**options),DataLoader(val,batch_size=eval_batch_size,**options),generator)



def prediction_frame(data, prediction, start=None, end=None):
    start=data['train_end'] if start is None else start;end=data['val_end'] if end is None else end
    f=data['frame'];delta=np.asarray(prediction['delta'],dtype=np.float64)
    if delta.shape!=(end-start,) or not np.isfinite(delta).all():raise ValueError("Invalid delta predictions")
    target=f.Appliances.to_numpy()[start:end];anchor=f.Appliances.to_numpy()[start-1:end-1]
    return pd.DataFrame(dict(row=np.arange(start,end),timestamp=f.date.iloc[start:end].to_numpy(),target=target,
        prediction=anchor+delta,persistence=anchor,delta=target-anchor,delta_prediction=delta,
        hour=f.hour.iloc[start:end].to_numpy(),weekday=f.weekday.iloc[start:end].to_numpy(),t6=f.T6.iloc[start-1:end-1].to_numpy()))


def classification_frame(data,probability,start=None,end=None):
    start=data['train_end'] if start is None else start;end=data['val_end'] if end is None else end
    p=np.asarray(probability);f=data['frame']
    if p.shape!=(end-start,3):raise ValueError("Class probability shape mismatch")
    result=pd.DataFrame(dict(row=np.arange(start,end),timestamp=f.date.iloc[start:end].to_numpy(),class_target=data['labels'][start:end],class_prediction=p.argmax(1)))
    for i in range(3):result[f'p{i}']=p[:,i]
    return result
