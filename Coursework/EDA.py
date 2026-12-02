"""Train-only feature and lead/lag EDA; no training changes."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
INDOOR = (1,2,3,4,5,7,8,9)


def forest_candidates(frame):
    """37 causal EDA features including indoor means; warm-up remains NaN."""
    from data import candidate_features
    return candidate_features(frame)



def forest_eda(frame, fingerprint):
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestRegressor
    values = forest_candidates(frame)
    window, warmup = 12, 144
    rows = np.arange(warmup+window, len(frame))
    history = rows[:,None]-np.arange(window,0,-1)[None,:]
    x = values.to_numpy(dtype=np.float32)[history]
    y = frame.Appliances.diff().to_numpy()[rows]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite RF inputs after warm-up')
    params = dict(n_estimators=200,max_depth=14,min_samples_leaf=5,
                  max_features='sqrt',bootstrap=True,random_state=42,n_jobs=2)
    model = RandomForestRegressor(**params)
    print(f'RF: Train only; {len(rows)} windows × {window} × {values.shape[1]} features',flush=True)
    model.fit(x.reshape(len(rows),-1),y)
    importance = model.feature_importances_.reshape(window,len(values.columns))
    score = importance.sum(axis=0)
    if not np.isclose(score.sum(),1):
        raise ValueError('Importance scores do not sum to one')
    ranking = pd.DataFrame(dict(feature=values.columns,score=score))
    ranking = ranking.sort_values(['score','feature'],ascending=[False,True]).reset_index(drop=True)
    ranking.insert(0,'rank',np.arange(1,len(ranking)+1))
    output,assets = ROOT/'reports',ROOT/'docs/assets'
    output.mkdir(exist_ok=True);assets.mkdir(exist_ok=True)
    ranking.to_csv(output/'eda_rf_feature_importance.csv',index=False)
    pd.DataFrame(importance,index=np.arange(window,0,-1),columns=values.columns).rename_axis('lag').to_csv(output/'eda_rf_lag_importance.csv')
    metadata = dict(fingerprint,split='train',target='Appliances_r - Appliances_r-1 (Wh)',
        input='rows [r-12,r); flatten lag-major, then sum MDI over 12 lags per feature',
        score=f'normalized mean decrease in impurity (squared error); {len(values.columns)} feature scores sum to 1',
        features=list(values.columns),feature_count=len(values.columns),window=window,warmup_rows=warmup,
        first_target_row=int(rows[0]),last_target_row=int(rows[-1]),samples=len(rows),
        first_target_time=str(frame.date.iloc[rows[0]]),last_target_time=str(frame.date.iloc[rows[-1]]),
        sklearn_version=sklearn_version,
        definitions=dict(Appliances_lag144='A(t-144)',Appliances_direction_2h='sign(A(t)-A(t-12))',
                         Appliances_volatility_2h='std(A(t-12),...,A(t)); 13 observed points including both endpoints; ddof=0',
                         T_inside_mean='mean(T1,T2,T3,T4,T5,T7,T8,T9)',
                         RH_inside_mean='mean(RH_1,RH_2,RH_3,RH_4,RH_5,RH_7,RH_8,RH_9)'),parameters=params,
        ranking=ranking.to_dict(orient='records'),top20_score_sum=float(ranking.score.head(20).sum()))
    (output/'eda_rf_feature_importance.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    shown=ranking.head(20).iloc[::-1]
    fig,ax=plt.subplots(figsize=(11,7.5),constrained_layout=True)
    bars=ax.barh(shown.feature,shown.score,color=['#ea580c' if f.startswith('Appliances_') else '#2563eb' for f in shown.feature])
    ax.bar_label(bars,labels=[f'{s:.4f}' for s in shown.score],padding=4,fontsize=9)
    ax.set(xlabel='RF impurity importance · tổng trên 12 lag',title=f'Top 20 / {len(values.columns)} feature · dự báo delta 10 phút tới · Train only',xlim=(0,shown.score.max()*1.2))
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    fig.savefig(assets/'eda_rf_top20.png',dpi=170);plt.close(fig)
    print(ranking.head(20).to_string(index=False),flush=True)


def engineered_features(frame):
    values = frame.drop(columns=['date','T_out','RH_out','rv1','rv2','Visibility']).copy()
    h = frame.date.dt.hour + frame.date.dt.minute/60
    values['hour_sin'], values['hour_cos'] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    values['T_inside_mean'] = frame[[f'T{i}' for i in INDOOR]].mean(axis=1)
    values['RH_inside_mean'] = frame[[f'RH_{i}' for i in INDOOR]].mean(axis=1)
    values['T_inside_minus_T6'] = values.T_inside_mean-frame.T6
    day = frame.date.dt.dayofweek
    for group, mask in [('monday',day==0),('saturday',day==5),('other_days',~day.isin([0,5]))]:
        for component in ('sin','cos'):
            values[f'{group}_hour_{component}'] = mask*values[f'hour_{component}']
    if values.shape[1]!=34 or not np.isfinite(values.to_numpy()).all():
        raise ValueError('Expected 34 finite features')
    return values


def change_eda(frame, fingerprint):
    delta = frame.Appliances.diff().dropna()
    absolute = delta.abs()
    bins = [('0',absolute.eq(0)),('0 < abs(delta) < 50',absolute.gt(0)&absolute.lt(50)),
            ('50 <= abs(delta) < 100',absolute.ge(50)&absolute.lt(100)),
            ('100 <= abs(delta) < 200',absolute.ge(100)&absolute.lt(200)),('abs(delta) >= 200',absolute.ge(200))]
    rows = [dict(band=name,decrease=int((mask&delta.lt(0)).sum()),unchanged=int((mask&delta.eq(0)).sum()),
                 increase=int((mask&delta.gt(0)).sum()),count=int(mask.sum()),percent=float(mask.mean()*100))
            for name,mask in bins]
    def distribution(values):
        return dict(min=float(values.min()),q1=float(values.quantile(.25)),median=float(values.median()),
                    q3=float(values.quantile(.75)),max=float(values.max()),mean=float(values.mean()))
    large = absolute.ge(200)
    result = dict(fingerprint,split='train',rows=len(frame),transitions=len(delta),
        definition='delta_t = Appliances_t - Appliances_t-1; Wh per 10-minute transition; Train only',
        first_target_time=str(frame.date.iloc[1]),last_target_time=str(frame.date.iloc[-1]),bands=rows,
        signed=distribution(delta),absolute=distribution(absolute),
        large_change_absolute_error_share=float(absolute[large].sum()/absolute.sum()),
        large_change_squared_error_share=float(delta[large].pow(2).sum()/delta.pow(2).sum()))
    output = ROOT/'reports'; output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'eda_train_changes.csv',index=False)
    (output/'eda_train_changes.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    fig, axes = plt.subplots(1,2,figsize=(13,4.7),constrained_layout=True)
    for ax, values, title in zip(axes,(delta,absolute),('Bước thay đổi có dấu ΔA','Độ lớn thay đổi d = abs(ΔA)')):
        edges = np.arange(np.floor(values.min()/10)*10-5,np.ceil(values.max()/10)*10+15,10)
        counts, _, _ = ax.hist(values,bins=edges,color='#3b82f6',edgecolor='white',linewidth=.35)
        if int(counts.sum())!=len(delta):
            raise ValueError('Histogram omitted training transitions')
        ax.set_yscale('log')
        ax.set(title=title,xlabel='Wh giữa hai mốc cách nhau 10 phút',ylabel='Số bước chuyển (thang log)',ylim=(.8,10000))
        ax.axvline(200,color='#dc2626',linestyle='--',linewidth=1.3,label='Ngưỡng 200 Wh')
        ax.axvspan(200,edges[-1],color='#dc2626',alpha=.08)
        if ax is axes[0]:
            ax.axvline(-200,color='#dc2626',linestyle='--',linewidth=1.3)
            ax.axvspan(edges[0],-200,color='#dc2626',alpha=.08)
        q = values.quantile([.25,.5,.75]).to_numpy()
        ax.text(.02,.96,f'Q1 / Trung vị / Q3: {q[0]:g} / {q[1]:g} / {q[2]:g} Wh',transform=ax.transAxes,
                va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        ax.legend(loc='upper right');ax.grid(axis='y',alpha=.18)
    fig.suptitle(f'Phân phối {len(delta):,} bước chuyển trên Train · bin 10 Wh')
    assets = ROOT/'docs/assets'; assets.mkdir(exist_ok=True)
    fig.savefig(assets/'eda_train_changes_distribution.png',dpi=180)
    plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def feature_eda(frame, fingerprint):
    values = engineered_features(frame)
    rows = []
    for name in values:
        current, future = paired(values[name],frame.Appliances), paired(values[name],frame.Appliances.shift(-1))
        change = paired(values[name],frame.Appliances.diff().shift(-1))
        q = values[name].quantile([.25,.5,.75]).to_numpy()
        rows.append(dict(feature=name,q1=q[0],median=q[1],q3=q[2],n=current['n'],
            pearson_now=current['pearson'],spearman_now=current['spearman'],n_next=future['n'],
            pearson_next=future['pearson'],spearman_next=future['spearman'],
            pearson_next_change=change['pearson'],spearman_next_change=change['spearman']))
    correlations = pd.DataFrame(rows).set_index('feature')
    pearson, spearman = values.corr(), values.corr(method='spearman')
    standardized = (values-values.mean())/values.std(ddof=0)
    removed_pairs = {f'{a}__{b}':paired(frame[a],frame[b]) for a,b in [('T6','T_out'),('RH_6','RH_out')]}
    output, assets = ROOT/'reports', ROOT/'docs/assets'
    output.mkdir(exist_ok=True); assets.mkdir(exist_ok=True)
    correlations.to_csv(output/'eda_engineered_features.csv')
    pearson.to_csv(output/'eda_engineered_pearson.csv')
    spearman.to_csv(output/'eda_engineered_spearman.csv')
    metadata = dict(fingerprint,split='train',rows=len(frame),feature_count=len(values.columns),
        start=str(frame.date.iloc[0]),end=str(frame.date.iloc[-1]),features=list(values.columns),
        removed=['T_out','RH_out','rv1','rv2','Visibility','hour','weekday'],indoor_positions=list(INDOOR),
        formulas=dict(hour='h = hour + minute/60; sin/cos(2*pi*h/24)',
                      T_inside_mean='mean(T1,T2,T3,T4,T5,T7,T8,T9)',
                      RH_inside_mean='mean(RH_1,RH_2,RH_3,RH_4,RH_5,RH_7,RH_8,RH_9)',
                      T_inside_minus_T6='T_inside_mean - T6',
                      day_interactions='is_group * hour_sin/cos; Monday, Saturday, other five days'),
        day_groups=dict(monday=[0],saturday=[5],other_days=[1,2,3,4,6]),
        day_counts=dict(monday=int(frame.date.dt.dayofweek.eq(0).sum()),saturday=int(frame.date.dt.dayofweek.eq(5).sum()),
                        other_days=int((~frame.date.dt.dayofweek.isin([0,5])).sum())),
        standardized_rank=int(np.linalg.matrix_rank(standardized.to_numpy())),removed_pairs=removed_pairs,
        correlations=rows)
    (output/'eda_engineered_features.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    names = correlations.drop(index='Appliances').spearman_now.abs().sort_values().index
    fig, ax = plt.subplots(figsize=(9,10),constrained_layout=True)
    y = np.arange(len(names))
    ax.barh(y-.18,correlations.loc[names,'pearson_now'],height=.36,label='Pearson')
    ax.barh(y+.18,correlations.loc[names,'spearman_now'],height=.36,label='Spearman')
    ax.set(yticks=y,yticklabels=names,xlabel='Tương quan với Appliances cùng mốc (Train)',title='Bộ feature mới: từng biến và mục tiêu')
    ax.axvline(0,color='gray',linewidth=.6); ax.legend(); ax.grid(axis='x',alpha=.2)
    fig.savefig(assets/'eda_engineered_target.png',dpi=160); plt.close(fig)
    for method, matrix in [('Pearson',pearson),('Spearman',spearman)]:
        fig, ax = plt.subplots(figsize=(18,16),constrained_layout=True)
        image = ax.imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm')
        ax.set(xticks=range(len(values.columns)),yticks=range(len(values.columns)),title=f'{method} giữa 34 feature — Train')
        ax.set_xticklabels(values.columns,rotation=90,fontsize=8)
        ax.set_yticklabels(values.columns,fontsize=8)
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                value = matrix.iloc[i,j]
                ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=5.5,color='white' if abs(value)>.65 else 'black')
        fig.colorbar(image,ax=ax,shrink=.75)
        filename = 'eda_engineered_heatmap.png' if method=='Pearson' else 'eda_engineered_spearman_heatmap.png'
        fig.savefig(assets/filename,dpi=180); plt.close(fig)
    print(correlations.to_string())
    print(json.dumps({k:metadata[k] for k in ('feature_count','standardized_rank','day_counts','removed_pairs')},indent=2))


def paired(x, y):
    data = pd.DataFrame({'x': x, 'y': y}).dropna()
    return dict(n=len(data), pearson=float(data.x.corr(data.y)),
                spearman=float(data.x.corr(data.y, method='spearman')))


def analyze(frame):
    a, lights, temperature = frame.Appliances, frame.lights, frame.T2
    dl, da, dt = lights.diff(), a.diff(), temperature.diff()
    correlations = {name: paired(x,y) for name,x,y in [
        ('lights_t__Appliances_t', lights, a),
        ('lights_t__Appliances_t+1', lights, a.shift(-1)),
        ('delta_lights_t__delta_Appliances_t+1', dl, da.shift(-1)),
        ('delta_T2_t__delta_Appliances_t+1', dt, da.shift(-1)),
        ('lights_t__delta_Appliances_t+1', lights, da.shift(-1))]}
    lags = []
    for k in range(-24,25):
        raw, change = paired(lights,a.shift(-k)), paired(dl,da.shift(-k))
        values = pd.DataFrame({'dl':dl,'da_future':da.shift(-k)}).dropna()
        row = dict(k=k,minutes=10*k,n_level=raw['n'],n_delta=change['n'],
                   level_pearson=raw['pearson'],level_spearman=raw['spearman'],
                   delta_pearson=change['pearson'],delta_spearman=change['spearman'])
        for name, mask in [('lights_up',values.dl>0), ('lights_not_up',values.dl<=0)]:
            group = values[mask]
            row.update({name+'_n':len(group),name+'_events':int(group.da_future.ge(200).sum()),
                        name+'_probability':float(group.da_future.ge(200).mean())})
        lags.append(row)
    next_step = next(row for row in lags if row['k']==1)
    events = next_step['lights_up_events']+next_step['lights_not_up_events']
    event_summary = dict(n=next_step['n_delta'],events=events,baseline_probability=events/next_step['n_delta'],
        risk_ratio=next_step['lights_up_probability']/next_step['lights_not_up_probability'],
        difference_percentage_points=100*(next_step['lights_up_probability']-next_step['lights_not_up_probability']),
        fraction_events_with_preceding_lights_increase=next_step['lights_up_events']/events)
    return correlations, lags, event_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--engineered',action='store_true',help='EDA the approved 34-feature set only')
    mode.add_argument('--changes',action='store_true',help='Train Appliances step-change distribution only')
    mode.add_argument('--forest',action='store_true',help='RF importance: 32 inputs + 3 temporal features + 2 indoor means, Train only')
    args = parser.parse_args()
    path, split_path = ROOT/'data/energydata_complete.csv', ROOT/'data/splits.json'
    split = json.loads(split_path.read_text(encoding='utf-8'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != split['csv_sha256']:
        raise ValueError('CSV fingerprint differs from the approved split')
    end = split['splits']['train']['end_row_exclusive']
    frame = pd.read_csv(path,nrows=end,parse_dates=['date'])
    if len(frame)!=end or not frame.date.diff().dropna().eq(pd.Timedelta(minutes=10)).all():
        raise ValueError('Missing training rows or irregular 10-minute timestamps')
    if not np.isfinite(frame[['Appliances','lights','T2']].to_numpy()).all():
        raise ValueError('Nonfinite inputs')
    if args.forest:
        forest_eda(frame,dict(csv_sha256=digest,split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest()))
        return
    if args.changes:
        change_eda(frame,dict(csv_sha256=digest,split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest()))
        return
    if args.engineered:
        feature_eda(frame,dict(csv_sha256=digest,split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest()))
        return
    correlations, lags, events = analyze(frame)
    output = ROOT/'reports'
    output.mkdir(exist_ok=True)
    metadata = dict(csv_sha256=digest,split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
        split='train',rows=len(frame),start=str(frame.date.iloc[0]),end=str(frame.date.iloc[-1]),
        convention='Corr(L_t,A_t+k); k>0: Lights leads Appliances; each k=10 minutes',
        delta='delta_X_t=X_t-X_t-1; next target delta_A_t+1=A_t+1-A_t',
        event='delta_A_t+k >= 200 Wh; positive increase, not absolute change or peak level',
        alignment='Cut Train before diff/shift; drop only unavailable pairs; no split crossing',
        correlations=correlations,next_step_events=events,lead_lag=lags)
    (output/'eda_lead_lag.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(lags).to_csv(output/'eda_lead_lag.csv',index=False)
    values = pd.DataFrame(lags)
    fig, axes = plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for ax, prefix, title in zip(axes[:2],('level','delta'),('Giá trị gốc: Corr(L_t, A_t+k)','Biến động: Corr(ΔL_t, ΔA_t+k)')):
        for method in ('pearson','spearman'):
            ax.plot(values.k,values[prefix+'_'+method],label=method.title())
        ax.axvline(0,color='gray',linestyle='--',linewidth=1)
        ax.axhline(0,color='gray',linewidth=.5)
        ax.set(title=title,xlabel='k (10 phút); k > 0: Lights đi trước',ylabel='Tương quan',xticks=[-24,-12,-6,0,6,12,24])
        ax.grid(alpha=.2); ax.legend()
    near = values[values.k.between(-6,6)]
    axes[2].plot(near.k,near.lights_up_probability,marker='o',label='ΔLights_t > 0')
    axes[2].plot(near.k,near.lights_not_up_probability,marker='o',label='ΔLights_t ≤ 0')
    axes[2].axvline(0,color='gray',linestyle='--',linewidth=1)
    axes[2].set(title='P(ΔAppliances_t+k ≥ 200 Wh)',xlabel='k (10 phút); dự báo dùng k > 0',ylabel='Xác suất quan sát',xticks=range(-6,7,2))
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set_ylim(bottom=0)
    axes[2].grid(alpha=.2); axes[2].legend()
    assets = ROOT/'docs/assets'
    assets.mkdir(exist_ok=True)
    fig.savefig(assets/'eda_lead_lag.png',dpi=180)
    plt.close(fig)
    print(json.dumps(dict(correlations=correlations,events=events),ensure_ascii=False,indent=2))
    print(f'Artifacts: {output/"eda_lead_lag.json"}, {output/"eda_lead_lag.csv"}, {assets/"eda_lead_lag.png"}')


if __name__=='__main__':
    main()
