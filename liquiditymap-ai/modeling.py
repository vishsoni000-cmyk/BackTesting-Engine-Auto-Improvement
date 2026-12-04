"""Chronological training, disjoint calibration and held-out model comparisons."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss,roc_auc_score
from features import DATA,P
from labels import outcome
from ingest.collector import load_bars
from ingest.inspect_data import timeframes

OUT=Path("results")
BASE=["dist","minutes"]
LAYERS={
    "liquidation":["liq_above","liq_below","liq_mass_above","liq_mass_below","liq_mass","liq_side"],
    "structure":["struct_score","touches","age","stack","struct_type"],
    "options":["opt_wall0","opt_wall1","opt_wall2","opt_flip","opt_regime"]}
CONTEXT=["funding_z","oi_z1","oi_z4","basis_z","imb","cvd_div","book","trend1","trend4","high_vol"]
KINDS=["swing_high","swing_low","bull_fvg","bear_fvg"]+[p+"_"+s for p in ("day","week","month","asia","london","new_york") for s in ("high","low")]

def encode(df):
    d=df.copy()
    d["struct_type"]=d.kind.map({k:i for i,k in enumerate(KINDS)})
    d["liq_side"]=d.kind.map({"long_liq":-1,"short_liq":1})
    # Recompute confluence from the eligible candidate universe so removing a
    # layer removes exactly its contribution, including on other layers' rows.
    dist=d.dist.to_numpy()
    group=d.group.to_numpy()
    flags={name:np.zeros(len(d),dtype=np.int8) for name in ("liq","struct","opt")}
    for ids in d.groupby(["symbol","minutes","ts"],sort=False).indices.values():
        prices=dist[ids]
        for name,arr in flags.items():
            values=np.sort(prices[group[ids]==name])
            if len(values):
                left=np.searchsorted(values,prices-P["confluence_radius_atr"])
                right=np.searchsorted(values,prices+P["confluence_radius_atr"],side="right")
                arr[ids]=right>left
    d["confluence"]=sum(flags.values())
    for long,short in (("liquidation","liq"),("structure","struct"),("options","opt")):
        d["confluence_without_"+long]=d.confluence-flags[short]
    return d

def variants():
    all_layers=sum(LAYERS.values(),[])
    v={"full":BASE+CONTEXT+all_layers+["confluence"],"funding":["funding_z"]}
    for name,cols in LAYERS.items():
        v[name]=BASE+cols
        v["without_"+name]=BASE+CONTEXT+[c for c in all_layers if c not in cols]+["confluence_without_"+name]
    return v

def splits(d):
    times=d.ts.drop_duplicates().sort_values().tolist()
    gap=pd.Timedelta(minutes=P["embargo_minutes"])
    for k in range(3):
        start=times[int(len(times)*(.55+.15*k))]
        end=times[int(len(times)*(.70+.15*k))] if k<2 else times[-1]+pd.Timedelta(seconds=1)
        cal=times[int(len(times)*(.38+.15*k))]
        train=d[d.label_end+gap<cal]
        calibrate=d[(d.ts>=cal)&(d.label_end+gap<start)]
        test=d[(d.ts>=start)&(d.ts<end)]
        if min(len(train),len(calibrate),len(test))==0:
            raise ValueError("Insufficient time coverage for purged folds")
        yield train,calibrate,test

def fit_pair(train,cal,cols):
    pair=[]
    for goal in ("sweep","reverse"):
        t=train.dropna(subset=[goal])
        c=cal.dropna(subset=[goal])
        if t[goal].nunique()!=2 or c[goal].nunique()!=2:
            raise ValueError(f"Insufficient classes for {goal}")
        if len(t)>40000:
            t=t.sample(40000,random_state=27)
        estimator=LGBMClassifier(n_estimators=60,num_leaves=15,min_child_samples=75,learning_rate=.07,n_jobs=2,
                                 verbosity=-1,random_state=27,deterministic=True,force_col_wise=True)
        estimator.fit(t[cols],t[goal])
        calibrator=IsotonicRegression(out_of_bounds="clip").fit(estimator.predict_proba(c[cols])[:,1],c[goal])
        pair.append((estimator,calibrator))
    return pair

def predict(pair,d,cols):
    return [iso.predict(m.predict_proba(d[cols])[:,1]) for m,iso in pair]

def metrics(d,ps,pr):
    joint=d.reverse.fillna(0).to_numpy()
    result={}
    for goal,y,p in (("sweep",d.sweep,ps),("reverse",d.reverse,pr),("joint",joint,ps*pr)):
        mask=pd.notna(y)
        y,p=np.asarray(y)[mask],np.asarray(p)[mask]
        result[goal+"_brier"]=brier_score_loss(y,p) if len(y) else np.nan
        result[goal+"_auc"]=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
    return result

def controls(data):
    """Match pool distance and direction to another decision in the same volatility regime."""
    rng=np.random.default_rng(27)
    samples=[]
    for (sym,minutes,vol),group in data.groupby(["symbol","minutes","high_vol"]):
        bars=timeframes(load_bars(sym),minutes)
        hi,lo,cl=(bars[k].to_numpy() for k in ("high","low","close"))
        clock=bars.index+pd.Timedelta(minutes=minutes)
        indices={t:j for j,t in enumerate(clock)}
        times=group.drop_duplicates("ts")[["ts","atr","close"]].reset_index(drop=True)
        if len(times)<2:
            continue
        pos={t:j for j,t in enumerate(times.ts)}
        # A nonzero cyclic offset prevents selecting the same decision.
        for r in group.loc[group.group=="liq"].itertuples():
            q=times.iloc[(pos[r.ts]+rng.integers(1,len(times)))%len(times)]
            i=indices[q.ts]
            n=P["sweep_horizon_minutes"]//minutes
            rr=P["reversal_horizon_minutes"]//minutes
            if i+n+rr>=len(clock) or clock[i+n+rr]-clock[i]!=pd.Timedelta(minutes=(n+rr)*minutes):
                continue
            y=outcome(hi,lo,cl,i,q.close+r.dist*q.atr,q.atr,np.sign(r.dist),n,rr)
            samples.append((r.Index,r.sweep,y[0],y[1],r.dist))
    return pd.DataFrame(samples,columns=["row","pool","random","reverse","dist"])

def experiment(d,dest):
    dest.mkdir(exist_ok=True)
    metrics_rows=[]; reliability=[]; predictions=[]; hypothesis=[]; folds=[]
    for fold,(tr,ca,te) in enumerate(splits(d),1):
        folds.append(dict(fold=fold,train_end=str(tr.label_end.max()),cal_start=str(ca.ts.min()),cal_end=str(ca.label_end.max()),test_start=str(te.ts.min()),test_end=str(te.ts.max())))
        for name,cols in variants().items():
            if name=="funding":
                # Fixed crowding rule. Estimate each bucket's event frequencies on calibration data.
                bins=[-np.inf,-2,-.5,.5,2,np.inf]
                rates=ca.groupby(pd.cut(ca.funding_z,bins),observed=True)[["sweep","reverse"]].mean()
                probs=rates.reindex(pd.cut(te.funding_z,bins)).fillna(ca[["sweep","reverse"]].mean())
                ps,pr=probs.sweep.to_numpy(),probs.reverse.to_numpy()
            else:
                pair=fit_pair(tr,ca,cols)
                ps,pr=predict(pair,te,cols)
            option_support=all(part.opt_regime.notna().any() for part in (tr,ca,te))
            metrics_rows.append(dict(fold=fold,variant=name,n=len(te),option_rows=int(te.opt_regime.notna().sum()),
                                     options_testable=option_support,**metrics(te,ps,pr)))
            confl=te.confluence.ge(2).to_numpy()
            if confl.any():
                metrics_rows[-1]["confluent_joint_brier"]=metrics(te[confl],ps[confl],pr[confl])["joint_brier"]
            if name=="full":
                predictions.append(te.assign(p_sweep=ps,p_reverse=pr,fold=fold))
                for goal,y,pred in [("sweep",te.sweep,ps),("reverse",te.reverse,pr)]:
                    bins=pd.DataFrame(dict(y=y.to_numpy(),p=pred)).dropna()
                    for bucket,rows in bins.groupby(np.minimum((bins.p*10).astype(int),9)):
                        reliability.append(dict(fold=fold,goal=goal,bin=bucket,n=len(rows),predicted=rows.p.mean(),observed=rows.y.mean()))
                if fold==3:
                    joblib.dump(dict(pair=pair,cols=cols,cutoff=ca.label_end.max()),dest/"model.joblib")
        ref=controls(tr)
        probe=controls(te)
        if len(ref) and len(probe):
            ref["bin"]=np.floor(ref.dist*4)
            rates=ref.groupby("bin")[["random","reverse"]].mean()
            actual=te.loc[probe.row]
            pred=rates.reindex(np.floor(probe.dist*4)).fillna(ref[["random","reverse"]].mean())
            pp,rr=pred.random.to_numpy(),pred.reverse.to_numpy()
            metrics_rows.append(dict(fold=fold,variant="matched_random",n=len(actual),**metrics(actual,pp,rr)))
            full=predictions[-1].loc[probe.row]
            metrics_rows.append(dict(fold=fold,variant="full_on_matched",n=len(full),**metrics(full,full.p_sweep.to_numpy(),full.p_reverse.to_numpy())))
            hypothesis.append(dict(fold=fold,hypothesis="H1",n=len(probe),pool=probe.pool.mean(),control=probe.random.mean()))
        swept=te[te.sweep.eq(1)]
        for cohort,mask in [("extreme",(swept.funding_z.abs()>=2)&(swept.oi_z1>=1)),("neutral",swept.funding_z.abs()<=.5)]:
            hypothesis.append(dict(fold=fold,hypothesis="H2",cohort=cohort,n=int(mask.sum()),reversal_rate=swept.loc[mask,"reverse"].mean()))
        print("Completed fold",fold,len(te),flush=True)
    summary=pd.DataFrame(metrics_rows)
    unsupported=(summary.variant=="options") & summary.options_testable.eq(False)
    score_cols=[k for k in summary if k.endswith(("_brier","_auc"))]
    summary.loc[unsupported,score_cols]=np.nan
    base=summary.loc[summary.variant=="full"].set_index("fold").joint_brier
    summary["delta_joint_brier"]=summary.joint_brier-summary.fold.map(base)
    summary.loc[summary.variant.isin(["matched_random","full_on_matched"]),"delta_joint_brier"]=np.nan
    summary.to_csv(dest/"ablation.csv",index=False)
    pd.DataFrame(folds).to_csv(dest/"folds.csv",index=False)
    pd.DataFrame(hypothesis).to_csv(dest/"hypotheses.csv",index=False)
    rel=pd.DataFrame(reliability)
    rel.to_csv(dest/"reliability.csv",index=False)
    plot_reliability(rel,dest)
    pd.concat(predictions).to_parquet(dest/"predictions.parquet",index=False)
    print(summary.groupby("variant").joint_brier.mean(),flush=True)

def plot_reliability(rel,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained",sharey=True)
    for ax,(goal,title) in zip(axes,[("sweep","Sweep"),("reverse","Reversal given a sweep")]):
        ax.plot([0,1],[0,1],color="0.7",linestyle="--")
        for fold,g in rel[rel.goal.eq(goal)].groupby("fold"):
            ax.plot(g.predicted,g.observed,"o-",label=f"Fold {fold}",markersize=4)
        ax.set(title=title,xlabel="Predicted probability",xlim=(0,1),ylim=(0,1))
    axes[0].set_ylabel("Observed frequency")
    axes[1].legend()
    fig.savefig(dest/"reliability.png",dpi=150)
    plt.close(fig)

def main():
    d=encode(pd.concat([pd.read_parquet(p) for p in sorted((DATA/"labeled").glob("*.parquet"))],ignore_index=True))
    required={(s,m) for s in P["symbols"] for m in P["execution_minutes"]}
    if set(zip(d.symbol,d.minutes))!=required:
        raise ValueError("Both markets and execution frames are required")
    experiment(d,OUT)
    # Restrict the decisive comparison to dates with observable layers.
    covered=d[d.opt_wall0.notna() & (d.liq_above.notna()|d.liq_below.notna())]
    coverage=covered.groupby(["symbol","minutes"]).ts.agg(["min","max","nunique"])
    status=dict(status="pending",covered_rows=len(covered),coverage=coverage.reset_index().to_dict("records"))
    try:
        if set(zip(covered.symbol,covered.minutes))!=required:
            raise ValueError("Point-in-time options and matured labels do not cover both symbols and timeframes")
        for fold in splits(covered):
            for part in fold:
                if set(zip(part.symbol,part.minutes))!=required or part.reverse.dropna().nunique()<2 or part.sweep.nunique()<2:
                    raise ValueError("A purged fold lacks market coverage or observable outcome classes")
                if part.group[part.confluence>=2].empty:
                    raise ValueError("A purged fold has no confluent candidates")
    except ValueError as exc:
        status["reason"]=str(exc)
    else:
        experiment(covered,OUT/"three_layer")
        status["status"]="evaluated"
    (OUT/"three_layer_status.json").write_text(json.dumps(status,indent=2,default=str))
    print(status,flush=True)

if __name__=="__main__":
    main()
