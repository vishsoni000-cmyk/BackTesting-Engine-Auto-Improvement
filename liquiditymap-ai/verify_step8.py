"""Audit saved model results and report the current three-layer evidence gate."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from features import P
from ingest.collector import DATA, load_bars

def audit():
    dest=Path("results")
    preds=pd.read_parquet(dest/"predictions.parquet")
    ablation=pd.read_csv(dest/"ablation.csv")
    folds=pd.read_csv(dest/"folds.csv")
    embargo=pd.Timedelta(minutes=P["embargo_minutes"])
    assert preds[["p_sweep","p_reverse"]].apply(lambda col: col.between(0,1).all()).all()
    clock_columns=["train_end","cal_start","cal_end","test_start","test_end"]
    for c in clock_columns:
        folds[c]=pd.to_datetime(folds[c],utc=True)
    assert (folds.train_end+embargo<folds.cal_start).all()
    assert (folds.cal_end+embargo<folds.test_start).all()
    for fold in folds.itertuples():
        rows=preds[preds.fold==fold.fold]
        assert rows.ts.min()==fold.test_start and rows.ts.max()==fold.test_end
        joint=brier_score_loss(rows.reverse.fillna(0),rows.p_sweep*rows.p_reverse)
        saved=ablation[(ablation.fold==fold.fold)&(ablation.variant=="full")].iloc[0]
        assert np.isclose(joint,saved.joint_brier) and len(rows)==saved.n
    status=json.loads((dest/"three_layer_status.json").read_text())
    feeds=[]
    for sym in P["symbols"]:
        files=list((DATA/"options"/sym).rglob("*.parquet"))
        stamps=[pd.read_parquet(p,columns=["available_at"]).available_at.max() for p in files]
        oldest=pd.to_datetime(min(stamps),unit="ms",utc=True) if stamps else None
        newest=pd.to_datetime(max(stamps),unit="ms",utc=True) if stamps else None
        last_close=load_bars(sym).index.max()+pd.Timedelta(minutes=5)
        first_decision=oldest.ceil("5min") if oldest is not None else None
        first_mature=first_decision+pd.Timedelta(minutes=P["sweep_horizon_minutes"]+P["reversal_horizon_minutes"]) if first_decision is not None else None
        feeds.append(dict(symbol=sym,snapshots=len(files),first_snapshot=oldest,last_snapshot=newest,
                          last_complete_bar_close=last_close,earliest_possible_mature_5m_label=first_mature))
    report=dict(checked_at=pd.Timestamp.now(tz="UTC"),labeled_candidates=sum(len(pd.read_parquet(p,columns=["ts"])) for p in (DATA/"labeled").glob("*.parquet")),
                held_out_predictions=len(preds),folds_verified=len(folds),mature_rows_with_options=int(preds.opt_regime.notna().sum()),
                mean_fold_joint_brier=ablation.groupby("variant").joint_brier.mean().dropna().to_dict(),
                three_layer=status,live_feeds=feeds)
    (dest/"verification.json").write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps(report,indent=2,default=str))

if __name__=="__main__":
    audit()
