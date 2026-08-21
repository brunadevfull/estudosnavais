#!/usr/bin/env python3
"""Bateria robusta NPPAD: group-CV, extrapolação e persistência temporal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nppad_spike import BASE_FEATURES, load_run


def models():
    return {
        "logistic": make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        "random_forest": make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
        "hist_gradient": make_pipeline(SimpleImputer(), HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=42)),
    }


def threshold(y, prob):
    candidates = [(f1_score(y, prob >= t, zero_division=0), float(t)) for t in np.linspace(.05, .95, 91)]
    return max(candidates)[1]


def persistence(flags: pd.Series, run_ids: pd.Series, n: int) -> pd.Series:
    return flags.groupby(run_ids).transform(lambda x: x.rolling(n, min_periods=n).sum().eq(n)).astype(int)


def evaluate(protocol, split_id, train, val, test, features, normal, atws, persist_n):
    metrics, events, predictions = [], [], []
    for name, model in models().items():
        model.fit(train[features], train.y)
        cut = threshold(val.y.to_numpy(), model.predict_proba(val[features])[:, 1])
        scored = test.copy()
        scored["prob"] = model.predict_proba(scored[features])[:, 1]
        scored["E_raw"] = (scored.prob >= cut).astype(int)
        scored["E"] = persistence(scored.E_raw, scored.severity, persist_n)
        scored["protocol"], scored["split_id"], scored["model"] = protocol, split_id, name
        predictions.append(scored[["protocol", "split_id", "model", "severity", "TIME", "scram_time", "y", "prob", "E_raw", "E"]])
        rows = []
        for sev, run in scored.groupby("severity"):
            s = float(run.scram_time.iloc[0]); window = run[(run.TIME >= s-60) & (run.TIME < s)]
            prior = run[(run.TIME < s-60) & (run.E == 1)]
            hit = window[window.E == 1]
            at_p = int(run[run.TIME <= s].tail(1).E.iloc[0])
            rows.append({"protocol":protocol,"split_id":split_id,"model":name,"severity":int(sev),
                         "scram_time_s":s,"detected_in_60s":int(not hit.empty),
                         "lead_s":s-float(hit.TIME.min()) if not hit.empty else np.nan,
                         "too_early":int(not prior.empty),"E_at_P_ref":at_p,"Q2_noncorroboration":1-at_p})
        ev = pd.DataFrame(rows); events.append(ev)
        nprob = model.predict_proba(normal[features])[:, 1]
        nraw = pd.Series(nprob >= cut); ne = nraw.rolling(persist_n, min_periods=persist_n).sum().eq(persist_n)
        aprob = model.predict_proba(atws[features])[:, 1]
        araw = pd.Series(aprob >= cut); ae = araw.rolling(persist_n, min_periods=persist_n).sum().eq(persist_n)
        metrics.append({"protocol":protocol,"split_id":split_id,"model":name,"threshold":cut,
                        "test_f1":f1_score(scored.y,scored.E,zero_division=0),
                        "test_precision":precision_score(scored.y,scored.E,zero_division=0),
                        "test_recall":recall_score(scored.y,scored.E,zero_division=0),
                        "test_auc":roc_auc_score(scored.y,scored.prob),
                        "runs":len(ev),"detected_runs":int(ev.detected_in_60s.sum()),
                        "too_early_runs":int(ev.too_early.sum()),"q2_noncorroborations":int(ev.Q2_noncorroboration.sum()),
                        "median_lead_s":float(ev.lead_s.median()),
                        "normal_flagged_rows":int(ne.sum()),"normal_any_actuation":bool(ne.any()),
                        "atws_flagged_rows":int(ae.sum()),"atws_any_actuation":bool(ae.any())})
    return metrics, events, predictions


def feature_frame(path):
    frame=pd.read_csv(path); cols=[c for c in BASE_FEATURES if c in frame]
    return pd.concat([frame[cols],frame[cols].diff().fillna(0).add_prefix("d_")],axis=1)


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,default=Path("data/nppad_loca")); p.add_argument("--out",type=Path,default=Path("results/nppad_robust")); p.add_argument("--persistence",type=int,default=2); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    data=pd.concat([load_run(a.data/"csv"/f"{i}.csv",a.data/"reports"/f"{i}_transient_report.txt",i,60) for i in range(1,101)],ignore_index=True)
    features=[c for c in data if c not in {"TIME","severity","scram_time","y"}]
    normal=feature_frame(Path("data/nppad_sample/Normal/1.csv"))[features]
    atws=feature_frame(Path("data/nppad_sample/ATWS/1.csv"))[features]
    all_m=[]; all_e=[]; all_p=[]
    for fold in range(5):
        te=data[data.severity%5==fold]; va=data[data.severity%5==(fold+1)%5]; tr=data[~data.index.isin(pd.concat([te,va]).index)]
        m,e,pred=evaluate("group_cv",str(fold),tr,va,te,features,normal,atws,a.persistence); all_m+=m; all_e+=e; all_p+=pred
    tr=data[data.severity<=70]; va=data[(data.severity>=71)&(data.severity<=80)]; te=data[data.severity>=81]
    m,e,pred=evaluate("extrapolation","81-100",tr,va,te,features,normal,atws,a.persistence); all_m+=m; all_e+=e; all_p+=pred
    pd.DataFrame(all_m).to_csv(a.out/"metrics.csv",index=False); pd.concat(all_e).to_csv(a.out/"events.csv",index=False); pd.concat(all_p).to_csv(a.out/"predictions_by_sample.csv",index=False)
    summary=pd.DataFrame(all_m).groupby(["protocol","model"]).agg({"test_f1":["mean","min"],"detected_runs":"sum","runs":"sum","too_early_runs":"sum","q2_noncorroborations":"sum","normal_any_actuation":"sum","atws_any_actuation":"sum"})
    (a.out/"summary.txt").write_text(summary.to_string()); (a.out/"config.json").write_text(json.dumps({"horizon_s":60,"persistence_samples":a.persistence,"sampling_s":10,"features":features},indent=2))
    print(summary.to_string())

if __name__=="__main__": main()
