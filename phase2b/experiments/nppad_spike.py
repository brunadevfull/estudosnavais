#!/usr/bin/env python3
"""Spike reproduzível: antecipação do scram em LOCA/NPPAD sem vazamento por execução."""

from __future__ import annotations

import argparse
import json
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_FEATURES = [
    "P", "TAVG", "THA", "THB", "TCA", "TCB", "WRCA", "WRCB",
    "PSGA", "PSGB", "VOL", "LVPZ", "VOID", "QMWT", "LSGA", "LSGB",
    "NSGA", "NSGB", "TBLD", "TSAT", "LVCR", "SCMA", "SCMB", "DNBR",
    "PWNT", "PWR", "TFSB", "TFPK", "TPCT", "PPM", "RRCA", "RRCB", "RRCO",
]


def scram_time(path: Path) -> float:
    text = path.read_text(errors="replace")
    match = re.search(r"^0*(\d+(?:\.\d+)?)\s+sec,\s*Reactor Scram", text, re.M)
    if not match:
        raise ValueError(f"Scram não encontrado: {path}")
    return float(match.group(1))


def load_run(csv_path: Path, report_path: Path, severity: int, horizon: float) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    t_scram = scram_time(report_path)
    frame = frame.loc[frame.TIME <= np.ceil(t_scram / 10.0) * 10.0].copy()
    cols = [c for c in BASE_FEATURES if c in frame.columns]
    delta = frame[cols].diff().fillna(0.0).add_prefix("d_")
    out = pd.concat([frame[["TIME"] + cols], delta], axis=1)
    out["severity"] = severity
    out["scram_time"] = t_scram
    out["y"] = ((out.TIME < t_scram) & (out.TIME >= t_scram - horizon)).astype(int)
    return out


def split_interleaved(severity: int) -> str:
    if severity % 5 == 0:
        return "test"
    if severity % 5 == 1:
        return "validation"
    return "train"


def choose_threshold(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    best = (0.5, -1.0)
    for threshold in np.linspace(0.05, 0.95, 91):
        score = f1_score(y, prob >= threshold, zero_division=0)
        if score > best[1]:
            best = (float(threshold), float(score))
    return best


def evaluate(model_name: str, model, data: pd.DataFrame, features: list[str], horizon: float) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    splits = data.severity.map(split_interleaved)
    train = data.loc[splits == "train"]
    validation = data.loc[splits == "validation"]
    test = data.loc[splits == "test"]
    model.fit(train[features], train.y)
    val_prob = model.predict_proba(validation[features])[:, 1]
    threshold, val_f1 = choose_threshold(validation.y.to_numpy(), val_prob)
    test = test.copy()
    test["prob"] = model.predict_proba(test[features])[:, 1]
    test["E"] = (test.prob >= threshold).astype(int)
    y = test.y.to_numpy()
    pred = test.E.to_numpy()

    event_rows = []
    for severity, run in test.groupby("severity"):
        scram = float(run.scram_time.iloc[0])
        pre_scram = run.loc[(run.E == 1) & (run.TIME < scram)]
        target_window = pre_scram.loc[pre_scram.TIME >= scram - horizon]
        too_early = pre_scram.loc[pre_scram.TIME < scram - horizon]
        earliest_any = float(pre_scram.TIME.min()) if not pre_scram.empty else np.nan
        earliest_target = float(target_window.TIME.min()) if not target_window.empty else np.nan
        # O CSV tem passo de 10 s, enquanto o relatório registra o scram a cada
        # 0,5 s. Usa-se a última observação disponível antes da atuação física.
        at_scram = run.loc[run.TIME <= scram].tail(1)
        e_at_p_ref = int(at_scram.E.iloc[0])
        event_rows.append({
            "model": model_name,
            "severity": int(severity),
            "scram_time_s": scram,
            "earliest_E_any_s": earliest_any,
            "earliest_E_in_target_window_s": earliest_target,
            "qualified_lead_s": scram - earliest_target if np.isfinite(earliest_target) else np.nan,
            "flags_too_early": int(len(too_early)),
            "E_at_P_ref": e_at_p_ref,
            "Q1_actuation_s": scram,
            "Q2_actuation_s": scram if e_at_p_ref else np.nan,
            "Q3_actuation_s": min(scram, earliest_any) if np.isfinite(earliest_any) else scram,
            "Q4_actuation_s": earliest_any,
        })
    events = pd.DataFrame(event_rows)
    metrics = {
        "model": model_name,
        "threshold_selected_on_validation": threshold,
        "validation_f1": val_f1,
        "test_row_precision": precision_score(y, pred, zero_division=0),
        "test_row_recall": recall_score(y, pred, zero_division=0),
        "test_row_f1": f1_score(y, pred, zero_division=0),
        "test_row_roc_auc": roc_auc_score(y, test.prob),
        "test_runs": int(events.shape[0]),
        "runs_detected_in_target_window": int(events.qualified_lead_s.notna().sum()),
        "median_qualified_lead_s": float(events.qualified_lead_s.median()),
        "runs_with_too_early_flags": int((events.flags_too_early > 0).sum()),
        "q2_noncorroborations_at_P_ref": int(events.Q2_actuation_s.isna().sum()),
    }
    test.insert(0, "model", model_name)
    return metrics, events, test


def normal_false_alarms(model, threshold: float, path: Path, features: list[str]) -> dict:
    frame = pd.read_csv(path)
    cols = [c for c in BASE_FEATURES if c in frame.columns]
    delta = frame[cols].diff().fillna(0.0).add_prefix("d_")
    x = pd.concat([frame[cols], delta], axis=1)[features]
    prob = model.predict_proba(x)[:, 1]
    flags = prob >= threshold
    return {
        "normal_rows": int(len(frame)),
        "normal_flagged_rows": int(flags.sum()),
        "normal_false_actuation": bool(flags.any()),
        "normal_first_flag_s": float(frame.loc[flags, "TIME"].min()) if flags.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/nppad_loca"))
    parser.add_argument("--normal", type=Path, default=Path("data/nppad_sample/Normal/1.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/nppad_spike"))
    parser.add_argument("--horizon", type=float, default=60.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = [load_run(args.data / "csv" / f"{i}.csv", args.data / "reports" / f"{i}_transient_report.txt", i, args.horizon) for i in range(1, 101)]
    data = pd.concat(runs, ignore_index=True)
    features = [c for c in data.columns if c not in {"TIME", "severity", "scram_time", "y"}]
    models = {
        "logistic": make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        "random_forest": make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
    }
    all_metrics, all_events, all_predictions = [], [], []
    for name, model in models.items():
        metrics, events, predictions = evaluate(name, model, data, features, args.horizon)
        metrics.update(normal_false_alarms(model, metrics["threshold_selected_on_validation"], args.normal, features))
        all_metrics.append(metrics)
        all_events.append(events)
        all_predictions.append(predictions)

    pd.DataFrame(all_metrics).to_csv(args.out / "metrics.csv", index=False)
    pd.concat(all_events, ignore_index=True).to_csv(args.out / "events.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(args.out / "predictions_by_sample.csv", index=False)
    provenance = {
        "dataset": "NPPAD / LOCA",
        "repository": "https://github.com/thu-inet/NuclearPowerPlantAccidentData",
        "commit": "5aca41d76005a95a4add6b3a1ba9f9c73742c826",
        "horizon_s": args.horizon,
        "split": "severity modulo 5: test=0, validation=1, train=2/3/4",
        "features": features,
        "excluded_as_direct_leakage_or_actuation": ["WLR", "WBK", "WHPI", "WECS", "WCSP", "FRCL", "MH2"],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    print(pd.DataFrame(all_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
