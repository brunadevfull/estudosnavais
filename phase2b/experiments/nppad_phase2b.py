#!/usr/bin/env python3
"""NPPAD Fase 2B — execução integral segundo protocolo congelado.

Este módulo NÃO usa resultados experimentais históricos como entrada. Antes de
qualquer fit, exige e verifica o repositório oficial completo, regenera manifesto
e inventário e aborta se as invariantes congeladas não forem satisfeitas.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nppad_spike import BASE_FEATURES
from nppad_robust import persistence

OFFICIAL_REPO = "thu-inet/NuclearPowerPlantAccidentData"
FIXED_COMMIT = "5aca41d76005a95a4add6b3a1ba9f9c73742c826"
# Nenhum hash, contagem de trajetórias distintas, contagem por pool ou contagem
# de SCRAM de execução anterior é usado como oracle. O único identificador
# externo congelado é o commit oficial. A cardinalidade 1.217 é um gate
# estrutural solicitado para o universo de execuções; os 5 blocos e seus hashes
# são regenerados exclusivamente dos bytes deste checkout.
MANIFEST_BLOCK_ORDER = [
    "operacao_mdb", "dose_mdb", "relatorio_txt", "operacao_csv", "dose_csv"
]

PRIMARY_FAMILIES = ["FLB", "LOCA", "LOCAC", "SGATR", "SGBTR", "SLBIC"]
P2_FAMILIES = ["RI", "RW"]
NEGATIVE_EXTERNAL = ["LLB", "LR", "SLBOC"]
QUALITATIVE = ["ATWS", "LACP", "LOF", "Normal", "SP"]
ALL_FAMILIES = set(PRIMARY_FAMILIES + P2_FAMILIES + NEGATIVE_EXTERNAL + QUALITATIVE + ["MD", "TT"])

HORIZON_S = 60.0
PERSISTENCE_N = 2
SEEDS = list(range(10))
BOOTSTRAP_SEED = 20260819
BOOTSTRAP_REPS = 2000
FORBIDDEN_FEATURES = {
    "pool", "family", "severity", "scram_time", "y", "run_id", "filename",
    "csv_path", "report_path", "P_ref", "physical_scram", "exclusion_reason",
}

SCRAM_RE = re.compile(r"^0*(\d+(?:\.\d+)?)\s+sec,\s*Reactor Scram", re.M)
SEV_RE = re.compile(r"-?\d+")


class ProtocolAbort(RuntimeError):
    pass


@dataclass(frozen=True)
class RunSpec:
    family: str
    severity: int
    csv_path: Path
    report_path: Path

    @property
    def run_id(self) -> str:
        return f"{self.family}/{self.severity}"


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def discover_manifest_sets(repo_root: Path) -> dict[str, list[Path]]:
    nppad = repo_root / "NPPAD"
    opcsv = repo_root / "Operation_csv_data"
    dosecsv = repo_root / "Dose_csv_data"
    for d in (nppad, opcsv, dosecsv):
        if not d.is_dir():
            raise ProtocolAbort(f"Diretório oficial ausente: {d}")

    blocks: dict[str, list[Path]] = {k: [] for k in MANIFEST_BLOCK_ORDER}
    for famdir in sorted(p for p in nppad.iterdir() if p.is_dir()):
        for p in famdir.iterdir():
            name = p.name
            if re.fullmatch(r"-?\d+\.mdb", name):
                blocks["operacao_mdb"].append(p)
            elif re.fullmatch(r"-?\d+dose\.mdb", name):
                blocks["dose_mdb"].append(p)
            elif re.fullmatch(r"-?\d+Transient Report\.txt", name):
                blocks["relatorio_txt"].append(p)

    for famdir in sorted(p for p in opcsv.iterdir() if p.is_dir()):
        for p in famdir.iterdir():
            if re.fullmatch(r"-?\d+\.csv", p.name):
                blocks["operacao_csv"].append(p)

    for famdir in sorted(p for p in dosecsv.iterdir() if p.is_dir()):
        for p in famdir.iterdir():
            if re.fullmatch(r"-?\d+dose\.csv", p.name):
                blocks["dose_csv"].append(p)

    for key in blocks:
        blocks[key] = sorted(blocks[key], key=lambda p: p.relative_to(repo_root).as_posix())
    return blocks


def _manifest_run_key(repo_root: Path, block: str, path: Path) -> tuple[str, int]:
    rel = path.relative_to(repo_root)
    family = rel.parent.name
    name = path.name
    patterns = {
        "operacao_mdb": r"(-?\d+)\.mdb",
        "dose_mdb": r"(-?\d+)dose\.mdb",
        "relatorio_txt": r"(-?\d+)Transient Report\.txt",
        "operacao_csv": r"(-?\d+)\.csv",
        "dose_csv": r"(-?\d+)dose\.csv",
    }
    m = re.fullmatch(patterns[block], name)
    if not m:
        raise ProtocolAbort(f"Nome inesperado em {block}: {rel.as_posix()}")
    return family, int(m.group(1))


def build_manifest(repo_root: Path, out_dir: Path) -> dict:
    blocks = discover_manifest_sets(repo_root)
    block_hashes: dict[str, str] = {}
    block_key_sets: dict[str, set[tuple[str, int]]] = {}
    all_lines: list[str] = []
    all_paths: list[str] = []

    for key, paths in blocks.items():
        lines = []
        keys: set[tuple[str, int]] = set()
        for p in paths:
            rel = p.relative_to(repo_root).as_posix()
            run_key = _manifest_run_key(repo_root, key, p)
            if run_key in keys:
                raise ProtocolAbort(f"Execução duplicada dentro de {key}: {run_key}")
            keys.add(run_key)
            digest = sha256_file(p)
            lines.append(f"{digest}  {rel}\n")
            all_paths.append(rel)
        text = "".join(lines)
        block_hashes[key] = sha256_text(text)
        block_key_sets[key] = keys
        all_lines.extend(lines)

    if len(all_paths) != len(set(all_paths)):
        dup = pd.Series(all_paths)[pd.Series(all_paths).duplicated()].tolist()[:10]
        raise ProtocolAbort(f"Manifesto contém caminhos duplicados: {dup}")

    # Gate estrutural independente: cada execução deve aparecer uma vez em cada
    # um dos cinco blocos. A cardinalidade 1.217 é a única expectativa numérica
    # de universo fornecida ao protocolo; 6.085 surge apenas como 5 x 1.217.
    reference = block_key_sets["operacao_csv"]
    if len(reference) != 1217:
        raise ProtocolAbort(f"Universo de execuções por Operation_csv_data: {len(reference)}, esperado 1217")
    for key, keys in block_key_sets.items():
        if keys != reference:
            missing = sorted(reference - keys)[:10]
            extra = sorted(keys - reference)[:10]
            raise ProtocolAbort(f"Bloco {key} não é bijetivo com operacao_csv; faltam={missing}, extras={extra}")

    derived_unique_paths = len(reference) * len(MANIFEST_BLOCK_ORDER)
    if len(all_paths) != derived_unique_paths:
        raise ProtocolAbort(f"Manifesto estrutural: {len(all_paths)} caminhos, derivado={derived_unique_paths}")

    full_text = "".join(all_lines)
    full_sha = sha256_text(full_text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "MANIFEST_NPPAD_REGENERADO.txt").write_text(full_text)
    report = {
        "unique_paths": len(all_paths),
        "derived_unique_paths": derived_unique_paths,
        "execution_universe": len(reference),
        "sha256": full_sha,
        "historical_hash_oracle_used": False,
        "blocks": {
            k: {"count": len(blocks[k]), "sha256": block_hashes[k]}
            for k in blocks
        },
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def official_run_specs(repo_root: Path) -> list[RunSpec]:
    csv_root = repo_root / "Operation_csv_data"
    rep_root = repo_root / "NPPAD"
    specs: list[RunSpec] = []
    for famdir in sorted(p for p in csv_root.iterdir() if p.is_dir()):
        family = famdir.name
        for csv_path in sorted(famdir.iterdir(), key=lambda p: p.name):
            if not re.fullmatch(r"-?\d+\.csv", csv_path.name):
                continue
            severity = int(csv_path.stem)
            report = rep_root / family / f"{severity}Transient Report.txt"
            if not report.is_file():
                raise ProtocolAbort(f"Relatório ausente para {family}/{severity}: {report}")
            specs.append(RunSpec(family, severity, csv_path, report))
    if len(specs) != 1217:
        raise ProtocolAbort(f"Inventário de execuções: {len(specs)}, esperado 1217")
    fams = {s.family for s in specs}
    if fams != ALL_FAMILIES:
        raise ProtocolAbort(f"Famílias divergentes. Encontradas={sorted(fams)} esperadas={sorted(ALL_FAMILIES)}")
    return specs


def extract_scram_time(report_path: Path) -> float | None:
    text = report_path.read_text(errors="replace")
    m = SCRAM_RE.search(text)
    return float(m.group(1)) if m else None


def physical_scram_signature(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path, usecols=lambda c: c in {"TIME", "PWNT"})
    if "PWNT" not in df.columns or df.empty:
        raise ProtocolAbort(f"PWNT ausente/vazio em {csv_path}")
    p = pd.to_numeric(df.PWNT, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p).any():
        raise ProtocolAbort(f"PWNT sem valores finitos em {csv_path}")
    initial = float(p[np.flatnonzero(np.isfinite(p))[0]])
    pmin = float(np.nanmin(p))
    drops = p[:-1] - p[1:]
    max_drop = float(np.nanmax(drops)) if len(drops) else 0.0
    min_ratio = pmin / initial if initial else math.nan
    passed = bool(np.isfinite(min_ratio) and min_ratio < 0.05 and max_drop >= 50.0)
    return {
        "pwnt_initial": initial,
        "pwnt_min": pmin,
        "pwnt_min_ratio": min_ratio,
        "pwnt_max_one_step_drop_pp": max_drop,
        "physical_scram": passed,
    }


def md_representatives(specs: list[RunSpec]) -> tuple[set[str], dict[str, str]]:
    md = [s for s in specs if s.family == "MD"]
    by_hash: dict[str, list[RunSpec]] = {}
    run_hash = {}
    for s in md:
        h = sha256_file(s.csv_path)
        run_hash[s.run_id] = h
        by_hash.setdefault(h, []).append(s)
    reps: set[str] = set()
    for group in by_hash.values():
        # regra objetiva e estável: menor severidade nominal do grupo idêntico
        representative = min(group, key=lambda s: s.severity)
        reps.add(representative.run_id)
    return reps, run_hash


def assign_pool(spec: RunSpec, md_reps: set[str]) -> tuple[str, str]:
    f, s = spec.family, spec.severity
    if f in PRIMARY_FAMILIES:
        return "P1", "primary"
    if f == "RW":
        return "P2", "RI_RW_axis"
    if f == "RI":
        if -100 <= s <= -83:
            return "X", "RI_aborted_duplicate_-83_-100"
        if s == -24:
            return "X", "RI_right_censored_-24"
        return "P2", "RI_RW_axis"
    if f in NEGATIVE_EXTERNAL:
        return "N", "external_negative"
    if f in QUALITATIVE:
        return "Q", "qualitative_n1"
    if f == "MD":
        return ("S", "MD_distinct_representative") if spec.run_id in md_reps else ("X", "MD_byte_duplicate")
    if f == "TT":
        return "X", "TT_label_physics_contradiction"
    raise ProtocolAbort(f"Família sem regra de pool: {f}")


def build_inventory(repo_root: Path, out_dir: Path) -> pd.DataFrame:
    specs = official_run_specs(repo_root)
    md_reps, md_hashes = md_representatives(specs)
    rows = []
    for i, spec in enumerate(specs, 1):
        frame = pd.read_csv(spec.csv_path)
        if "TIME" not in frame.columns:
            raise ProtocolAbort(f"TIME ausente em {spec.csv_path}")
        pool, reason = assign_pool(spec, md_reps)
        scram = extract_scram_time(spec.report_path)
        phys = physical_scram_signature(spec.csv_path)
        rows.append({
            "run_id": spec.run_id,
            "family": spec.family,
            "severity": spec.severity,
            "pool": pool,
            "pool_reason": reason,
            "n_samples": int(len(frame)),
            "time_min_s": float(frame.TIME.min()),
            "time_max_s": float(frame.TIME.max()),
            "scram_time": scram,
            "P_ref": int(scram is not None),
            **phys,
            "csv_sha256": sha256_file(spec.csv_path),
            "md_csv_sha256": md_hashes.get(spec.run_id),
            "csv_path": spec.csv_path.relative_to(repo_root).as_posix(),
            "report_path": spec.report_path.relative_to(repo_root).as_posix(),
        })
        if i % 100 == 0:
            print(f"inventário: {i}/1217", flush=True)
    inv = pd.DataFrame(rows).sort_values(["family", "severity"]).reset_index(drop=True)

    counts = inv.pool.value_counts().to_dict()
    if len(inv) != 1217:
        raise ProtocolAbort(f"Partição final não fecha 1217: {len(inv)}")
    if int(sum(counts.values())) != len(inv):
        raise ProtocolAbort(f"Contagens por pool não fecham o inventário: {counts}")
    # Invariante física do protocolo: P_ref registrado deve ser corroborado pela
    # assinatura PWNT, exceto execuções explicitamente excluídas pelo protocolo.
    # A quantidade resultante NÃO é comparada a qualquer execução anterior.
    bad_recorded = inv[(inv.P_ref == 1) & (~inv.physical_scram) & (inv.pool != "X")]
    if not bad_recorded.empty:
        raise ProtocolAbort(f"P_ref registrado sem assinatura física em execução elegível: {bad_recorded.run_id.head().tolist()}")

    out_dir.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out_dir / "INVENTARIO_POR_EXECUCAO_REGENERADO.csv", index=False)
    fam = inv.groupby(["family", "pool"], dropna=False).agg(
        executions=("run_id", "nunique"),
        samples=("n_samples", "sum"),
        scram=("P_ref", "sum"),
        no_scram=("P_ref", lambda x: int((x == 0).sum())),
    ).reset_index()
    fam.to_csv(out_dir / "INVENTARIO_POR_FAMILIA_REGENERADO.csv", index=False)
    (out_dir / "pool_counts.json").write_text(json.dumps(counts, indent=2))
    empirical = {
        "md_distinct_trajectories": int(len(md_reps)),
        "ri_total": int((inv.family == "RI").sum()),
        "ri_eligible_p2": int(((inv.family == "RI") & (inv.pool == "P2")).sum()),
        "ri_eligible_p_ref": int(((inv.family == "RI") & (inv.pool == "P2") & (inv.P_ref == 1)).sum()),
        "rw_total": int((inv.family == "RW").sum()),
        "rw_p_ref": int(((inv.family == "RW") & (inv.P_ref == 1)).sum()),
        "pool_counts": counts,
        "historical_result_oracle_used": False,
    }
    (out_dir / "EMPIRICAL_PREFLIGHT_FINDINGS.json").write_text(json.dumps(empirical, indent=2, ensure_ascii=False))
    return inv


def feature_names() -> list[str]:
    return BASE_FEATURES + [f"d_{c}" for c in BASE_FEATURES]


def load_model_run(repo_root: Path, row: pd.Series) -> pd.DataFrame:
    path = repo_root / row.csv_path
    raw = pd.read_csv(path)
    missing = [c for c in ["TIME", *BASE_FEATURES] if c not in raw.columns]
    if missing:
        raise ProtocolAbort(f"Schema incompatível em {path}: faltam {missing}")

    # Regra congelada da Fase 1/2A: em execuções com SCRAM, a série usada
    # pelo modelo termina em ceil(t_scram/10)*10. Isso preserva no máximo
    # uma amostra residual pós-SCRAM e impede que a duração pós-evento
    # domine o conjunto negativo. Execuções sem SCRAM mantêm a trajetória
    # integral, pois não possuem ponto de ancoragem para o corte.
    t = row.scram_time
    if not pd.isna(t):
        cutoff = math.ceil(float(t) / 10.0) * 10.0
        raw = raw.loc[raw.TIME <= cutoff].copy()

    # seleção explícita resolve as três colunas extras de SLBIC 1–25
    base = raw[BASE_FEATURES].copy()
    delta = base.diff().fillna(0.0).add_prefix("d_")
    out = pd.concat([raw[["TIME"]].copy(), base, delta], axis=1)
    out["run_id"] = row.run_id
    out["family"] = row.family
    out["severity"] = int(row.severity)
    out["pool"] = row.pool
    out["scram_time"] = row.scram_time
    out["P_ref"] = int(row.P_ref)
    if pd.isna(t):
        out["y"] = 0
    else:
        out["y"] = ((out.TIME >= float(t) - HORIZON_S) & (out.TIME < float(t))).astype(int)
    return out


def build_model_frame(repo_root: Path, inv: pd.DataFrame, pools: Iterable[str] = ("P1", "P2", "N", "S", "Q")) -> pd.DataFrame:
    wanted = inv[inv.pool.isin(list(pools))]
    frames = []
    for i, (_, row) in enumerate(wanted.iterrows(), 1):
        frames.append(load_model_run(repo_root, row))
        if i % 100 == 0:
            print(f"carregamento: {i}/{len(wanted)}", flush=True)
    data = pd.concat(frames, ignore_index=True)
    feats = feature_names()
    if len(feats) != 66 or len(set(feats)) != 66:
        raise ProtocolAbort("Feature set deve ter 66 atributos únicos")
    if set(feats) & FORBIDDEN_FEATURES:
        raise ProtocolAbort(f"Leakage nominal em X: {set(feats) & FORBIDDEN_FEATURES}")
    if data[feats].columns.tolist() != feats:
        raise ProtocolAbort("Ordem das features divergiu")
    dcols = [f"d_{c}" for c in BASE_FEATURES]
    first = data.groupby("run_id", sort=False).head(1)
    if not np.allclose(first[dcols].to_numpy(dtype=float), 0.0, equal_nan=False):
        raise ProtocolAbort("Primeiro delta de pelo menos uma execução não é zero")
    if data[dcols].isna().any().any():
        raise ProtocolAbort("Há NaN nos deltas")
    return data


def model_for(name: str, seed: int):
    if name == "logistic":
        return make_pipeline(
            SimpleImputer(), StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
        )
    if name == "random_forest":
        return make_pipeline(
            SimpleImputer(),
            RandomForestClassifier(
                n_estimators=400, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
            ),
        )
    if name == "hist_gradient":
        # O construtor congelado da Fase 1 não tinha class_weight. O protocolo
        # consolidado manda combinar peso de classe "quando aplicável"; portanto
        # não se introduz aqui um balanceamento de classe que não existia no
        # estimador congelado. O sample_weight da Fase 2B corrige apenas o peso
        # desigual entre execuções.
        return make_pipeline(
            SimpleImputer(),
            HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05,
                l2_regularization=1.0, random_state=seed,
            ),
        )
    raise KeyError(name)


def run_weights(df: pd.DataFrame, class_balance: bool = True) -> np.ndarray:
    counts = df.groupby("run_id").size()
    w = df.run_id.map(1.0 / counts).to_numpy(dtype=float)
    if class_balance:
        # "balanced" sobre a distribuição já reponderada por execução.
        y = df.y.to_numpy(dtype=int)
        total = float(w.sum())
        for cls in (0, 1):
            mass = float(w[y == cls].sum())
            if mass <= 0:
                raise ProtocolAbort(f"Treino sem classe {cls}")
            factor = total / (2.0 * mass)
            w[y == cls] *= factor
    return w


def fit_with_weights(model, X, y, weights: np.ndarray | None):
    if weights is None:
        model.fit(X, y)
        return model
    last_name = model.steps[-1][0]
    model.fit(X, y, **{f"{last_name}__sample_weight": weights})
    return model


def train_weights_for(model_name: str, df: pd.DataFrame, weighted: bool) -> np.ndarray | None:
    if not weighted:
        return None
    # A intervenção pré-especificada da Fase 2B é igualdade de peso por
    # execução. LR/RF conservam seus class_weight congelados; HGB conserva a
    # ausência de class_weight do código-base. Assim não se acrescenta uma
    # nova regra de classe ao HGB nem se duplica o balanceamento em LR/RF.
    counts = df.groupby("run_id").size()
    return df.run_id.map(1.0 / counts).to_numpy(dtype=float)


def choose_tau(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y, prob >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), float(f)
    return best_t, best_f


def score_frame(model, df: pd.DataFrame, tau: float, protocol: str, split_id: str, model_name: str, seed: int, weighted: bool) -> pd.DataFrame:
    feats = feature_names()
    s = df[["run_id", "family", "severity", "pool", "TIME", "scram_time", "P_ref", "y"]].copy()
    s["prob"] = model.predict_proba(df[feats])[:, 1]
    s["E_raw"] = (s.prob >= tau).astype(int)
    s["E"] = persistence(s.E_raw, s.run_id, PERSISTENCE_N)
    s["protocol"] = protocol
    s["split_id"] = split_id
    s["model"] = model_name
    s["seed"] = seed
    s["weighted"] = weighted
    s["tau"] = tau
    return s


def count_alarm_episodes(flags: np.ndarray) -> int:
    f = np.asarray(flags, dtype=int)
    if f.size == 0:
        return 0
    return int(np.sum((f == 1) & (np.r_[0, f[:-1]] == 0)))


def event_metrics(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run_id, run in scored.groupby("run_id", sort=False):
        run = run.sort_values("TIME")
        p_ref = int(run.P_ref.iloc[0])
        scram = run.scram_time.iloc[0]
        alarms = run[run.E == 1]
        duration_s = max(0.0, float(run.TIME.max()) - float(run.TIME.min()) + 10.0)
        episodes = count_alarm_episodes(run.E.to_numpy())
        base = {
            "run_id": run_id,
            "family": run.family.iloc[0],
            "severity": int(run.severity.iloc[0]),
            "pool": run.pool.iloc[0],
            "P_ref": p_ref,
            "n_samples": len(run),
            "exposure_h": duration_s / 3600.0,
            "any_persistent_alarm": int(not alarms.empty),
            "persistent_alarm_episodes": episodes,
            "alarm_fraction": float(run.E.mean()),
            "time_to_first_alarm_s": float(alarms.TIME.min() - run.TIME.min()) if not alarms.empty else np.nan,
            "alarms_per_hour": episodes / (duration_s / 3600.0) if duration_s > 0 else np.nan,
        }
        if p_ref:
            s = float(scram)
            window = run[(run.TIME >= s - HORIZON_S) & (run.TIME < s)]
            hit = window[window.E == 1]
            early = run[(run.TIME < s - HORIZON_S) & (run.E == 1)]
            at_p = run[run.TIME <= s].tail(1)
            e_at_p = int(at_p.E.iloc[0]) if len(at_p) else 0
            base.update({
                "scram_time_s": s,
                "detected_in_60s": int(not hit.empty),
                "missed_in_60s": int(hit.empty),
                "qualified_lead_s": s - float(hit.TIME.min()) if not hit.empty else np.nan,
                "pre_window_alert": int(not early.empty),
                "E_at_P_ref": e_at_p,
                "Q2_noncorroboration": 1 - e_at_p,
            })
        else:
            base.update({
                "scram_time_s": np.nan,
                "detected_in_60s": np.nan,
                "missed_in_60s": np.nan,
                "qualified_lead_s": np.nan,
                "pre_window_alert": np.nan,
                "E_at_P_ref": np.nan,
                "Q2_noncorroboration": np.nan,
            })
        for c in ["protocol", "split_id", "model", "seed", "weighted", "tau"]:
            base[c] = run[c].iloc[0]
        rows.append(base)
    return pd.DataFrame(rows)


def safe_auc(y, p, metric: str):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p) if metric == "roc" else average_precision_score(y, p))


def sample_metrics(scored: pd.DataFrame) -> dict:
    y = scored.y.to_numpy(dtype=int)
    e = scored.E.to_numpy(dtype=int)
    p = scored.prob.to_numpy(dtype=float)
    return {
        "row_precision": float(precision_score(y, e, zero_division=0)),
        "row_recall": float(recall_score(y, e, zero_division=0)),
        "row_f1": float(f1_score(y, e, zero_division=0)),
        "row_roc_auc": safe_auc(y, p, "roc"),
        "row_auprc": safe_auc(y, p, "pr"),
        "row_prevalence": float(y.mean()) if len(y) else np.nan,
        "rows": int(len(y)),
        "runs": int(scored.run_id.nunique()),
    }


def aggregate_event_metrics(ev: pd.DataFrame) -> dict:
    scr = ev[ev.P_ref == 1]
    neg = ev[ev.P_ref == 0]
    return {
        "scram_runs": int(len(scr)),
        "detected_runs": int(scr.detected_in_60s.sum()) if len(scr) else 0,
        "missed_runs": int(scr.missed_in_60s.sum()) if len(scr) else 0,
        "detection_rate": float(scr.detected_in_60s.mean()) if len(scr) else np.nan,
        "median_lead_s": float(scr.qualified_lead_s.median()) if len(scr) else np.nan,
        "pre_window_alert_runs": int(scr.pre_window_alert.sum()) if len(scr) else 0,
        "q2_noncorroborations": int(scr.Q2_noncorroboration.sum()) if len(scr) else 0,
        "q2_noncorroboration_rate": float(scr.Q2_noncorroboration.mean()) if len(scr) else np.nan,
        "no_scram_runs": int(len(neg)),
        "no_scram_any_alarm_runs": int(neg.any_persistent_alarm.sum()) if len(neg) else 0,
        "no_scram_any_alarm_rate": float(neg.any_persistent_alarm.mean()) if len(neg) else np.nan,
        "no_scram_alarm_episodes": int(neg.persistent_alarm_episodes.sum()) if len(neg) else 0,
        "no_scram_exposure_h": float(neg.exposure_h.sum()) if len(neg) else 0.0,
        "no_scram_alarms_per_hour": float(neg.persistent_alarm_episodes.sum() / neg.exposure_h.sum()) if len(neg) and neg.exposure_h.sum() > 0 else np.nan,
        "no_scram_median_time_to_first_alarm_s": float(neg.loc[neg.any_persistent_alarm == 1, "time_to_first_alarm_s"].median()) if len(neg) else np.nan,
        "no_scram_alarm_fraction": float(np.average(neg.alarm_fraction, weights=neg.exposure_h)) if len(neg) and neg.exposure_h.sum() > 0 else np.nan,
    }


def summarize_scored(scored: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    ev = event_metrics(scored)
    m = {**sample_metrics(scored), **aggregate_event_metrics(ev)}
    for c in ["protocol", "split_id", "model", "seed", "weighted", "tau"]:
        m[c] = scored[c].iloc[0]
    return m, ev


def fit_score(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, model_name: str, seed: int, weighted: bool, protocol: str, split_id: str):
    model = model_for(model_name, seed)
    weights = train_weights_for(model_name, train, weighted)
    fit_with_weights(model, train[feature_names()], train.y, weights)
    vprob = model.predict_proba(val[feature_names()])[:, 1]
    tau, val_f1 = choose_tau(val.y.to_numpy(), vprob)
    scored = score_frame(model, test, tau, protocol, split_id, model_name, seed, weighted)
    metrics, ev = summarize_scored(scored)
    metrics["validation_f1_for_tau"] = val_f1
    return model, tau, scored, metrics, ev


def fold_index(severity: pd.Series, p2: bool = False) -> pd.Series:
    s = severity.abs() if p2 else severity
    return s.astype(int) % 5


def assert_disjoint(*dfs: pd.DataFrame):
    sets = [set(d.run_id.unique()) for d in dfs]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = sets[i] & sets[j]
            if inter:
                raise ProtocolAbort(f"Leakage de execução entre partições: {list(inter)[:5]}")


def run_group_cv(data: pd.DataFrame, out_dir: Path, weighted: bool = True):
    metrics_all, events_all, preds_all = [], [], []
    domains = [(f, data[(data.pool == "P1") & (data.family == f)], False) for f in PRIMARY_FAMILIES]
    domains.append(("RI_RW", data[data.pool == "P2"], True))
    for domain, d, p2 in domains:
        fi = fold_index(d.severity, p2)
        for fold in range(5):
            test = d[fi == fold]
            val = d[fi == (fold + 1) % 5]
            train = d[~fi.isin([fold, (fold + 1) % 5])]
            assert_disjoint(train, val, test)
            for seed in SEEDS:
                for model_name in ["logistic", "random_forest", "hist_gradient"]:
                    split_id = f"{domain}:fold{fold}"
                    model, tau, scored, met, ev = fit_score(train, val, test, model_name, seed, weighted, "group_cv", split_id)
                    metrics_all.append(met); events_all.append(ev); preds_all.append(scored)
                    # Negativos externos são exclusivamente avaliação e nunca treino.
                    ext = data[data.pool == "N"]
                    ext_sc = score_frame(model, ext, tau, "group_cv_external_N", split_id, model_name, seed, weighted)
                    em, ee = summarize_scored(ext_sc)
                    metrics_all.append(em); events_all.append(ee); preds_all.append(ext_sc)
    return metrics_all, events_all, preds_all


def lofo_oof_tau(dev: pd.DataFrame, model_name: str, seed: int, weighted: bool) -> tuple[float, float]:
    fi = fold_index(dev.severity, False)
    probs = np.full(len(dev), np.nan, dtype=float)
    # Índice posicional para não depender de índice global.
    dev2 = dev.reset_index(drop=True)
    fi = fold_index(dev2.severity, False)
    for fold in range(5):
        tr = dev2[fi != fold]
        va = dev2[fi == fold]
        assert_disjoint(tr, va)
        model = model_for(model_name, seed)
        fit_with_weights(model, tr[feature_names()], tr.y, train_weights_for(model_name, tr, weighted))
        probs[va.index.to_numpy()] = model.predict_proba(va[feature_names()])[:, 1]
    if np.isnan(probs).any():
        raise ProtocolAbort("LOFO OOF não cobriu todo o desenvolvimento")
    return choose_tau(dev2.y.to_numpy(), probs)


def run_lofo(data: pd.DataFrame, out_dir: Path):
    metrics_all, events_all, preds_all = [], [], []
    p1 = data[data.pool == "P1"]
    for held in PRIMARY_FAMILIES:
        test = p1[p1.family == held]
        dev = p1[p1.family != held]
        if held in set(dev.family):
            raise ProtocolAbort("Família LOFO retida vazou no desenvolvimento")
        for seed in SEEDS:
            for model_name in ["logistic", "random_forest", "hist_gradient"]:
                tau, oof_f1 = lofo_oof_tau(dev, model_name, seed, True)
                model = model_for(model_name, seed)
                fit_with_weights(model, dev[feature_names()], dev.y, train_weights_for(model_name, dev, True))
                split_id = f"held={held}"
                scored = score_frame(model, test, tau, "lofo", split_id, model_name, seed, True)
                met, ev = summarize_scored(scored); met["oof_dev_f1_for_tau"] = oof_f1
                metrics_all.append(met); events_all.append(ev); preds_all.append(scored)
                # N externo avaliado por cada modelo LOFO final, sem influenciar tau/fit.
                ext = data[data.pool == "N"]
                ext_sc = score_frame(model, ext, tau, "lofo_external_N", split_id, model_name, seed, True)
                em, ee = summarize_scored(ext_sc); em["oof_dev_f1_for_tau"] = oof_f1
                metrics_all.append(em); events_all.append(ee); preds_all.append(ext_sc)
                # Pools qualitativo/sensibilidade: avaliação externa, sem médias interpretativas.
                for pool, pname in [("Q", "qualitative"), ("S", "MD_sensitivity")]:
                    q = data[data.pool == pool]
                    qs = score_frame(model, q, tau, f"lofo_external_{pname}", split_id, model_name, seed, True)
                    qm, qe = summarize_scored(qs); qm["oof_dev_f1_for_tau"] = oof_f1
                    metrics_all.append(qm); events_all.append(qe); preds_all.append(qs)
    return metrics_all, events_all, preds_all


def run_extrapolation(data: pd.DataFrame, out_dir: Path):
    metrics_all, events_all, preds_all = [], [], []
    domains = [(f, data[(data.pool == "P1") & (data.family == f)], False) for f in PRIMARY_FAMILIES]
    domains.append(("RI_RW", data[data.pool == "P2"], True))
    for domain, d, p2 in domains:
        mag = d.severity.abs() if p2 else d.severity
        train = d[mag.between(1, 70)]
        val = d[mag.between(71, 80)]
        test = d[mag.between(81, 100)]
        assert_disjoint(train, val, test)
        if not len(train) or not len(val) or not len(test):
            raise ProtocolAbort(f"Extrapolação incompleta em {domain}")
        tails = []
        if domain == "SGBTR": tails.append(("SGBTR_101_110", d[mag.between(101, 110)]))
        if domain == "SLBIC": tails.append(("SLBIC_101", d[mag == 101]))
        for seed in SEEDS:
            for model_name in ["logistic", "random_forest", "hist_gradient"]:
                model, tau, scored, met, ev = fit_score(train, val, test, model_name, seed, True, "extrapolation", f"{domain}:81-100")
                test_run_labels = test[["run_id", "P_ref"]].drop_duplicates()
                p_ref_prevalence = float(test_run_labels.P_ref.mean()) if len(test_run_labels) else math.nan
                met["test_P_ref_prevalence"] = p_ref_prevalence
                met["limitation"] = (
                    "test 81-100 observed 100% P_ref in this independent checkout; false alarms/specificity are not identifiable on this split"
                    if np.isfinite(p_ref_prevalence) and p_ref_prevalence == 1.0
                    else "test 81-100 P_ref prevalence generated from this checkout; interpret class-conditional metrics accordingly"
                )
                metrics_all.append(met); events_all.append(ev); preds_all.append(scored)
                for tail_name, tail in tails:
                    if len(tail):
                        ts = score_frame(model, tail, tau, "extrapolation_external_tail", tail_name, model_name, seed, True)
                        tm, te = summarize_scored(ts)
                        tm["limitation"] = "external tail; reported separately from 81-100"
                        metrics_all.append(tm); events_all.append(te); preds_all.append(ts)
    return metrics_all, events_all, preds_all


def bootstrap_event_metric(ev: pd.DataFrame, metric_fn, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    if ev.empty:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    fam_groups = {fam: g.copy() for fam, g in ev.groupby("family")}
    values = []
    for _ in range(reps):
        pieces = []
        for fam, g in fam_groups.items():
            idx = rng.integers(0, len(g), len(g))
            pieces.append(g.iloc[idx])
        sample = pd.concat(pieces, ignore_index=True)
        values.append(metric_fn(sample))
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) else (np.nan, np.nan)


def zero_event_upper_95(n: int) -> float:
    return float(1.0 - 0.05 ** (1.0 / n)) if n > 0 else np.nan


def add_bootstrap_ci(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["protocol", "split_id", "model", "seed", "weighted"]
    for keys, ev in events.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        scr = ev[ev.P_ref == 1]
        neg = ev[ev.P_ref == 0]
        metrics = {
            "detection_rate": (scr, lambda x: float(x.detected_in_60s.mean()) if len(x) else np.nan),
            "q2_noncorroboration_rate": (scr, lambda x: float(x.Q2_noncorroboration.mean()) if len(x) else np.nan),
            "median_lead_s": (scr, lambda x: float(x.qualified_lead_s.median()) if len(x) else np.nan),
            "pre_window_alert_rate": (scr, lambda x: float(x.pre_window_alert.mean()) if len(x) else np.nan),
            "no_scram_any_alarm_rate": (neg, lambda x: float(x.any_persistent_alarm.mean()) if len(x) else np.nan),
            "no_scram_alarms_per_hour": (neg, lambda x: float(x.persistent_alarm_episodes.sum() / x.exposure_h.sum()) if len(x) and x.exposure_h.sum() > 0 else np.nan),
        }
        for name, (d, fn) in metrics.items():
            point = fn(d)
            lo, hi = bootstrap_event_metric(d, fn)
            upper_zero = np.nan
            if name == "no_scram_any_alarm_rate" and len(d) and int(d.any_persistent_alarm.sum()) == 0:
                upper_zero = zero_event_upper_95(len(d))
            rows.append({**base, "metric": name, "estimate": point, "ci95_low": lo, "ci95_high": hi, "zero_event_upper95": upper_zero, "n_runs": int(len(d))})
    return pd.DataFrame(rows)


def seed_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in [
        "row_precision", "row_recall", "row_f1", "row_roc_auc", "row_auprc",
        "detection_rate", "median_lead_s", "q2_noncorroboration_rate",
        "no_scram_any_alarm_rate", "no_scram_alarms_per_hour",
    ] if c in metrics.columns]
    group_cols = ["protocol", "split_id", "model", "weighted"]
    rows = []
    for keys, g in metrics.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        for c in numeric:
            vals = pd.to_numeric(g[c], errors="coerce").dropna().to_numpy()
            if len(vals):
                rows.append({**base, "metric": c, "median": float(np.median(vals)), "p25": float(np.percentile(vals,25)), "p75": float(np.percentile(vals,75)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n_seeds": int(g.seed.nunique())})
    return pd.DataFrame(rows)


def save_results(out_dir: Path, metrics_list, events_list, preds_list):
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_list)
    events = pd.concat(events_list, ignore_index=True) if events_list else pd.DataFrame()
    preds = pd.concat(preds_list, ignore_index=True) if preds_list else pd.DataFrame()
    metrics.to_csv(out_dir / "metrics_by_seed_fold_family.csv", index=False)
    events.to_csv(out_dir / "metrics_by_execution.csv", index=False)
    preds.to_csv(out_dir / "predictions_by_sample.csv", index=False)
    seed_summary(metrics).to_csv(out_dir / "seed_summary.csv", index=False)
    add_bootstrap_ci(events).to_csv(out_dir / "bootstrap_ci95.csv", index=False)
    return metrics, events, preds


def environment_report() -> dict:
    import sklearn, scipy
    return {
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


def verify_production_suite(pkg_root: Path, log_path: Path):
    cmd = [sys.executable, str(pkg_root / "02_test_producao_fase2b.py"), "-v"]
    env = os.environ.copy(); env["PKG"] = str(pkg_root)
    p = subprocess.run(cmd, cwd=pkg_root, env=env, text=True, capture_output=True)
    log_path.write_text(p.stdout + "\n" + p.stderr)
    if p.returncode != 0:
        raise ProtocolAbort(f"Suíte de produção falhou; ver {log_path}")


def preflight(repo_root: Path, pkg_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit(repo_root)
    if commit is not None and commit != FIXED_COMMIT:
        raise ProtocolAbort(f"HEAD local {commit} != commit congelado {FIXED_COMMIT}")
    verify_production_suite(pkg_root, out_dir / "TESTE_PRE_TREINO.log")
    manifest = build_manifest(repo_root, out_dir)
    inv = build_inventory(repo_root, out_dir)
    # valida schema em todas as execuções elegíveis sem montar ainda o frame total
    for _, r in inv[inv.pool.isin(["P1","P2","N","S","Q"])].iterrows():
        cols = pd.read_csv(repo_root / r.csv_path, nrows=1).columns.tolist()
        missing = [c for c in BASE_FEATURES if c not in cols]
        if missing:
            raise ProtocolAbort(f"Features ausentes em {r.run_id}: {missing}")
    return manifest, inv



def verify_training_checkout(repo_root: Path, inv: pd.DataFrame) -> dict:
    """Confirma que os CSVs usados no treino são os mesmos bytes auditados no preflight."""
    commit = git_commit(repo_root)
    if commit != FIXED_COMMIT:
        raise ProtocolAbort(f"HEAD de treino {commit} != commit congelado {FIXED_COMMIT}")
    eligible = inv[inv.pool.isin(["P1", "P2", "N", "S", "Q"])]
    missing = []
    mismatch = []
    for _, r in eligible.iterrows():
        path = repo_root / r.csv_path
        if not path.is_file():
            missing.append(r.run_id)
            if len(missing) >= 10:
                break
            continue
        got = sha256_file(path)
        if got != r.csv_sha256:
            mismatch.append((r.run_id, got, r.csv_sha256))
            if len(mismatch) >= 10:
                break
    if missing:
        raise ProtocolAbort(f"CSVs oficiais ausentes no checkout de treino: {missing}")
    if mismatch:
        raise ProtocolAbort(f"CSVs de treino divergiram do preflight: {mismatch}")
    return {"eligible_csvs_verified": int(len(eligible)), "commit": commit}


def _domain_frame(data: pd.DataFrame, domain: str) -> tuple[pd.DataFrame, bool]:
    if domain in PRIMARY_FAMILIES:
        return data[(data.pool == "P1") & (data.family == domain)], False
    if domain == "RI_RW":
        return data[data.pool == "P2"], True
    raise ProtocolAbort(f"Domínio desconhecido: {domain}")


def run_group_cv_domain(data: pd.DataFrame, domain: str, seed: int, weighted: bool):
    metrics_all, events_all, preds_all = [], [], []
    d, p2 = _domain_frame(data, domain)
    fi = fold_index(d.severity, p2)
    for fold in range(5):
        test = d[fi == fold]
        val = d[fi == (fold + 1) % 5]
        train = d[~fi.isin([fold, (fold + 1) % 5])]
        assert_disjoint(train, val, test)
        if not len(train) or not len(val) or not len(test):
            raise ProtocolAbort(f"Group-CV vazio: {domain} fold={fold}")
        for model_name in ["logistic", "random_forest", "hist_gradient"]:
            split_id = f"{domain}:fold{fold}"
            model, tau, scored, met, ev = fit_score(
                train, val, test, model_name, seed, weighted, "group_cv", split_id
            )
            metrics_all.append(met); events_all.append(ev); preds_all.append(scored)
            ext = data[data.pool == "N"]
            ext_sc = score_frame(model, ext, tau, "group_cv_external_N", split_id, model_name, seed, weighted)
            em, ee = summarize_scored(ext_sc)
            metrics_all.append(em); events_all.append(ee); preds_all.append(ext_sc)
    return metrics_all, events_all, preds_all


def run_lofo_held(data: pd.DataFrame, held: str, seed: int, weighted: bool):
    if held not in PRIMARY_FAMILIES:
        raise ProtocolAbort(f"Família LOFO inválida: {held}")
    metrics_all, events_all, preds_all = [], [], []
    p1 = data[data.pool == "P1"]
    test = p1[p1.family == held]
    dev = p1[p1.family != held]
    if held in set(dev.family):
        raise ProtocolAbort("Família LOFO retida vazou no desenvolvimento")
    assert_disjoint(dev, test)
    for model_name in ["logistic", "random_forest", "hist_gradient"]:
        tau, oof_f1 = lofo_oof_tau(dev, model_name, seed, weighted)
        model = model_for(model_name, seed)
        fit_with_weights(model, dev[feature_names()], dev.y, train_weights_for(model_name, dev, weighted))
        split_id = f"held={held}"
        scored = score_frame(model, test, tau, "lofo", split_id, model_name, seed, weighted)
        met, ev = summarize_scored(scored); met["oof_dev_f1_for_tau"] = oof_f1
        metrics_all.append(met); events_all.append(ev); preds_all.append(scored)
        ext = data[data.pool == "N"]
        ext_sc = score_frame(model, ext, tau, "lofo_external_N", split_id, model_name, seed, weighted)
        em, ee = summarize_scored(ext_sc); em["oof_dev_f1_for_tau"] = oof_f1
        metrics_all.append(em); events_all.append(ee); preds_all.append(ext_sc)
        for pool, pname in [("Q", "qualitative"), ("S", "MD_sensitivity")]:
            q = data[data.pool == pool]
            qs = score_frame(model, q, tau, f"lofo_external_{pname}", split_id, model_name, seed, weighted)
            qm, qe = summarize_scored(qs); qm["oof_dev_f1_for_tau"] = oof_f1
            metrics_all.append(qm); events_all.append(qe); preds_all.append(qs)
    return metrics_all, events_all, preds_all


def run_extrap_domain(data: pd.DataFrame, domain: str, seed: int, weighted: bool):
    metrics_all, events_all, preds_all = [], [], []
    d, p2 = _domain_frame(data, domain)
    mag = d.severity.abs() if p2 else d.severity
    train = d[mag.between(1, 70)]
    val = d[mag.between(71, 80)]
    test = d[mag.between(81, 100)]
    assert_disjoint(train, val, test)
    if not len(train) or not len(val) or not len(test):
        raise ProtocolAbort(f"Extrapolação incompleta em {domain}")
    tails = []
    if domain == "SGBTR": tails.append(("SGBTR_101_110", d[mag.between(101, 110)]))
    if domain == "SLBIC": tails.append(("SLBIC_101", d[mag == 101]))
    for model_name in ["logistic", "random_forest", "hist_gradient"]:
        model, tau, scored, met, ev = fit_score(
            train, val, test, model_name, seed, weighted, "extrapolation", f"{domain}:81-100"
        )
        test_run_labels = test[["run_id", "P_ref"]].drop_duplicates()
        p_ref_prevalence = float(test_run_labels.P_ref.mean()) if len(test_run_labels) else math.nan
        met["test_P_ref_prevalence"] = p_ref_prevalence
        met["limitation"] = (
            "test 81-100 observed 100% P_ref in this independent checkout; false alarms/specificity are not identifiable on this split"
            if np.isfinite(p_ref_prevalence) and p_ref_prevalence == 1.0
            else "test 81-100 P_ref prevalence generated from this checkout; interpret class-conditional metrics accordingly"
        )
        metrics_all.append(met); events_all.append(ev); preds_all.append(scored)
        for tail_name, tail in tails:
            if len(tail):
                ts = score_frame(model, tail, tau, "extrapolation_external_tail", tail_name, model_name, seed, weighted)
                tm, te = summarize_scored(ts)
                tm["limitation"] = "external tail; reported separately from 81-100"
                metrics_all.append(tm); events_all.append(te); preds_all.append(ts)
    return metrics_all, events_all, preds_all


def save_shard(out_dir: Path, metrics_list, events_list, preds_list, shard_config: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_list)
    events = pd.concat(events_list, ignore_index=True) if events_list else pd.DataFrame()
    preds = pd.concat(preds_list, ignore_index=True) if preds_list else pd.DataFrame()
    metrics.to_csv(out_dir / "metrics.csv.gz", index=False, compression="gzip")
    events.to_csv(out_dir / "events.csv.gz", index=False, compression="gzip")
    preds.to_csv(out_dir / "predictions_by_sample.csv.gz", index=False, compression="gzip")
    add_bootstrap_ci(events).to_csv(out_dir / "bootstrap_ci95.csv.gz", index=False, compression="gzip")
    (out_dir / "shard_config.json").write_text(json.dumps(shard_config, indent=2, ensure_ascii=False))
    return {"metrics_rows": len(metrics), "event_rows": len(events), "prediction_rows": len(preds)}


def aggregate_shards(root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_files = sorted(root.rglob("metrics.csv.gz"))
    event_files = sorted(root.rglob("events.csv.gz"))
    ci_files = sorted(root.rglob("bootstrap_ci95.csv.gz"))
    if not metric_files or not event_files:
        raise ProtocolAbort("Nenhum shard de resultados encontrado para consolidação")
    metrics = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True)
    events = pd.concat([pd.read_csv(p) for p in event_files], ignore_index=True)
    cis = pd.concat([pd.read_csv(p) for p in ci_files], ignore_index=True) if ci_files else pd.DataFrame()
    # invariantes: 10 seeds sem escolher melhor seed e ambos tratamentos de peso.
    missing_seeds = sorted(set(SEEDS) - set(pd.to_numeric(metrics.seed, errors="coerce").dropna().astype(int).unique()))
    if missing_seeds:
        raise ProtocolAbort(f"Consolidação sem todas as seeds: faltam {missing_seeds}")
    if set(metrics.weighted.astype(str).str.lower().unique()) - {"true", "false"}:
        raise ProtocolAbort("Campo weighted inconsistente na consolidação")
    metrics.to_csv(out_dir / "metrics_by_seed_fold_family.csv.gz", index=False, compression="gzip")
    events.to_csv(out_dir / "metrics_by_execution.csv.gz", index=False, compression="gzip")
    cis.to_csv(out_dir / "bootstrap_ci95.csv.gz", index=False, compression="gzip")
    seed_summary(metrics).to_csv(out_dir / "seed_summary.csv", index=False)
    (out_dir / "aggregate_status.json").write_text(json.dumps({
        "status": "COMPLETED", "shard_metric_files": len(metric_files),
        "shard_event_files": len(event_files), "seeds": SEEDS,
        "other_ai_results_used": False,
    }, indent=2))


def cli_preflight(args):
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    status = {"phase": "NPPAD_FASE_2B", "fixed_commit": FIXED_COMMIT, "training_started": False, "other_ai_results_used": False}
    try:
        manifest, inv = preflight(args.repo_root.resolve(), args.pkg_root.resolve(), out)
        status.update({"status": "PREFLIGHT_PASS", "manifest": manifest, "inventory_rows": len(inv)})
    except Exception as exc:
        status.update({"status": "PREFLIGHT_FAIL", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        status["environment"] = environment_report()
        (out / "STATUS_REPRODUCAO.json").write_text(json.dumps(status, indent=2, ensure_ascii=False, default=str))
        (out / "CONFIG_E_AMBIENTE.json").write_text(json.dumps({
            "official_repo": OFFICIAL_REPO, "fixed_commit": FIXED_COMMIT,
            "manifest_serialization": "five disjoint blocks in MANIFEST_BLOCK_ORDER; lexicographic relative path inside each block; lines: sha256<two-spaces>relative_path\\n",
            "manifest_block_order": MANIFEST_BLOCK_ORDER,
            "historical_manifest_oracle_used": False,
            "manifest_values_are_generated_from_fixed_commit": True,
            "base_features": BASE_FEATURES, "derived_features": feature_names(),
            "models": {
                "logistic": {"max_iter": 3000, "class_weight": "balanced"},
                "random_forest": {"n_estimators": 400, "min_samples_leaf": 3, "class_weight": "balanced_subsample", "n_jobs": -1},
                "hist_gradient": {"max_iter": 300, "learning_rate": 0.05, "l2_regularization": 1.0},
            },
            "seeds": SEEDS, "horizon_s": HORIZON_S, "persistence_samples": PERSISTENCE_N,
            "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
            "environment": environment_report(),
        }, indent=2, ensure_ascii=False))


def cli_shard(args):
    if args.seed not in SEEDS:
        raise ProtocolAbort(f"Seed fora do protocolo: {args.seed}")
    inv = pd.read_csv(args.inventory)
    gate = verify_training_checkout(args.repo_root.resolve(), inv)
    data = build_model_frame(args.repo_root.resolve(), inv)
    weights_to_run = [True, False] if args.weighted == "both" else [args.weighted == "true"]
    for weighted in weights_to_run:
        label = "weighted" if weighted else "unweighted"
        target = args.out.resolve() / label if args.weighted == "both" else args.out.resolve()
        shard = {"protocol": args.protocol, "domain": args.domain, "seed": args.seed, "weighted": weighted, **gate,
                 "training_started": True, "other_ai_results_used": False}
        if args.protocol == "group_cv":
            m,e,p = run_group_cv_domain(data, args.domain, args.seed, weighted)
        elif args.protocol == "lofo":
            m,e,p = run_lofo_held(data, args.domain, args.seed, weighted)
        elif args.protocol == "extrapolation":
            m,e,p = run_extrap_domain(data, args.domain, args.seed, weighted)
        else:
            raise ProtocolAbort(args.protocol)
        counts = save_shard(target, m,e,p, shard)
        shard.update(counts); shard["status"] = "COMPLETED"
        (target / "STATUS_REPRODUCAO.json").write_text(json.dumps(shard, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--pkg-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cli_preflight)
    s = sub.add_parser("shard")
    s.add_argument("--repo-root", type=Path, required=True)
    s.add_argument("--inventory", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--protocol", choices=["group_cv", "lofo", "extrapolation"], required=True)
    s.add_argument("--domain", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--weighted", choices=["true", "false", "both"], required=True)
    s.set_defaults(func=cli_shard)
    a = sub.add_parser("aggregate")
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.set_defaults(func=lambda x: aggregate_shards(x.root.resolve(), x.out.resolve()))
    args = ap.parse_args(); args.func(args)


if __name__ == "__main__":
    main()
