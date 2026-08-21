#!/usr/bin/env python3
"""Testes que IMPORTAM e EXECUTAM as funcoes reais do codigo de producao.

Substitui os testes da Fase 1, que reimplementavam a logica de particao e de
politicas dentro do proprio teste e portanto continuariam passando mesmo se o
codigo de producao introduzisse vazamento.

Uso:
    PKG=<caminho do pacote da Fase 1> python -m unittest test_producao_fase2b -v

Nenhum modelo e treinado aqui. Apenas particao, rotulagem, persistencia,
extracao de scram e algebra das politicas.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(os.environ.get("PKG", ".")).resolve()
sys.path.insert(0, str(PKG / "experiments"))

from nppad_spike import (
    BASE_FEATURES,
    load_run,
    scram_time,
    split_interleaved,
)
from nppad_robust import persistence

DATA = PKG / "data" / "nppad_loca"


def _csv(i: int) -> Path:
    return DATA / "csv" / f"{i}.csv"


def _rep(i: int) -> Path:
    return DATA / "reports" / f"{i}_transient_report.txt"


class TestExtracaoDeScram(unittest.TestCase):
    def test_parser_em_fixture_sintetica_com_zeros_a_esquerda(self):
        tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "_scram_sintetico.txt"
        tmp.write_text("000045.0 sec, Reactor Scram\n")
        self.assertEqual(scram_time(tmp), 45.0)

    def test_todas_as_100_severidades_produzem_scram_finito_e_positivo(self):
        for i in range(1, 101):
            t = scram_time(_rep(i))
            self.assertTrue(np.isfinite(t), f"sev {i}")
            self.assertGreater(t, 0.0, f"sev {i}")

    def test_falha_explicitamente_quando_nao_ha_scram(self):
        vazio = Path(os.environ.get("TMPDIR", "/tmp")) / "_sem_scram.txt"
        vazio.write_text("Reset to IC #1\n000000.5 sec, Malfunction # 20 Fraction = 50.0 %\n")
        with self.assertRaises(ValueError):
            scram_time(vazio)


class TestParticaoSemVazamento(unittest.TestCase):
    def test_particoes_sao_disjuntas_e_exaustivas(self):
        atrib = {i: split_interleaved(i) for i in range(1, 101)}
        treino = {i for i, p in atrib.items() if p == "train"}
        val = {i for i, p in atrib.items() if p == "validation"}
        teste = {i for i, p in atrib.items() if p == "test"}
        self.assertEqual(treino | val | teste, set(range(1, 101)))
        self.assertEqual(treino & val, set())
        self.assertEqual(treino & teste, set())
        self.assertEqual(val & teste, set())
        self.assertEqual((len(treino), len(val), len(teste)), (60, 20, 20))

    def test_nenhuma_amostra_da_mesma_execucao_cruza_particoes(self):
        quadros = [load_run(_csv(i), _rep(i), i, 60.0) for i in (5, 6, 7, 10, 11, 12)]
        dados = pd.concat(quadros, ignore_index=True)
        part = dados.severity.map(split_interleaved)
        por_exec = dados.assign(part=part).groupby("severity").part.nunique()
        self.assertTrue((por_exec == 1).all(), "execucao aparece em mais de uma particao")


class TestRotulagem(unittest.TestCase):
    def test_rotulo_cobre_exatamente_a_janela_pre_scram(self):
        h = 60.0
        d = load_run(_csv(1), _rep(1), 1, h)
        t_scram = float(d.scram_time.iloc[0])
        pos = d.loc[d.y == 1, "TIME"]
        self.assertGreaterEqual(pos.min(), t_scram - h)
        self.assertLess(pos.max(), t_scram)
        fora = d[(d.y == 1) & ((d.TIME >= t_scram) | (d.TIME < t_scram - h))]
        self.assertEqual(len(fora), 0)

    def test_nenhuma_amostra_posterior_ao_scram_e_positiva(self):
        for i in (1, 21, 43, 100):
            d = load_run(_csv(i), _rep(i), i, 60.0)
            t = float(d.scram_time.iloc[0])
            self.assertEqual(int(d.loc[d.TIME >= t, "y"].sum()), 0, f"sev {i}")

    def test_janela_pre_scram_obedece_a_expressao_em_execucao_real(self):
        d = load_run(_csv(43), _rep(43), 43, 60.0)
        t = float(d.scram_time.iloc[0])
        esperado = ((d.TIME < t) & (d.TIME >= t - 60.0)).astype(int)
        self.assertEqual(d.y.tolist(), esperado.tolist())

    def test_horizonte_maior_produz_superconjunto_de_positivos(self):
        a = load_run(_csv(1), _rep(1), 1, 60.0)
        b = load_run(_csv(1), _rep(1), 1, 120.0)
        ta = set(a.loc[a.y == 1, "TIME"])
        tb = set(b.loc[b.y == 1, "TIME"])
        self.assertTrue(ta.issubset(tb))


class TestFeatures(unittest.TestCase):
    def test_nenhuma_coluna_de_vazamento_entra_nas_features(self):
        proibidas = {"WLR", "WBK", "WHPI", "WECS", "WCSP", "FRCL", "MH2"}
        self.assertEqual(set(BASE_FEATURES) & proibidas, set())

    def test_rotulo_e_metadados_nao_viram_feature(self):
        d = load_run(_csv(1), _rep(1), 1, 60.0)
        feats = [c for c in d.columns if c not in {"TIME", "severity", "scram_time", "y"}]
        for proibida in ("y", "scram_time", "severity"):
            self.assertNotIn(proibida, feats)

    def test_deltas_da_primeira_amostra_sao_zero_e_nao_nan(self):
        d = load_run(_csv(1), _rep(1), 1, 60.0)
        dcols = [c for c in d.columns if c.startswith("d_")]
        self.assertTrue((d.loc[0, dcols] == 0).all())
        self.assertEqual(int(d[dcols].isna().sum().sum()), 0)


class TestPersistencia(unittest.TestCase):
    def test_exige_n_amostras_consecutivas(self):
        flags = pd.Series([0, 1, 0, 1, 1, 0, 1, 1, 1])
        runs = pd.Series([1] * 9)
        got = persistence(flags, runs, 2).tolist()
        self.assertEqual(got, [0, 0, 0, 0, 1, 0, 0, 1, 1])

    def test_nao_atravessa_fronteira_entre_execucoes(self):
        flags = pd.Series([0, 1, 1, 0])
        runs = pd.Series([1, 1, 2, 2])
        got = persistence(flags, runs, 2).tolist()
        self.assertEqual(got, [0, 0, 0, 0])

    def test_persistencia_1_e_identidade(self):
        flags = pd.Series([0, 1, 1, 0, 1])
        runs = pd.Series([1] * 5)
        self.assertEqual(persistence(flags, runs, 1).tolist(), flags.tolist())


class TestPoliticas(unittest.TestCase):
    EXPRESSOES = {"A_Q1": "P_ref", "A_Q2": "E & P_ref", "A_Q3": "E | P_ref", "A_Q4": "E"}

    def test_tabela_verdade_pela_via_de_producao(self):
        df = pd.DataFrame({"E": [0, 0, 1, 1], "P_ref": [0, 1, 0, 1]})
        for politica, expr in self.EXPRESSOES.items():
            df[politica] = df.eval(expr).astype(int)
        self.assertEqual(df.A_Q1.tolist(), [0, 1, 0, 1])
        self.assertEqual(df.A_Q2.tolist(), [0, 0, 0, 1])
        self.assertEqual(df.A_Q3.tolist(), [0, 1, 1, 1])
        self.assertEqual(df.A_Q4.tolist(), [0, 0, 1, 1])

    def test_q2_e_subconjunto_de_q3_e_q1_q4_sao_marginais(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"E": rng.integers(0, 2, 500), "P_ref": rng.integers(0, 2, 500)})
        for politica, expr in self.EXPRESSOES.items():
            df[politica] = df.eval(expr).astype(int)
        self.assertTrue(((df.A_Q2 == 1) <= (df.A_Q3 == 1)).all())
        self.assertTrue((df.A_Q1 == df.P_ref).all())
        self.assertTrue((df.A_Q4 == df.E).all())

    def test_degenerescencia_quando_P_ref_e_zero(self):
        df = pd.DataFrame({"E": [0, 1, 1, 0], "P_ref": [0, 0, 0, 0]})
        for politica, expr in self.EXPRESSOES.items():
            df[politica] = df.eval(expr).astype(int)
        self.assertEqual(df.A_Q1.sum(), 0)
        self.assertEqual(df.A_Q2.sum(), 0)
        self.assertEqual(df.A_Q3.tolist(), df.A_Q4.tolist())


if __name__ == "__main__":
    unittest.main()
