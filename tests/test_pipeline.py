import numpy as np
import pandas as pd

from src.preprocessing import PredzpracovaniPriznaku
from train import vytvor_pipeline
from utils import matice_zamen, mcc


def ukazkova_data(pocet: int = 25) -> tuple[pd.DataFrame, np.ndarray]: #vytvoření malé smyšlené tabulky bez nutnosti načtení dat
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "cpk": rng.uniform(40, 1500, pocet),
        "hypertenze": rng.integers(0, 2, pocet),
        "trombocyty": rng.uniform(100000, 450000, pocet),
        "vek": rng.integers(40, 90, pocet),
        "sodik_serum": rng.uniform(125, 145, pocet),
        "pohlavi": rng.integers(0, 2, pocet),
        "koureni": rng.integers(0, 2, pocet),
        "ejekcni_frakce": rng.uniform(15, 65, pocet),
        "diabetes": rng.integers(0, 2, pocet),
        "kreatinin_serum": rng.uniform(0.6, 3.5, pocet),
        "anemie": rng.integers(0, 2, pocet),
        "doba_sledovani": rng.integers(5, 280, pocet),
    })
    y = rng.integers(0, 2, pocet)
    return X, y


def test_predzpracovani_zachova_radky_a_prida_priznaky(): #testování, že se při úpravách neztratí žadný řádek, a že se přidaly nové sloupce
    X, _ = ukazkova_data(20)
    uprava = PredzpracovaniPriznaku()
    X_out = uprava.fit_transform(X)

    assert len(X_out) == len(X)
    assert "doba_sledovani" not in X_out.columns
    assert "sledovani_na_vek" not in X_out.columns
    assert "kreatinin_ef_pomer" in X_out.columns
    assert "pocet_komorbidit" in X_out.columns


def test_pipeline_zvladne_chybejici_hodnoty_a_vrati_0_1(): #umělé smazání dvou hodnot v tabulce, ověření funkčnosti doplňování hodnot
    X, y = ukazkova_data(30)
    X_test = X.iloc[:8].copy()
    X_test.loc[0, "kreatinin_serum"] = np.nan
    X_test.loc[1, "sodik_serum"] = np.nan

    pipe = vytvor_pipeline()
    pipe.fit(X, y)
    predikce = pipe.predict(X_test)

    assert len(predikce) == len(X_test)
    assert set(np.unique(predikce)).issubset({0, 1})


def test_vypocet_mcc(): #ověření, že funkce matice_zmen sprácně počítá a vrací hodnoty 0 nebo 1
    tp, tn, fp, fn = matice_zamen(np.array([1, 0, 1, 0]), np.array([1, 0, 0, 0]))
    assert (tp, tn, fp, fn) == (1, 2, 0, 1)
    assert 0.0 < mcc(tp, tn, fp, fn) < 1.0