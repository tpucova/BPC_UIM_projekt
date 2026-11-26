"""Trénování modelu.

Natrénuje model na trénovacích datech a uloží jej i s naučeným předzpracováním do složky models/.

Spuštění:
    python train.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.preprocessing import PredzpracovaniPriznaku
from utils import matice_zamen, mcc

SLOZKA = Path(__file__).resolve().parent
DATA_PATH = SLOZKA / "data" / "train.csv"
MODEL_PATH = SLOZKA / "models" / "model.joblib"


def vytvor_pipeline() -> Pipeline:
    """Sestaví řetězec předzpracování, KNN imputace a klasifikátoru."""
    return Pipeline([
        ("uprava", PredzpracovaniPriznaku(dolni_kvantil=0.01, horni_kvantil=0.99)), #oříznutí extrémů, přidání sloupců, logaritmizace
        ("skalovani", RobustScaler()), #škálování čísel na hodnoty blízké 0
        ("imputace", KNNImputer(n_neighbors=5)), #doplnění NaN hodnot, podle 5 nejpodobnějších pacientů
        ("model", RandomForestClassifier( #náhodný les
            n_estimators=300, #300 rozhodovacích stromů
            max_depth=4, #maximální počet otázek za sebou
            min_samples_leaf=4, #na konci každé větve musejí zůstat alespoň 4 pacienti
            random_state=42, #fixace náhodných hodnot
        )),
    ])


def main() -> None:
    data = pd.read_csv(DATA_PATH) #načtení dat
    X = data.drop(columns=["target"]) #odtržení výsledných hodnot
    y = data["target"].to_numpy(dtype=int) #uložení správných výsledných hodnot

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) #rozdělení pacientů na 5 hromádek se stejným poměrem zemřelých a přeživších
    train_skore, val_skore = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1): #train_idx pro 4 trénovací hromádky, val_idx pro 1 zkušební hromádku, cyklus proběhne 5x, aby se proměnily všechny hromádky
        pipeline = vytvor_pipeline() #vytvoří prázdnou zkušební linku
        pipeline.fit(X.iloc[train_idx], y[train_idx]) #trénuje pouze na trénovacích hromádkách

        mcc_tr = mcc(*matice_zamen(y[train_idx], pipeline.predict(X.iloc[train_idx]))) #jak dobře model tipoval na trenovacich
        mcc_va = mcc(*matice_zamen(y[val_idx], pipeline.predict(X.iloc[val_idx]))) #jak dobře model tipoval na zkušebních

        train_skore.append(mcc_tr)
        val_skore.append(mcc_va)
        print(f"Fold {fold}: Train MCC = {mcc_tr:.4f} | Val MCC = {mcc_va:.4f}")

    print(f"\n5-fold Train MCC: {np.mean(train_skore):.4f}")
    print(f"5-fold Val MCC:   {np.mean(val_skore):.4f} ± {np.std(val_skore):.4f}")

    #opakování 10x, pacienty vždy rozdělí na jiné náhodné hromádky, aby se zpřesnily výsledky
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    rep_val_skore = []
    for train_idx, val_idx in rskf.split(X, y):
        pipeline = vytvor_pipeline()
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        rep_val_skore.append(mcc(*matice_zamen(y[val_idx], pipeline.predict(X.iloc[val_idx]))))

    print(f"Opakované Val MCC (10x5 CV): {np.mean(rep_val_skore):.4f} ± {np.std(rep_val_skore):.4f}")

    finalni_pipeline = vytvor_pipeline() #poslední čistá linka
    finalni_pipeline.fit(X, y) #finální naučení se modelu na všech 209 pacientech

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True) #vytvoří složku s výsledky pokud ještě neexisstuje
    joblib.dump(finalni_pipeline, MODEL_PATH) #celý naučený model se zabalí do jednoho souboru
    print(f"\nModel byl úspěšně uložen do: {MODEL_PATH}")


if __name__ == "__main__":
    main()