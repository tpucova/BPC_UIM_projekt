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
from sklearn.preprocessing import RobustScaler, MinMaxScaler

from src.preprocessing import PredzpracovaniPriznaku
from utils import matice_zamen, mcc, senzitivita, specificita

SLOZKA = Path(__file__).resolve().parent
DATA_PATH = SLOZKA / "data" / "train.csv"
MODEL_PATH = SLOZKA / "models" / "model.joblib"

TOP_10_PRIZNAKU = [
    "kreatinin_ef_pomer",
    "vek_x_kreatinin",
    "ejekcni_frakce",
    "kreatinin_serum",
    "vek",
    "sodik_serum",
    "cpk",
    "trombocyty",
    "pocet_komorbidit",
    "anemie",
]

def vytvor_pipeline() -> Pipeline:
    """Sestaví řetězec předzpracování, KNN imputace a klasifikátoru."""
    return Pipeline([
        ("uprava", PredzpracovaniPriznaku(dolni_kvantil=0.01, horni_kvantil=0.99, vybrane_priznaky=TOP_10_PRIZNAKU)), #oříznutí extrémů, přidání sloupců, logaritmizace
        ("skalovani", RobustScaler()), #popřípadě zkusit RobustScaler
        ("imputace", KNNImputer(n_neighbors=5)), #doplnění NaN hodnot, podle 5 nejpodobnějších pacientů
        ("model", RandomForestClassifier( #náhodný les
            n_estimators=200, #50-300 rozhodovacích stromů
            max_depth=4, #maximální počet otázek za sebou
            min_samples_leaf=4, #na konci každé větve musejí zůstat alespoň 4 pacienti
            class_weight="balanced",
            random_state=42, #fixace náhodných hodnot
        )),
    ])


def main() -> None:
    data = pd.read_csv(DATA_PATH) #načtení dat
    X = data.drop(columns=["target"]) #odtržení výsledných hodnot
    y = data["target"].to_numpy(dtype=int) #uložení správných výsledných hodnot

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) #rozdělení pacientů na 5 hromádek se stejným poměrem zemřelých a přeživších
    train_skore, val_skore, se_skore, sp_skore = [], [], [], []
    celk_tp = celk_tn = celk_fp = celk_fn = 0

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1): #train_idx pro 4 trénovací hromádky, val_idx pro 1 zkušební hromádku, cyklus proběhne 5x, aby se proměnily všechny hromádky
        pipeline = vytvor_pipeline() #vytvoří prázdnou zkušební linku
        pipeline.fit(X.iloc[train_idx], y[train_idx]) #trénuje pouze na trénovacích hromádkách

        pred_tr = pipeline.predict(X.iloc[train_idx])
        pred_va = pipeline.predict(X.iloc[val_idx])

        mcc_tr = mcc(*matice_zamen(y[train_idx], pipeline.predict(X.iloc[train_idx]))) #jak dobře model tipoval na trenovacich
        tp, tn, fp, fn = matice_zamen(y[val_idx], pred_va)
        mcc_va = mcc(tp, tn, fp, fn) #jak dobře model tipoval na zkušebních
        se_va = senzitivita(tp, fn)
        sp_va = specificita(tn, fp)

        train_skore.append(mcc_tr)
        val_skore.append(mcc_va)
        se_skore.append(se_va)
        sp_skore.append(sp_va)

        celk_tp += tp
        celk_tn += tn
        celk_fp += fp
        celk_fn += fn
        print(f"Fold {fold}: Train MCC={mcc_tr:.4f} | Val MCC={mcc_va:.4f} | Se={se_va:.4f} | Sp={sp_va:.4f}")

    print(f"\n5-fold Train MCC: {np.mean(train_skore):.4f}")
    print(f"5-fold Val MCC:   {np.mean(val_skore):.4f} ± {np.std(val_skore):.4f}")
    print(f"5-fold Se:        {np.mean(se_skore):.4f} ± {np.std(se_skore):.4f}")
    print(f"5-fold Sp:        {np.mean(sp_skore):.4f} ± {np.std(sp_skore):.4f}")

    print("\nSouhrnná matice záměn (5-fold validace):")
    print("            pred 0  pred 1")
    print(f"  true 0  {celk_tn:>7} {celk_fp:>7}")
    print(f"  true 1  {celk_fn:>7} {celk_tp:>7}")


    finalni_pipeline = vytvor_pipeline() #poslední čistá linka
    finalni_pipeline.fit(X, y) #finální naučení se modelu na všech 209 pacientech

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True) #vytvoří složku s výsledky pokud ještě neexisstuje
    joblib.dump(finalni_pipeline, MODEL_PATH) #celý naučený model se zabalí do jednoho souboru
    print(f"\nModel byl úspěšně uložen do: {MODEL_PATH}")


if __name__ == "__main__":
    main()