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
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import KNNImputer
from sklearn.metrics import make_scorer, matthews_corrcoef  # pro zakomentovaný experiment s prahem
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.preprocessing import PredzpracovaniPriznaku
from utils import matice_zamen, mcc, senzitivita, specificita

SLOZKA = Path(__file__).resolve().parent
DATA_PATH = SLOZKA / "data" / "train.csv"
MODEL_PATH = SLOZKA / "models" / "model.joblib"


def vytvor_pipeline() -> Pipeline:
    """Sestaví řetězec předzpracování, KNN imputace a klasifikátoru."""
    return Pipeline([
        ("uprava", PredzpracovaniPriznaku(dolni_kvantil=0.01, horni_kvantil=0.99)),  # oříznutí extrémů, přidání sloupců, logaritmizace
        ("skalovani", RobustScaler()),
        ("imputace", KNNImputer(n_neighbors=5)),
        ("vyber_priznaku", SelectFromModel(
            RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, class_weight="balanced", random_state=42),
            threshold=-np.inf, max_features=8,
        )),  # výběr 8 nejdůležitějších příznaků pouze z aktuální trénovací části
        ("model", RandomForestClassifier(  # náhodný les
            n_estimators=200,  # rozhodovací stromy
            max_depth=4,  # maximální počet otázek za sebou
            min_samples_leaf=6,  # kolik pacientů musí zůstat na konci větve
            class_weight="balanced",
            random_state=42,  # fixace náhodných hodnot
        )),
    ])
# Nastavení modelu jsme postupně otestovaly na 5-fold validaci podle Val MCC:
# - počet stromů 50–300 -> nejlíp vyšlo 200
# - hloubka stromu 3–7 -> vyhrála 4 (hlubší už se moc přeučovaly, 3 byla naopak málo)
# - min. počet pacientů v listu 3–8 -> nejlepší výsledek při 6
# - počet příznaků v SelectFromModel 6–12 -> při 8 zmizel šum a Val MCC stouplo na 0.4761


# --- Automatické ladění rozhodovacího prahu (nepoužito) ---
# Proč jsme to zkusily: Výchozí práh pro zařazení do rizikové skupiny je 0.50, ale u nevyvážených dat
# může posunutí prahu někdy zlepšit MCC a zachytit více rizikových pacientů.
# Proč jsme to nevybraly: Na takto malém datasetu bylo hledání prahu nestabilní (v jednotlivých
# foldech skákal mezi 0.42 a 0.67, finální vyšel 0.38). Kvůli tomu kleslo 5-fold Val MCC z 0.4761
# na 0.3942 (a v testing.py MCC z 0.6001 na 0.5803, protože výrazně přibylo planých poplachů).
# Proto necháváme výchozí práh 0.50.
#
# 5-fold validace S laděním prahu (Val MCC = 0.3942):
#             pred 0  pred 1
#   true 0      105      37
#   true 1       23      44
#
# 5-fold validace BEZ ladění prahu (Val MCC = 0.4761 - zvoleno):
#             pred 0  pred 1
#   true 0      111      31
#   true 1       20      47
#
# Výsledek v testing.py (práh 0.38 -> MCC: 0.5803 vs. výchozí práh 0.50 -> MCC: 0.6001):
# S laděním prahu:        BEZ ladění prahu:
#             pred 0  pred 1          pred 0  pred 1
#   true 0      103      39             113      29
#   true 1        7      60              11      56
#

# def vytvor_model() -> TunedThresholdClassifierCV:
#     """Obalí celou linku automatickým hledáním nejlepšího rozhodovacího prahu pro MCC."""
#     return TunedThresholdClassifierCV(
#         estimator=vytvor_pipeline(),
#         scoring=make_scorer(matthews_corrcoef),
#         cv=5,
#         random_state=42,
#     )


def main() -> None:
    data = pd.read_csv(DATA_PATH)  # načtení dat
    X = data.drop(columns=["target"])  # odtržení výsledných hodnot
    y = data["target"].to_numpy(dtype=int)  # uložení správných výsledných hodnot

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # rozdělení pacientů na 5 hromádek se stejným poměrem zemřelých a přeživších
    # skf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)  # vyzkoušeno, dává stejné průměrné MCC - výsledek není náhoda jednoho rozdělení

    train_skore, val_skore, se_skore, sp_skore = [], [], [], []
    celk_tp = celk_tn = celk_fp = celk_fn = 0

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):  # train_idx pro 4 trénovací hromádky, val_idx pro 1 zkušební hromádku
        pipeline = vytvor_pipeline()  # zvolena základní linka s prahem 0.50 (vytvor_model() mělo horší MCC)
        pipeline.fit(X.iloc[train_idx], y[train_idx])  # trénuje pouze na trénovacích hromádkách

        pred_tr = pipeline.predict(X.iloc[train_idx])
        pred_va = pipeline.predict(X.iloc[val_idx])

        mcc_tr = mcc(*matice_zamen(y[train_idx], pred_tr))  # jak dobře model tipoval na trénovacích datech
        tp, tn, fp, fn = matice_zamen(y[val_idx], pred_va)
        mcc_va = mcc(tp, tn, fp, fn)  # jak dobře model tipoval na zkušebních datech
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

    finalni_pipeline = vytvor_pipeline()
    finalni_pipeline.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(finalni_pipeline, MODEL_PATH)
    print(f"\nModel byl úspěšně uložen do: {MODEL_PATH}")


if __name__ == "__main__":
    main()

