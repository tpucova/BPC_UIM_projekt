"""Experimenty, ladění hyperparametrů a vizualizace výsledků.

Spuštění:
    python experimenty.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.preprocessing import PredzpracovaniPriznaku
from utils import matice_zamen, mcc, senzitivita, specificita

SLOZKA = Path(__file__).resolve().parent
DATA_PATH = SLOZKA / "data" / "train.csv"


def vyhodnot_pipeline(pipeline_fn, X: pd.DataFrame, y: np.ndarray):
    """Spustí 5-fold CV a vrátí průměrné Train MCC, Val MCC, Se, Sp a predikce."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_mccs, va_mccs, ses, sps = [], [], [], []
    oof_pred = np.zeros(len(y), dtype=int)

    for tr_idx, va_idx in skf.split(X, y):
        pipe = pipeline_fn()
        pipe.fit(X.iloc[tr_idx], y[tr_idx])

        p_tr = pipe.predict(X.iloc[tr_idx])
        p_va = pipe.predict(X.iloc[va_idx])
        oof_pred[va_idx] = p_va

        tr_mccs.append(mcc(*matice_zamen(y[tr_idx], p_tr)))
        tp, tn, fp, fn = matice_zamen(y[va_idx], p_va)
        va_mccs.append(mcc(tp, tn, fp, fn))
        ses.append(senzitivita(tp, fn))
        sps.append(specificita(tn, fp))

    return np.mean(tr_mccs), np.mean(va_mccs), np.mean(ses), np.mean(sps), oof_pred


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=["target"])
    y = data["target"].to_numpy(dtype=int)

    # ---------------------------------------------------------
    # 1. ROZLOŽENÍ PŘÍZNAKŮ (Histogramy) + POROVNÁNÍ ŠKÁLOVÁNÍ
    # ---------------------------------------------------------
    spojite = ["cpk", "trombocyty", "vek", "sodik_serum", "ejekcni_frakce", "kreatinin_serum"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.ravel(), spojite):
        X[col].dropna().hist(ax=ax, bins=25, color="steelblue", edgecolor="black")
        ax.set_title(col)
    plt.suptitle("Rozložení spojitých příznaků (před úpravou)")
    plt.tight_layout()

    print("=== 1. Porovnání škálování (5-fold Val MCC) ===")
    skalovace = {
        "RobustScaler": RobustScaler,
        "StandardScaler (Z-score)": StandardScaler,
        "MinMaxScaler": MinMaxScaler,
    }
    for nazev, scaler_cls in skalovace.items():
        fn = lambda s=scaler_cls: Pipeline([
            ("uprava", PredzpracovaniPriznaku()),
            ("skalovani", s()),
            ("imputace", KNNImputer(n_neighbors=5)),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
        ])
        tr, va, se, sp, _ = vyhodnot_pipeline(fn, X, y)
        print(f"  {nazev:<26} | Val MCC={va:.4f} | Se={se:.4f} | Sp={sp:.4f}")

    # ---------------------------------------------------------
    # 2. VLIV OŘEZÁNÍ EXTRÉMŮ (Winsorizace)
    # ---------------------------------------------------------
    print("\n=== 2. Vliv ořezání extrémů (1.-99. percentil) ===")
    for orezat in [True, False]:
        fn = lambda o=orezat: Pipeline([
            ("uprava", PredzpracovaniPriznaku(orezat_extremy=o)),
            ("skalovani", RobustScaler()),
            ("imputace", KNNImputer(n_neighbors=5)),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
        ])
        tr, va, se, sp, _ = vyhodnot_pipeline(fn, X, y)
        stav = "S ořezáním   " if orezat else "Bez ořezání  "
        print(f"  {stav} | Val MCC={va:.4f} | Se={se:.4f} | Sp={sp:.4f}")

    # ---------------------------------------------------------
    # 3. LADĚNÍ POČTU STROMŮ A HLOUBKY + GRAF PŘEUČENÍ
    # ---------------------------------------------------------
    print("\n=== 3. Ladění počtu stromů (max_depth=4) ===")
    pocty_stromu = [20, 50, 100, 150, 200, 300]
    tr_s, va_s = [], []
    for n in pocty_stromu:
        fn = lambda n_est=n: Pipeline([
            ("uprava", PredzpracovaniPriznaku()),
            ("skalovani", RobustScaler()),
            ("imputace", KNNImputer(n_neighbors=5)),
            ("model", RandomForestClassifier(n_estimators=n_est, max_depth=4, min_samples_leaf=4, random_state=42)),
        ])
        tr, va, se, sp, _ = vyhodnot_pipeline(fn, X, y)
        tr_s.append(tr)
        va_s.append(va)
        print(f"  n_estimators={n:<3} | Train MCC={tr:.4f} | Val MCC={va:.4f}")

    print("\n=== 3b. Ladění hloubky stromu (n_estimators=100) ===")
    hloubky = [2, 3, 4, 5, 6, 8, None]
    tr_h, va_h = [], []
    for d in hloubky:
        fn = lambda depth=d: Pipeline([
            ("uprava", PredzpracovaniPriznaku()),
            ("skalovani", RobustScaler()),
            ("imputace", KNNImputer(n_neighbors=5)),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=4, random_state=42)),
        ])
        tr, va, se, sp, _ = vyhodnot_pipeline(fn, X, y)
        tr_h.append(tr)
        va_h.append(va)
        print(f"  max_depth={str(d):<4} | Train MCC={tr:.4f} | Val MCC={va:.4f}")

    # Graf přeučení (hloubka + počet stromů vedle sebe)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    popisky_h = [str(d) for d in hloubky]
    ax1.plot(popisky_h, tr_h, marker="o", label="Train MCC")
    ax1.plot(popisky_h, va_h, marker="o", label="Val MCC")
    ax1.set_title("Přeučení podle hloubky stromu (max_depth)")
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("MCC")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(pocty_stromu, tr_s, marker="o", label="Train MCC")
    ax2.plot(pocty_stromu, va_s, marker="o", label="Val MCC")
    ax2.set_title("Vliv počtu stromů (n_estimators)")
    ax2.set_xlabel("Počet stromů")
    ax2.set_ylabel("MCC")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()

    # ---------------------------------------------------------
    # 4. DŮLEŽITOST PŘÍZNAKŮ (Feature Importance)
    # ---------------------------------------------------------
    base_pipe = Pipeline([
        ("uprava", PredzpracovaniPriznaku()),
        ("skalovani", RobustScaler()),
        ("imputace", KNNImputer(n_neighbors=5)),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
    ])
    base_pipe.fit(X, y)

    nazvy_priznaku = base_pipe.named_steps["uprava"].transform(X).columns
    dulezitosti = base_pipe.named_steps["model"].feature_importances_
    poradi = np.argsort(dulezitosti)

    plt.figure(figsize=(8, 6))
    plt.barh(nazvy_priznaku[poradi], dulezitosti[poradi], color="teal")
    plt.title("Důležitost příznaků (Random Forest)")
    plt.xlabel("Důležitost")
    plt.tight_layout()

    print("\n=== 4. Zkouška výběru jen top N nejdůležitějších příznaků ===")
    serazene_od_nej = list(nazvy_priznaku[poradi[::-1]])
    for k in [len(serazene_od_nej), 10, 8, 6, 5]:
        vybrane = serazene_od_nej[:k]
        fn = lambda v=vybrane: Pipeline([
            ("uprava", PredzpracovaniPriznaku(vybrane_priznaky=v)),
            ("skalovani", RobustScaler()),
            ("imputace", KNNImputer(n_neighbors=5)),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
        ])
        tr, va, se, sp, _ = vyhodnot_pipeline(fn, X, y)
        print(f"  Top {k:<2} příznaků | Val MCC={va:.4f} | Se={se:.4f} | Sp={sp:.4f}")

    # ---------------------------------------------------------
    # 5. MATICE ZÁMĚN, Se/Sp A ANALÝZA CHYB (FP a FN pacienti)
    # ---------------------------------------------------------
    base_fn = lambda: Pipeline([
        ("uprava", PredzpracovaniPriznaku()),
        ("skalovani", RobustScaler()),
        ("imputace", KNNImputer(n_neighbors=5)),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
    ])
    tr, va, se, sp, oof_pred = vyhodnot_pipeline(base_fn, X, y)
    tp, tn, fp, fn = matice_zamen(y, oof_pred)

    # Graf matice záměn
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred 0 (přežil)", "Pred 1 (zemřel)"])
    ax.set_yticks([0, 1], labels=["Skut 0 (přežil)", "Skut 1 (zemřel)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight="bold")
    ax.set_title(f"Matice záměn (Se={se:.2f}, Sp={sp:.2f}, MCC={va:.2f})")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    # Výpis chybně zařazených pacientů
    chyby = X.copy()
    chyby["skutecnost"] = y
    chyby["predikce"] = oof_pred
    chyby = chyby[chyby["skutecnost"] != chyby["predikce"]]

    print(f"\n=== 5. Analýza chyb (celkem {len(chyby)} chybných z {len(y)} pacientů) ===")
    sloupce_pro_vypis = ["vek", "ejekcni_frakce", "kreatinin_serum", "sodik_serum", "cpk", "skutecnost", "predikce"]
    print(chyby[sloupce_pro_vypis].head(10).to_string())

    # Vykreslí všechny 4 grafy najednou
    plt.show()


if __name__ == "__main__":
    main()