"""Experimenty, ladění hyperparametrů a vizualizace výsledků.

Skript slouží k otestování různých postupů úpravy dat,
výběru příznaků a nastavení modelů. Všechno porovnáváme
pomocí 5-fold křížové validace (5-fold CV) - MCC, Senzitivita (Se), Specificita (Sp), AUC

Spuštění:
    python experimenty.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC

from src.preprocessing import PredzpracovaniPriznaku
from utils import matice_zamen, mcc, senzitivita, specificita

SLOZKA = Path(__file__).resolve().parent
DATA_PATH = SLOZKA / "data" / "train.csv"


def vyhodnot_pipeline(pipeline_fn, X: pd.DataFrame, y: np.ndarray):
    """Spustí 5-fold CV a vrátí průměrné Train MCC, Val MCC, Se, Sp a predikce."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # n_splits=5: pro 209 pacientů ideální kompromis (každý validační fold má ~42 pacientů)
    # shuffle=True: promíchání dat před rozdělením, aby nezáleželo na původním pořadí v CSV
    tr_mccs, va_mccs, ses, sps = [], [], [], []
    oof_pred = np.zeros(len(y), dtype=int)

    for tr_idx, va_idx in skf.split(X, y):
        pipe = pipeline_fn()  # v každém foldu nová čistá linka, aby nedošlo k úniku dat
        pipe.fit(X.iloc[tr_idx], y[tr_idx])  # učení jen na 4 trénovacích hromádkách (80 % dat)

        p_tr = pipe.predict(X.iloc[tr_idx])  # predikce na trénovacích datech (pro kontrolu přeučení)
        p_va = pipe.predict(X.iloc[va_idx])  # predikce na 1 zkušební hromádce (20 % dat)
        oof_pred[va_idx] = p_va  # uložení tipů na správné pozice původních pacientů

        tr_mccs.append(mcc(*matice_zamen(y[tr_idx], p_tr)))
        tp, tn, fp, fn = matice_zamen(y[va_idx], p_va)
        va_mccs.append(mcc(tp, tn, fp, fn))
        ses.append(senzitivita(tp, fn))
        sps.append(specificita(tn, fp))

    return np.mean(tr_mccs), np.mean(va_mccs), np.mean(ses), np.mean(sps), oof_pred


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=["target"])  # vstupní příznaky pacientů
    y = data["target"].to_numpy(dtype=int)  # cílová proměnná (0 = přežil, 1 = zemřel)

    # ---------------------------------------------------------
    # 1. ROZLOŽENÍ PŘÍZNAKŮ (Histogramy) + POROVNÁNÍ ŠKÁLOVÁNÍ
    # Závěr: Histogramy ukazují silné zešikmení u 'cpk' a 'kreatinin_serum' (proto v předzpracování logaritmujeme).
    # StandardScaler (Z-skóre) dopadl nejhůře (Val MCC=0.3498), protože je citlivý na extrémy.
    # Zvolen RobustScaler (Val MCC=0.3589), který pracuje s mediánem a je nejbezpečnější pro nová data.
    # ---------------------------------------------------------
    spojite = ["cpk", "trombocyty", "vek", "sodik_serum", "ejekcni_frakce", "kreatinin_serum"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))  # mřížka 2 řádky x 3 sloupce pro 6 spojitých příznaků
    for ax, col in zip(axes.ravel(), spojite):
        X[col].dropna().hist(ax=ax, bins=25, color="steelblue", edgecolor="black")  # bins=25: 25 sloupců stačí k tomu, aby byl vidět tvar rozložení i odlehlé extrémy
        ax.set_title(col)
    plt.suptitle("Rozložení spojitých příznaků (před úpravou)")
    plt.tight_layout()

    print("=== 1. Porovnání škálování (5-fold Val MCC) ===")
    skalovace = {
        "RobustScaler": RobustScaler,  # používá medián a kvartily (odolný vůči extrémům)
        "StandardScaler (Z-score)": StandardScaler,  # používá průměr a směrodatnou odchylku (citlivý na extrémy)
        "MinMaxScaler": MinMaxScaler,  # převádí na interval 0 až 1
    }
    for nazev, scaler_cls in skalovace.items():
        fn = lambda s=scaler_cls: Pipeline([
            ("uprava", PredzpracovaniPriznaku()),
            ("skalovani", s()),
            ("imputace", KNNImputer(n_neighbors=5)),  # 5 nejpodobnějších pacientů (standardní hodnota pro KNN)
            ("model", RandomForestClassifier(
                n_estimators=100,  # 100 stromů
                max_depth=4,  # max. 4 otázky za sebou, aby se strom na 209 datech nepřeučil
                min_samples_leaf=4,  # v každém listu musí zůstat min. 4 pacienti
                random_state=42,
            )),
        ])
        tr, va, se, sp, _ = vyhodnot_pipeline(fn, X, y)
        print(f"  {nazev:<26} | Val MCC={va:.4f} | Se={se:.4f} | Sp={sp:.4f}")

    # ---------------------------------------------------------
    # 2. VLIV OŘEZÁNÍ EXTRÉMŮ (Winsorizace 1.-99. percentil)
    # Závěr: S ořezáním i bez něj vyšlo stejné skóre (Val MCC=0.3589), protože logaritmování, RobustScaler a stromy jsou vůči extrémům odolné.
    # Ořezání v lince ponecháváme jako pojistku proti chybným hodnotám v testovacích datech.
    # ---------------------------------------------------------
    print("\n=== 2. Vliv ořezání extrémů (1.-99. percentil) ===")
    for orezat in [True, False]:  # porovnáme zapnuté vs. vypnuté ořezání nejextrémnějších 1 % hodnot na krajích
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
    # Závěr: Graf hloubky ukazuje přeučení (Train MCC roste až na 0.72, zatímco
    # Val MCC se od hloubky 4-5 nezlepšuje). Omezením max_depth=4 a
    # min_samples_leaf=4 přeučení brzdíme. Výkon se stabilizuje od 50 stromů;
    # ve finálním modelu používáme 200 stromů pro stabilnější predikce.
    # ---------------------------------------------------------
    print("\n=== 3. Ladění počtu stromů (max_depth=4) ===")
    # Zkoušíme rozsah od malého lesa (20) po velký (300), abychom našly bod, kde se výkon ustálí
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
    # Od velmi mělkých stromů (2) po neomezenou hloubku (None), kde je nejlépe vidět přeučení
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

    # Graf přeučení: vlevo vliv hloubky, vpravo vliv počtu stromů
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    popisky_h = [str(d) for d in hloubky]
    ax1.plot(popisky_h, tr_h, marker="o", label="Train MCC")
    ax1.plot(popisky_h, va_h, marker="o", label="Val MCC")
    ax1.set_title("Přeučení podle hloubky stromu (max_depth)")
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("MCC")
    ax1.legend()
    ax1.grid(True, alpha=0.3)  # jemná mřížka (alpha=0.3 = 30 % průhlednost)

    ax2.plot(pocty_stromu, tr_s, marker="o", label="Train MCC")
    ax2.plot(pocty_stromu, va_s, marker="o", label="Val MCC")
    ax2.set_title("Vliv počtu stromů (n_estimators)")
    ax2.set_xlabel("Počet stromů")
    ax2.set_ylabel("MCC")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()

    # ---------------------------------------------------------
    # 4. DŮLEŽITOST PŘÍZNAKŮ A VÝBĚR TOP N (Feature Selection)
    # Závěr: Nejdůležitější jsou odvozené klinické příznaky 'kreatinin_ef_pomer'
    # a 'vek_x_kreatinin'. Binární příznaky (hypertenze, pohlaví, kouření, diabetes)
    # mají téměř nulový přínos a vnášejí šum. Zúžení na Top 10 příznaků zvedlo
    # Val MCC z 0.3489 na 0.4254. Nakonec jsme použili pouze Top 8 příznaků, tato
    # funkce slouží hlavně pro zobrazení důležitosti příznaků v grafu
    # ---------------------------------------------------------
    base_pipe = Pipeline([
        ("uprava", PredzpracovaniPriznaku()),
        ("skalovani", RobustScaler()),
        ("imputace", KNNImputer(n_neighbors=5)),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
    ])
    base_pipe.fit(X, y)  # natrénování na všech datech jen pro zjištění vah jednotlivých příznaků

    nazvy_priznaku = base_pipe.named_steps["uprava"].transform(X).columns
    dulezitosti = base_pipe.named_steps["model"].feature_importances_
    poradi = np.argsort(dulezitosti)  # seřazení indexů od nejméně důležitého po nejdůležitější

    plt.figure(figsize=(8, 6))
    plt.barh(nazvy_priznaku[poradi], dulezitosti[poradi], color="teal")  # vodorovný sloupcový graf
    plt.title("Důležitost příznaků (Random Forest)")
    plt.xlabel("Důležitost")
    plt.tight_layout()

    print("\n=== 4. Zkouška výběru jen top N nejdůležitějších příznaků ===")
    serazene_od_nej = list(nazvy_priznaku[poradi[::-1]])  # otočení pořadí (od nejdůležitějšího dolů)
    # Zkoušíme všech 14 příznaků a postupné ořezávání (10, 8, 6, 5), abychom vyhodily šum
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
    # Závěr: Základní model bez vyvážení tříd měl vysokou specificitu (0.86), ale nízkou senzitivitu (0.46) - přehlédl přes polovinu zemřelých (36 FN).
    # Ruční kontrola ukázala, že chyby vznikají hlavně u atypických pacientů (např. normální laboratorní hodnoty, přesto úmrtí, nebo chybějící cpk).
    # ---------------------------------------------------------
    base_fn = lambda: Pipeline([
        ("uprava", PredzpracovaniPriznaku()),
        ("skalovani", RobustScaler()),
        ("imputace", KNNImputer(n_neighbors=5)),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=4, random_state=42)),
    ])
    tr, va, se, sp, oof_pred = vyhodnot_pipeline(base_fn, X, y)
    tp, tn, fp, fn = matice_zamen(y, oof_pred)

    # Graf matice záměn (řádky = skutečnost, sloupce = predikce)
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

    # Výpis chybně zařazených pacientů (kde se skutečnost nerovná predikci)
    chyby = X.copy()
    chyby["skutecnost"] = y
    chyby["predikce"] = oof_pred
    chyby = chyby[chyby["skutecnost"] != chyby["predikce"]]

    print(f"\n=== 5. Analýza chyb (celkem {len(chyby)} chybných z {len(y)} pacientů) ===")
    sloupce_pro_vypis = ["vek", "ejekcni_frakce", "kreatinin_serum", "sodik_serum", "cpk", "skutecnost", "predikce"]
    print(chyby[sloupce_pro_vypis].head(10).to_string())  # vypíšeme jen prvních 10 chyb pro přehlednost

    # ---------------------------------------------------------
    # 6. POROVNÁNÍ VÍCE MODELŮ (Random Forest vs. LogReg vs. SVM) + ROC KŘIVKY
    # Závěr: Zapnutí class_weight="balanced" zvedlo záchyt zemřelých (Se) ze 46 %
    # na 65.8 %. V přímém srovnání zvítězil Random Forest (Val MCC=0.4412,
    # AUC=0.763) před SVM (MCC=0.3532, AUC=0.737) a Logistickou regresí
    # (MCC=0.3103, AUC=0.719), protože lépe zachytil nelineární vztahy v datech.
    # ---------------------------------------------------------
    print("\n=== 6. Porovnání různých algoritmů (5-fold CV) ===")
    # Všechny modely mají class_weight="balanced", aby vyrovnaly menšinovou třídu zemřelých (32 % vs. 68 %)
    modely = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,  # 200 stromů pro stabilnější hlasování finálního modelu
            max_depth=4,  # stejná hloubka jako z bodu 3b
            min_samples_leaf=4,  # min. 4 pacienti v listu
            class_weight="balanced",
            random_state=42,
        ),
        "Logistická regrese": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,  # zvýšený limit kroků (výchozí je 100), aby algoritmus spolehlivě došel k řešení
            random_state=42,
        ),
        "SVM (RBF jádro)": SVC(
            kernel="rbf",  # nelineární jádro, které umí oddělit i složitější vztahy mezi příznaky
            class_weight="balanced",
            probability=True,  # nutné zapnout, aby SVM umělo vracet pravděpodobnosti pro ROC křivku
            random_state=42,
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    plt.figure(figsize=(7, 5))

    for nazev, clf in modely.items():
        oof_pred = np.zeros(len(y), dtype=int)
        oof_prob = np.zeros(len(y), dtype=float)  # pravděpodobnost úmrtí (0.0 až 1.0) pro ROC křivku
        va_mccs, ses, sps = [], [], []

        for tr_idx, va_idx in skf.split(X, y):
            pipe = Pipeline([
                ("uprava", PredzpracovaniPriznaku()),
                ("skalovani", RobustScaler()),
                ("imputace", KNNImputer(n_neighbors=5)),
                ("model", clf),
            ])
            pipe.fit(X.iloc[tr_idx], y[tr_idx])

            p_va = pipe.predict(X.iloc[va_idx])
            prob_va = pipe.predict_proba(X.iloc[va_idx])[:, 1]  # sloupec 1 = pravděpodobnost třídy 1 (zemřel)

            oof_pred[va_idx] = p_va
            oof_prob[va_idx] = prob_va

            tp, tn, fp, fn = matice_zamen(y[va_idx], p_va)
            va_mccs.append(mcc(tp, tn, fp, fn))
            ses.append(senzitivita(tp, fn))
            sps.append(specificita(tn, fp))

        auc = roc_auc_score(y, oof_prob)  # plocha pod ROC křivkou (0.5 = náhoda, 1.0 = dokonalý model)
        fpr, tpr, _ = roc_curve(y, oof_prob)  # body křivky: osa X = 1-Specificita, osa Y = Senzitivita
        plt.plot(fpr, tpr, label=f"{nazev} (AUC = {auc:.3f})")

        print(
            f"  {nazev:<20} | Val MCC={np.mean(va_mccs):.4f} | "
            f"Se={np.mean(ses):.4f} | Sp={np.mean(sps):.4f} | AUC={auc:.4f}"
        )

    # Šedá čárkovaná úhlopříčka = náhodný klasifikátor (hod mincí, AUC = 0.5)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Náhoda (AUC = 0.500)")
    plt.title("Porovnání ROC křivek různých modelů")
    plt.xlabel("1 - Specificita (FPR)")
    plt.ylabel("Senzitivita (TPR)")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Vykreslí všechna okna s grafy najednou
    plt.show()


if __name__ == "__main__":
    main()