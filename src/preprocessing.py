"""Vlastní transformátor pro předzpracování klinických a laboratorních příznaků."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class PredzpracovaniPriznaku(BaseEstimator, TransformerMixin):
    """Ošetří odlehlé hodnoty, vytvoří klinické kombinace příznaků a potlačí zešikmení."""

    def __init__(self, dolni_kvantil: float = 0.01, horni_kvantil: float = 0.99, orezat_extremy: bool = True, vybrane_priznaky: list[str] | None = None): # nastavení hranic pro ořezávání hodnot
        self.dolni_kvantil = dolni_kvantil
        self.horni_kvantil = horni_kvantil
        self.orezat_extremy = orezat_extremy
        self.vybrane_priznaky = vybrane_priznaky

    def fit(self, X: pd.DataFrame, y=None):
        """Naučí se pořadí sloupců a hraniční kvantily pouze z trénovacích dat."""
        X_df = pd.DataFrame(X)
        self.sloupce = list(X_df.columns) #názvy a pořadí 12 vstupních sloupců
        self.meze = {} #k zapisování horní a dolní meze pro každý sloupec

        if "doba_sledovani" in self.sloupce:
            self.sloupce.remove("doba_sledovani")

        self.meze = {}
        if self.orezat_extremy:   #meze počítáme jen když je ořezávání zapnuté
            for col in self.sloupce:
                if X_df[col].nunique(dropna=True) > 2: #pokud jsou ve sloupci pouze 2 hodnoty (je binární), přaskakuje sloupec, protože nemá smysl jej ořezávat
                    dolni = float(X_df[col].quantile(self.dolni_kvantil)) #počítá hodnotu na dolním kvantilu
                    horni = float(X_df[col].quantile(self.horni_kvantil)) #počítá hodnotu na horním kvantilu
                    self.meze[col] = (dolni, horni)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplikuje ořezání extrémů, odvozené příznaky a logaritmickou transformaci."""
        X_out = pd.DataFrame(X)[self.sloupce].copy() #seřazení sloupců a kopie tabulky, abycho nepřepisovaly původní data

        if self.orezat_extremy:
            for col, (dolni, horni) in self.meze.items():
                X_out[col] = X_out[col].clip(lower=dolni, upper=horni) #čísla menší než dolni přepíše na dolni hodnotu a větší než horni na horni, nedojde tak ke smazání pacienta

        #přidání  nových sloupců do tabulky, jedná se o odvozené klinické příznaky
        X_out["kreatinin_ef_pomer"] = X_out["kreatinin_serum"] / (X_out["ejekcni_frakce"] + 1e-5) #snížená ejekční frakce společně se zvýšeným keratininem může značit kardiorenální syndrom
        X_out["vek_x_kreatinin"] = X_out["vek"] * X_out["kreatinin_serum"] #zvýšený kreatinin s věkem znamená vyšší riziko
        X_out["pocet_komorbidit"] = (
            X_out["anemie"] + X_out["diabetes"] + X_out["hypertenze"] + X_out["koureni"]
        ) #nabývá hodnot 0 až 4

        for col in ["cpk", "kreatinin_serum", "kreatinin_ef_pomer"]: #logaritmizace zešikmených hodnot
            if col in X_out.columns:
                X_out[col] = np.log1p(np.maximum(X_out[col], 0))
        # pokud jsme zadaly jen vybrané příznaky, zbytek na konci zahodíme
        if self.vybrane_priznaky is not None:
            X_out = X_out[self.vybrane_priznaky]

        return X_out