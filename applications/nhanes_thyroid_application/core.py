"""
Modern application: thyroid profile of NHANES 2007-2012 with IMFCM.

Reuses, by importing them, the methods of the application with the Coomans data
(applications/thyroid_application/core.py), without changing them.
"""
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
RAW_DIR = APP_DIR / "data" / "raw"
RESULTS_DIR = APP_DIR / "results"
TAB_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"

_spec = importlib.util.spec_from_file_location("thyroid_core", APP_DIR.parent / "thyroid_application" / "core.py")
T = importlib.util.module_from_spec(_spec)  # methods, rule for m, admissibility and bootstrap
_spec.loader.exec_module(T)

CYCLES = {"E": "2007", "F": "2009", "G": "2011"}
FILES = ("THYROD", "DEMO", "MCQ", "RXQ_RX")
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}"

FEATURES = ["TSH", "FT4", "TT4", "FT3", "TT3"]
LABELS = {"TSH": "TSH", "FT4": "Free T4", "TT4": "Total T4", "FT3": "Free T3", "TT3": "Total T3"}
SOURCE = {"TSH": "LBXTSH1", "FT4": "LBXT4F", "TT4": "LBXTT4", "FT3": "LBXT3F", "TT3": "LBXTT3"}
LOGGED = ["TSH"]  # the distribution of TSH is log-normal (NACB)
TPO_POSITIVE = 9.0  # IU/mL, cutoff of the assay used in NHANES 2007-2012
TG_POSITIVE = 4.0

DRUGS = {
    "thyroid_hormone": ("LEVOTHYROXINE", "LIOTHYRONINE", "THYROID", "LIOTRIX"),
    "antithyroid": ("METHIMAZOLE", "PROPYLTHIOURACIL"),
    "estrogen": ("ESTRADIOL", "ESTROGEN", "ESTERIFIED ESTROGENS", "ESTROPIPATE", "MESTRANOL"),
    "amiodarone": ("AMIODARONE",),
    "lithium": ("LITHIUM",),
}


def download():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for s, year in CYCLES.items():
        for f in FILES:
            name = f"{f}_{s}.xpt"
            dest = RAW_DIR / name
            if not dest.exists() or dest.stat().st_size == 0:
                subprocess.run(["curl.exe", "-sSfL", "-o", str(dest), URL.format(year=year, name=name)], check=True)


def _drug_flags(rx):
    names = rx["RXDDRUG"].fillna(b"").map(lambda v: v.decode("latin-1") if isinstance(v, bytes) else str(v)).str.upper()
    out = pd.DataFrame({"SEQN": rx["SEQN"]})
    for flag, keys in DRUGS.items():
        if flag == "thyroid_hormone":
            hit = names.str.contains("LEVOTHYROXINE|LIOTHYRONINE|LIOTRIX") | names.str.fullmatch(r"THYROID.*")
        else:
            hit = names.str.contains("|".join(keys))
        out[flag] = hit
    return out.groupby("SEQN").any()


def load():
    """Adults (20+), not pregnant, with the five thyroid function tests."""
    parts = []
    for s in CYCLES:
        t = pd.read_sas(RAW_DIR / f"THYROD_{s}.xpt")
        d = pd.read_sas(RAW_DIR / f"DEMO_{s}.xpt")[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"]]
        m = pd.read_sas(RAW_DIR / f"MCQ_{s}.xpt")[["SEQN", "MCQ160M", "MCQ170M"]]
        rx = _drug_flags(pd.read_sas(RAW_DIR / f"RXQ_RX_{s}.xpt"))
        df = t.merge(d, on="SEQN").merge(m, on="SEQN", how="left").merge(rx, on="SEQN", how="left")
        df["cycle"] = CYCLES[s] + "-" + str(int(CYCLES[s]) + 1)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    for f, src in SOURCE.items():
        df[f] = df[src]
    for flag in DRUGS:
        df[flag] = df[flag].fillna(False).astype(bool)
    df = df[(df["RIDAGEYR"] >= 20) & (df["RIDEXPRG"] != 1)].dropna(subset=FEATURES)
    df = df[(df[FEATURES] > 0).all(axis=1)].copy()
    df["age"] = df["RIDAGEYR"]
    df["female"] = df["RIAGENDR"] == 2
    df["thyroid_problem_ever"] = df["MCQ160M"] == 1
    df["thyroid_problem_now"] = (df["MCQ160M"] == 1) & (df["MCQ170M"] == 1)
    df["tpo_positive"] = df["LBXTPO"] >= TPO_POSITIVE
    df["tg_positive"] = df["LBXATG"] >= TG_POSITIVE
    raw = df.copy()
    for c in LOGGED:
        df[c] = np.log(df[c])
    return df.reset_index(drop=True), raw.reset_index(drop=True)


def standardize(df, features=FEATURES):
    return ((df[features] - df[features].mean()) / df[features].std()).to_numpy(float)
