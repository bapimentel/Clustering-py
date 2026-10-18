"""
Aplicação: subtipos moleculares do câncer de mama (TCGA BRCA PanCancer Atlas) com IMFCM.

Variáveis: expressão (RNA-seq, log2(RSEM + 1)) dos genes dos grupos estrogênio (ESR1, PGR), HER2 (ERBB2, GRB7)
e proliferação (MKI67) do escore de 21 genes (Paik et al., 2004). Validação: subtipo PAM50 e status de
receptores por imuno-histoquímica (patologia), que não entram no agrupamento.
Reaproveita os métodos de applications/thyroid_application/core.py por importação, sem alterá-los.
"""
import importlib.util
import json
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
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

API = "https://www.cbioportal.org/api"
STUDY = "brca_tcga_pan_can_atlas_2018"
LEGACY = "brca_tcga"  # estudo com o status por imuno-histoquímica
GENES = {2099: "ESR1", 5241: "PGR", 2064: "ERBB2", 2886: "GRB7", 4288: "MKI67"}
FEATURES = list(GENES.values())
SUBTYPES = ["LumA", "LumB", "Her2", "Basal"]
K = 4

# Assinatura esperada (sinal em relação à média): Perou et al. (2000), Sørlie et al. (2001), TCGA (2012).
EXPECTED = pd.DataFrame({
    "ESR1": [+1, +1, -1, -1], "PGR": [+1, 0, -1, -1], "ERBB2": [0, 0, +1, -1], "GRB7": [0, 0, +1, 0],
    "MKI67": [-1, +1, +1, +1],
}, index=SUBTYPES)


def download():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    body = RAW_DIR / "body.json"
    body.write_text(json.dumps({"entrezGeneIds": list(GENES), "sampleListId": f"{STUDY}_all"}))
    jobs = {
        "expression.json": ["-X", "POST", "-H", "Content-Type: application/json", "--data", f"@{body}",
                            f"{API}/molecular-profiles/{STUDY}_rna_seq_v2_mrna/molecular-data/fetch?projection=SUMMARY"],
        "clinical_patient.json": [f"{API}/studies/{STUDY}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY"],
        "legacy_clinical_patient.json": [f"{API}/studies/{LEGACY}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY"],
    }
    for name, args in jobs.items():
        dest = RAW_DIR / name
        if not dest.exists() or dest.stat().st_size == 0:
            subprocess.run(["curl.exe", "-sSfL", "-o", str(dest), *args], check=True)


def _pivot(name):
    c = pd.DataFrame(json.loads((RAW_DIR / name).read_text(encoding="utf-8")))
    return c.pivot(index="patientId", columns="clinicalAttributeId", values="value")


def load():
    """Tumores primários com subtipo PAM50 LumA, LumB, Her2 ou Basal (o Normal-like, n = 36, fica fora)."""
    e = pd.DataFrame(json.loads((RAW_DIR / "expression.json").read_text(encoding="utf-8")))
    e = e[e["sampleId"].str.endswith("-01")]
    X = np.log2(e.pivot(index="patientId", columns="entrezGeneId", values="value").rename(columns=GENES)[FEATURES] + 1)
    clin = _pivot("clinical_patient.json")[["SUBTYPE", "AGE"]]
    ihc = _pivot("legacy_clinical_patient.json")[["ER_STATUS_BY_IHC", "PR_STATUS_BY_IHC", "IHC_HER2", "HER2_FISH_STATUS"]]
    df = X.join(clin, how="inner").join(ihc, how="left").dropna(subset=FEATURES + ["SUBTYPE"])
    df["subtype"] = df["SUBTYPE"].str.replace("BRCA_", "", regex=False)
    df = df[df["subtype"].isin(SUBTYPES)].copy()
    pos = lambda s: s.map({"Positive": True, "Negative": False})
    df["ER_ihc"], df["PR_ihc"] = pos(df["ER_STATUS_BY_IHC"]), pos(df["PR_STATUS_BY_IHC"])
    her2 = pos(df["IHC_HER2"])
    fish = pos(df["HER2_FISH_STATUS"])
    df["HER2_clin"] = her2.where(df["IHC_HER2"] != "Equivocal", fish)  # IHC equívoco resolvido pelo FISH
    # Classificação clínica substituta por receptores (sem Ki-67): HR+/HER2-, HER2+ e triplo negativo
    hr = df["ER_ihc"] | df["PR_ihc"]
    ok = df[["ER_ihc", "PR_ihc", "HER2_clin"]].notna().all(axis=1)
    df["ihc_group"] = np.where(~ok, None, np.where(df["HER2_clin"] == True, "HER2+",  # noqa: E712
                                                  np.where(hr == True, "HR+/HER2-", "Triple negative")))  # noqa: E712
    return df.reset_index().rename(columns={"index": "patientId"})


def standardize(df, features=FEATURES):
    return ((df[features] - df[features].mean()) / df[features].std()).to_numpy(float)


def match_subtypes(labels, y, k=K):
    from scipy.optimize import linear_sum_assignment
    C = np.array([[np.sum((labels == c) & (y == s)) for s in SUBTYPES] for c in range(k)])
    r, c = linear_sum_assignment(-C)
    return {int(a): SUBTYPES[b] for a, b in zip(r, c)}


def ordered(mat, mapping):
    inv = {v: k for k, v in mapping.items()}
    return np.vstack([mat[inv[s]] for s in SUBTYPES])
