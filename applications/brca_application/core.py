"""
Application: molecular subtypes of breast cancer (TCGA BRCA PanCancer Atlas) with IMFCM.

Variables: expression (RNA-seq, log2(RSEM + 1)) of the genes of the estrogen (ESR1, PGR), HER2 (ERBB2, GRB7)
and proliferation (MKI67) groups of the 21-gene score (Paik et al., 2004). Validation: PAM50 subtype and
receptor status by immunohistochemistry (pathology), which do not enter the clustering.
Reuses the methods of applications/thyroid_application/core.py by importing them, without changing them. The
IMFCM of this application is methods/IMFCM4.py (corrected prototype of Proposition 1), fitted by fit_imfcm below.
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
LEGACY = "brca_tcga"  # study with the receptor status by immunohistochemistry
GENES = {2099: "ESR1", 5241: "PGR", 2064: "ERBB2", 2886: "GRB7", 4288: "MKI67"}
FEATURES = list(GENES.values())
SUBTYPES = ["LumA", "LumB", "Her2", "Basal"]
K = 4

# Expected signature (sign relative to the mean): Perou et al. (2000), Sørlie et al. (2001), TCGA (2012).
EXPECTED = pd.DataFrame({
    "ESR1": [+1, +1, -1, -1], "PGR": [+1, 0, -1, -1], "ERBB2": [0, 0, +1, -1], "GRB7": [0, 0, +1, 0],
    "MKI67": [-1, +1, +1, +1],
}, index=SUBTYPES)

from methods import IMFCM4 as imfcm_mod  # noqa: E402  (the repository root is already in sys.path through T)


def imfcm_fit_once(X, centers, m):
    """Same loop as methods.IMFCM4.IMFCM4, also returning the prototypes and the weights."""
    f = imfcm_mod
    J = np.iinfo(np.int32).max
    P, A = f.initialize_prototypes(X, centers), f.initialize_weights(X, centers)
    U, Jbefore, count = None, J + 1.0, 0
    while abs(Jbefore - J) > 0.0001 and count < 100:
        count += 1
        D = f.update_distances(X, P, A, 1.0)
        U = f.update_membership(D, m)
        A = f.compute_aij(U)
        P = f.update_prototypes(X, U, A, m)
        Jbefore, J = J, f.update_criterion(U, D, m)
    memb = f.aggregate_matrix(U, np.ones((len(centers), X.shape[1])))
    return dict(J=float(J), U_list=U, memb=memb, labels=f.get_partition(memb), P=P, A=A, m=m)


def fit_imfcm(X, m, k=K, n_rep=T.N_REP, seed=T.SEED):
    """Best of n_rep initializations (lowest J), with the same draw of centers as T.fit_imfcm."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_rep):
        r = imfcm_fit_once(X, list(rng.choice(len(X), size=k, replace=False)), m)
        if best is None or r["J"] < best["J"]:
            best = r
    return best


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
    """Primary tumors with PAM50 subtype LumA, LumB, Her2 or Basal (the Normal-like subtype, n = 36, is left out)."""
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
    df["HER2_clin"] = her2.where(df["IHC_HER2"] != "Equivocal", fish)  # equivocal IHC resolved by FISH
    # Surrogate clinical classification by receptors (without Ki-67): HR+/HER2-, HER2+ and triple negative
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
