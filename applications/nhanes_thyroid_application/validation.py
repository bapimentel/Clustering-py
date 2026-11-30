"""External validation: groups defined by variables that do not enter the clustering."""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr
from sklearn.metrics import roc_auc_score

import core as C

# External groups and the signature expected from the literature (sign of the deviation from the mean;
# 0 = no expectation). Levothyroxine: high free and total T4, low free and total T3 (Peterson et al., 2016).
# Estrogen: high TBG, high total T4 and T3 and lower free T4 (Arafah, 2001).
# Untreated positive anti-TPO: higher TSH and lower free T4 (Hollowell et al., 2002).
GROUPS = {
    "Levothyroxine": lambda d: d["thyroid_hormone"],
    "Estrogen": lambda d: d["estrogen"] & ~d["thyroid_hormone"],
    "TPOAb+ untreated": lambda d: d["tpo_positive"] & ~d["thyroid_hormone"] & ~d["antithyroid"],
}
EXPECTED = pd.DataFrame({
    "TSH": [0, 0, +1], "FT4": [+1, -1, -1], "TT4": [+1, +1, 0], "FT3": [-1, 0, 0], "TT3": [-1, +1, 0],
}, index=list(GROUPS))


def group_masks(df):
    return pd.DataFrame({g: f(df).to_numpy(bool) for g, f in GROUPS.items()})


def enrichment(labels, memb, df, k):
    """Per cluster and group: % in the cluster, odds ratio (Fisher) and AUC of the membership to the cluster."""
    G = group_masks(df)
    rows = []
    for c in range(k):
        inc = labels == c
        for g in G:
            y = G[g].to_numpy()
            tab = [[(inc & y).sum(), (inc & ~y).sum()], [(~inc & y).sum(), (~inc & ~y).sum()]]
            or_, p = fisher_exact(tab)
            rows.append({"cluster": c, "group": g, "n_cluster": int(inc.sum()), "pct_in_cluster": 100 * y[inc].mean(),
                         "pct_overall": 100 * y.mean(), "OR": or_, "p": p, "AUC_membership": roc_auc_score(y, memb[:, c])})
    return pd.DataFrame(rows)


def match_groups(enr):
    """Each external group is matched to the cluster in which it is most concentrated (largest OR)."""
    return {g: int(sub.loc[sub["OR"].idxmax(), "cluster"]) for g, sub in enr.groupby("group")}


def group_profiles(Xdf, df):
    G = group_masks(df)
    return pd.DataFrame({g: Xdf[G[g].to_numpy()].mean() for g in G}).T[C.FEATURES]


def signature_agreement(profile):
    mask = EXPECTED.to_numpy() != 0
    return float((np.sign(profile.loc[EXPECTED.index].to_numpy())[mask] == EXPECTED.to_numpy()[mask]).mean())


def group_statistics(Xdf, df):
    """|Cohen's d| of each group against the others and 1/SD within the group."""
    G = group_masks(df)
    d, homog = {}, {}
    for g in G:
        a, b = Xdf[G[g].to_numpy()], Xdf[~G[g].to_numpy()]
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        d[g] = ((a.mean() - b.mean()) / pooled).abs()
        homog[g] = 1 / a.std()
    return pd.DataFrame(d).T[C.FEATURES], pd.DataFrame(homog).T[C.FEATURES]


def rank_agreement(A, B):
    rows = {i: spearmanr(A.loc[i], B.loc[i]).statistic for i in A.index}
    rows["All cells"] = spearmanr(A.to_numpy().ravel(), B.to_numpy().ravel()).statistic
    return pd.Series(rows)
