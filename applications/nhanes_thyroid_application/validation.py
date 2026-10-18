"""Validação externa: grupos definidos por variáveis que não entram no agrupamento."""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr
from sklearn.metrics import roc_auc_score

import core as C

# Grupos externos e a assinatura esperada pela literatura (sinal do desvio em relação à média; 0 = sem
# expectativa). Levotiroxina: T4 livre e total altos, T3 livre e total baixos (Peterson et al., 2016).
# Estrogênio: TBG alta, T4 e T3 totais altos e T4 livre mais baixo (Arafah, 2001).
# Anti-TPO positivo sem tratamento: TSH mais alto e T4 livre mais baixo (Hollowell et al., 2002).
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
    """Por cluster e grupo: % no cluster, odds ratio (Fisher) e AUC da pertinência ao cluster."""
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
    """Cada grupo externo é associado ao cluster em que está mais concentrado (maior OR)."""
    return {g: int(sub.loc[sub["OR"].idxmax(), "cluster"]) for g, sub in enr.groupby("group")}


def group_profiles(Xdf, df):
    G = group_masks(df)
    return pd.DataFrame({g: Xdf[G[g].to_numpy()].mean() for g in G}).T[C.FEATURES]


def signature_agreement(profile):
    mask = EXPECTED.to_numpy() != 0
    return float((np.sign(profile.loc[EXPECTED.index].to_numpy())[mask] == EXPECTED.to_numpy()[mask]).mean())


def group_statistics(Xdf, df):
    """|d de Cohen| do grupo contra os demais e 1/DP dentro do grupo."""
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
