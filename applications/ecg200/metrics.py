"""Metrics: Hungarian matching, partition/segmentation metrics, extended external and internal metrics (incl. FR)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy import ndimage as ndi
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, cohen_kappa_score
def match(y, U, labels):
    """y: true labels (values in labels); U: n x c memberships. Returns predicted labels and matched soft map (n x K)."""
    pred=U.argmax(1); c=U.shape[1]; K=len(labels)
    C=np.array([[np.sum((pred==k)&(y==l)) for l in labels] for k in range(c)])
    r,cc=linear_sum_assignment(-C)
    mp={k:labels[j] for k,j in zip(r,cc)}
    yh=np.array([mp.get(k,-1) for k in pred])
    Us=np.zeros((len(y),K))
    for k,j in zip(r,cc): Us[:,j]=U[:,k]
    return yh,Us
def hd95(A,B):
    if A.sum()==0 or B.sum()==0: return np.nan
    bA=A ^ ndi.binary_erosion(A); bB=B ^ ndi.binary_erosion(B)
    dB=ndi.distance_transform_edt(~bB); dA=ndi.distance_transform_edt(~bA)
    return float(max(np.percentile(dB[bA],95),np.percentile(dA[bB],95)))
def all_metrics(y, U, labels, grid=None, mask=None, fg_label=None, beta2=0.3):
    """grid: image shape; mask: bool image of evaluated pixels (y and U ordered as mask[mask])"""
    labels=list(labels); yh,Us=match(y,U,labels)
    out=dict(ARI=float(adjusted_rand_score(y,U.argmax(1))), NMI=float(normalized_mutual_info_score(y,U.argmax(1))),
             OA=float(np.mean(yh==y)), kappa=float(cohen_kappa_score(y,yh)))
    rec=[];dice=[];jac=[];mae=[]
    for j,l in enumerate(labels):
        t=(y==l); p=(yh==l); tp=np.sum(t&p)
        rec.append(tp/max(t.sum(),1)); dice.append(2*tp/max(t.sum()+p.sum(),1)); jac.append(tp/max(np.sum(t|p),1))
        mae.append(np.mean(np.abs(Us[:,j]-t)))
    out.update(AA=float(np.mean(rec)), Dice=float(np.mean(dice)), Jaccard=float(np.mean(jac)), MAE=float(np.mean(mae)))
    if fg_label is not None:
        j=labels.index(fg_label); t=(y==fg_label); p=(yh==fg_label); tp=np.sum(t&p)
        P=tp/max(p.sum(),1); R=tp/max(t.sum(),1)
        out['Fbeta']=float((1+beta2)*P*R/max(beta2*P+R,1e-12)); out['IoU_fg']=float(tp/max(np.sum(t|p),1))
    if grid is not None:
        hs=[]
        for l in (labels if fg_label is None else [fg_label]):
            A=np.zeros(grid,bool); B=np.zeros(grid,bool); A[mask]=(yh==l); B[mask]=(y==l); hs.append(hd95(A,B))
        out['HD95']=float(np.nanmean(hs)) if not all(np.isnan(hs)) else np.nan
        out['HD95_nan']=int(np.sum(np.isnan(hs)))
    return out


import numpy as np
from sklearn import metrics as skm
from sklearn.metrics.cluster import contingency_matrix
def fuzzy_rand(U, y, K):
    """FR of the paper: E = 1 - (1/c) sum (delta_k - delta_k')^2; reference Q = one-hot labels.

    For a pair of objects, |E_U - E_Q| = |d_Q/K - d_U/c|, with d_U = ||u_a - u_b||^2 and d_Q = 0
    (same class) or 2 (different classes). The n x n matrices are never built: the sums of d_U over
    all pairs and over the pairs of each class come from centered sums of squares, in O(n c), and
    only the pairs of different classes that may have d_U/c > 2/K get an exact correction.
    """
    U = np.asarray(U, dtype=float); y = np.asarray(y).reshape(-1)
    n, c = U.shape
    pairs = n * (n - 1) / 2.0
    sum_all = n * np.sum((U - U.mean(0)) ** 2)            # sum of d_U over all pairs
    sum_same, pairs_same = 0.0, 0.0
    for k in np.unique(y):
        Uk = U[y == k]; nk = len(Uk)
        if nk > 1:
            sum_same += nk * np.sum((Uk - Uk.mean(0)) ** 2)   # sum of d_U over the pairs of class k
        pairs_same += nk * (nk - 1) / 2.0
    # same class: d_U/c; different classes: |2/K - d_U/c| = (2/K - d_U/c) + 2 max(d_U/c - 2/K, 0)
    total = (2.0 * sum_same - sum_all) / c + 2.0 * (pairs - pairs_same) / K
    total += 2.0 * _fr_excess(U, y, c, K)
    return float(1 - total / pairs)


def _fr_excess(U, y, c, K):
    """Sum over the pairs of different classes of max(d_U/c - 2/K, 0), in row blocks.

    With non-negative memberships d_U <= ||u_a||^2 + ||u_b||^2, so only pairs with an object whose
    squared norm exceeds c/K can contribute; other matrices check every pair."""
    n = U.shape[0]
    sq = np.einsum('ij,ij->i', U, U)
    rows = np.flatnonzero(sq > c / K + 1e-9) if np.all(U >= -1e-12) else np.arange(n)
    if rows.size == 0:
        return 0.0
    in_rows = np.zeros(n, dtype=bool); in_rows[rows] = True
    idx = np.arange(n); step = max(1, min(1024, 4_000_000 // max(n, 1))); excess = 0.0
    for s in range(0, rows.size, step):
        a = rows[s:s + step]
        d = (sq[a, None] + sq[None, :] - 2.0 * (U[a] @ U.T)) / c - 2.0 / K
        once = (y[a, None] != y[None, :]) & (~in_rows[None, :] | (idx[None, :] > a[:, None]))
        excess += np.maximum(d, 0.0)[once].sum()
    return excess
def ext_metrics(X, y, U, labels, J_extra=None):
    out=all_metrics(y,U,labels); p=U.argmax(1)
    out['AMI']=float(skm.adjusted_mutual_info_score(y,p)); out['FMI']=float(skm.fowlkes_mallows_score(y,p))
    h,c_,v=skm.homogeneity_completeness_v_measure(y,p); out.update(homog=float(h),compl=float(c_),Vmeas=float(v))
    cm=contingency_matrix(y,p); out['purity']=float(cm.max(0).sum()/cm.sum())
    out['FR']=fuzzy_rand(U,np.array([labels.index(v) for v in y]),len(labels))
    # internal (label-free)
    out['silhouette']=float(skm.silhouette_score(X,p)) if len(np.unique(p))>1 else np.nan
    n,c=U.shape; out['PC']=float((U**2).sum()/n); out['PE']=float(-(U*np.log(np.maximum(U,1e-12))).sum()/n)
    V=(U**2).T@X/(U**2).sum(0)[:,None]; d=((X[:,None]-V[None])**2).sum(2)
    sep=min(((V[i]-V[j])**2).sum() for i in range(c) for j in range(c) if i!=j)
    out['XB']=float(((U**2)*d).sum()/(n*max(sep,1e-12)))
    return out
