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
    """FR of the paper: E = 1 - (1/c) sum (delta_k - delta_k')^2; reference Q = one-hot labels."""
    n=len(y); Q=np.eye(K)[y]; c=U.shape[1]
    def E(M,cc):
        sq=(M**2).sum(1); D=(sq[:,None]+sq[None,:]-2*M@M.T)/cc
        return 1-D
    EP=E(U,c); EQ=E(Q,K); iu=np.triu_indices(n,1)
    return float(1-np.abs(EP[iu]-EQ[iu]).mean())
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
