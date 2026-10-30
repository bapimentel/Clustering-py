"""PCA analysis, comparison of the algorithms (m=2, 200 initializations), IMFCM interpretation, coherence, memberships and sensitivity to m."""
import os, json, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import adjusted_rand_score as ari
import algorithms as algs
from metrics import ext_metrics, all_metrics, match
from ecg_data import load_ecg
from core import GRID, F, bestf, best_imfcm, derivs, indices, order_of, C as c
from config import RESULTS
X, y, P, mu, sd, Vt, s = load_ecg(); n, p = P.shape; M = 2.0; R = 200
lam = s**2 / n; evr = s**2 / (s**2).sum()
res={}
# ---- PCA analysis
corr=(Vt*np.sqrt(lam[:5])[:,None])          # correlation of each standardized sample with each PC
contrib=100*Vt**2                         # % contribution of each sample to each PC
dt=[]
for t in range(X.shape[1]):
    a,b=X[y==0,t],X[y==1,t]; spd=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)); dt.append(abs(a.mean()-b.mean())/spd)
dt=np.array(dt)
res['pca']=dict(evr=evr[:5].tolist(),evr_cum=float(evr[:5].sum()),corr=corr.tolist(),contrib=contrib.tolist(),d_time=dt.tolist(),
  rho_contrib_d=[float(spearmanr(contrib[j],dt)[0]) for j in range(5)],
  top_samples={'PC%d'%(j+1):np.argsort(-contrib[j])[:10].tolist() for j in range(5)},
  corr_sign={'PC%d'%(j+1):[int((corr[j]>0.5).sum()),int((corr[j]<-0.5).sum())] for j in range(5)})
# ---- competitor comparison (m=2, R=200)
comp={}
for k,f in F.items():
    b=bestf(f,P); e=ext_metrics(P,y,b[0],[0,1]); e['med_maxU']=float(np.median(b[0].max(1))); comp[k]=e
    if k=='IMFCM': bim=b
res['comparison']=comp
# ---- IMFCM interpretation
U=bim[0]; Uk,A=bim[3][0],bim[3][1]; pred=U.argmax(1); o=order_of(pred,y); I=indices(P,Uk,A)
T,J,B=I['T'],I['J'],I['B']
res['imfcm']=dict(A=A[o].tolist(),decomp=float(np.abs(T-(J+B)).max()/T.max()),R=float(B.sum()/T.sum()),
  CORj=(B.sum(0)/T.sum(0)).tolist(),CTRj=(B.sum(0)/B.sum()).tolist(),CORij=(B/T.sum(0))[o].tolist(),CTRij=(B/B.sum(1,keepdims=True))[o].tolist(),
  CE=(B/B.sum())[o].tolist(),Ti=(T.sum(1)/T.sum())[o].tolist(),Ji=(J.sum(1)/J.sum())[o].tolist(),Bi=(B.sum(1)/B.sum())[o].tolist(),
  proto_pc=I['Y'][o].tolist(),proto_time=(mu+sd*(I['Y'][o]@Vt)).tolist(),class_mean=[X[y==l].mean(0).tolist() for l in (0,1)],
  crosstab=np.array([[np.sum((pred==k)&(y==l)) for l in (0,1)] for k in o]).tolist())
# coherence
hom=np.array([[1/P[y==l,j].std(ddof=1) for j in range(p)] for l in (0,1)]); dpc=[]
for j in range(p):
    a,b=P[y==0,j],P[y==1,j]; spd=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)); dpc.append(abs(a.mean()-b.mean())/spd)
dpc=np.array(dpc); Ao=A[o]; Co=np.array(res['imfcm']['CTRij'])
res['coherence']=dict(hom=hom.tolist(),d_pc=dpc.tolist(),rho_A_hom=[float(spearmanr(Ao.ravel(),hom.ravel())[0])]+[float(spearmanr(Ao[i],hom[i])[0]) for i in range(2)],
  rho_CTR_d=[float(spearmanr(Co.ravel(),np.tile(dpc,2))[0])]+[float(spearmanr(Co[i],dpc)[0]) for i in range(2)])
# memberships
yh,_=match(y,U,[0,1]); disc=yh!=y; mx=U.max(1); mw=mannwhitneyu(mx[disc],mx[~disc],alternative='less')
mid=np.mean(I['Y'][o][:,0]); distb=np.abs(P[:,0]-mid); mw2=mannwhitneyu(distb[disc],distb[~disc],alternative='less')
res['memb']=dict(n_disc=int(disc.sum()),MI_to_normal=int(np.sum(disc&(y==0))),normal_to_MI=int(np.sum(disc&(y==1))),
  med_conc=float(np.median(mx[~disc])),med_disc=float(np.median(mx[disc])),mw_p=float(mw.pvalue),auc=float(1-mw.statistic/(disc.sum()*(~disc).sum())),
  med_dist_conc=float(np.median(distb[~disc])),med_dist_disc=float(np.median(distb[disc])),mw2_p=float(mw2.pvalue),maxu=mx.tolist(),disc=disc.tolist(),pred_matched=yh.tolist())
res['scores']=P[:,:2].tolist(); res['y']=y.tolist()
# sensitivity to m
sens={}
for m in [1.5,1.7,2.2,2.5,2.7,3.0]:
    b2=bestf(algs.imfcm,P,m=m,R=50); p2=b2[0].argmax(1); o2=order_of(p2,y); I2=indices(P,b2[3][0],b2[3][1],m=m)
    C2=(I2['B']/I2['B'].sum(1,keepdims=True))[o2]
    sens['%.1f'%m]=dict(ARI=float(ari(y,p2)),maxA=float(b2[3][1].max()),med_maxU=float(np.median(b2[0].max(1))),
                        rhoA=float(spearmanr(b2[3][1][o2].ravel(),Ao.ravel())[0]),rhoCTR=float(spearmanr(C2.ravel(),Co.ravel())[0]))
res['sens']=sens
json.dump(res,open(os.path.join(RESULTS,'analysis.json'),'w'))
print('evr',np.round(evr[:5],3),'cum',round(evr[:5].sum(),3)); print('rho contrib vs d(t):',np.round(res['pca']['rho_contrib_d'],2)); print('corr sign counts',res['pca']['corr_sign'])
for k,e in comp.items(): print('%-6s ARI=%.3f NMI=%.3f OA=%.3f AA=%.3f kappa=%.3f Dice=%.3f Jac=%.3f MAE=%.3f FR=%.3f'%(k,e['ARI'],e['NMI'],e['OA'],e['AA'],e['kappa'],e['Dice'],e['Jaccard'],e['MAE'],e['FR']))
im=res['imfcm']; print('decomp',im['decomp'],'R',round(im['R'],3),'crosstab',im['crosstab'])
print('A',np.round(im['A'],3)); print('CTRij',np.round(im['CTRij'],3)); print('CORij',np.round(im['CORij'],3)); print('CORj',np.round(im['CORj'],3),'CTRj',np.round(im['CTRj'],3))
print('Ti',np.round(im['Ti'],3),'Ji',np.round(im['Ji'],3),'Bi',np.round(im['Bi'],3))
print('coh',{k:np.round(v,2).tolist() for k,v in res['coherence'].items()})
mb=res['memb']; print('memb',{k:(round(v,4) if isinstance(v,float) else v) for k,v in mb.items() if k not in ('maxu','disc','pred_matched')})
print('sens',{k:{a:round(b,3) for a,b in v.items()} for k,v in sens.items()})
