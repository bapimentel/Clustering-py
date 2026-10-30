"""Figures of the application section (vector PDF at final size, PNG previews)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
from ecg_data import load_ecg
from config import RESULTS, FIGURES
S1=json.load(open(os.path.join(RESULTS,'analysis.json'))); S2=json.load(open(os.path.join(RESULTS,'bootstrap_summary.json'))); S3=json.load(open(os.path.join(RESULTS,'m_grid.json')))
X,y,P,mu,sd,Vt,s=load_ecg(); T=np.arange(1,97)
plt.rcParams.update({'font.family':'serif','font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7})
cMI,cN,cG='#B03A2E','#1F618D','#6E6E6E'
corr=np.array(S1['pca']['corr']); con=np.array(S1['pca']['contrib']); dt=np.array(S1['pca']['d_time']); evr=S1['pca']['evr']
# ---------- Figure 1: PCA
fig,ax=plt.subplots(1,3,figsize=(7.16,2.55))
a=ax[0]; th=np.linspace(0,2*np.pi,200); a.plot(np.cos(th),np.sin(th),color=cG,lw=0.6); a.axhline(0,color=cG,lw=0.4); a.axvline(0,color=cG,lw=0.4)
a.plot(corr[0],corr[1],color=cG,lw=0.6,alpha=0.7)
disc=dt>0.8
a.scatter(corr[0][~disc],corr[1][~disc],s=7,color=cG,zorder=3,label=r'$|d|\leq 0.8$')
a.scatter(corr[0][disc],corr[1][disc],s=9,color=cMI,zorder=3,label=r'$|d|>0.8$')
for t in [1,10,20,29,32,42,50,60,70,80,90,96]:
    i=t-1; a.annotate('',xy=(corr[0][i],corr[1][i]),xytext=(0,0),arrowprops=dict(arrowstyle='->',lw=0.5,color='k',alpha=0.6))
    a.text(corr[0][i]*1.12,corr[1][i]*1.12,r'%d'%t,fontsize=6,ha='center',va='center')
a.set_xlim(-1.15,1.15); a.set_ylim(-1.15,1.15); a.set_aspect('equal')
a.set_xlabel('correlation with PC1 (%.1f%%)'%(100*evr[0])); a.set_ylabel('correlation with PC2 (%.1f%%)'%(100*evr[1]))
a.set_title(r'(a) Samples $\tau$ in the PC1-PC2 plane'); a.legend(loc='lower left',frameon=False,handletextpad=0.2)
a=ax[1]
a.bar(T,con[0],width=0.9,color=cN,label='PC1'); a.bar(T,-con[1],width=0.9,color=cMI,alpha=0.8,label='PC2 (plotted downwards)')
a.axhline(0,color='k',lw=0.4); a.set_xlabel(r'sample $\tau$'); a.set_ylabel('contribution to the component (%)')
yt=a.get_yticks(); a.set_yticks(yt); a.set_yticklabels(['%g'%abs(v) for v in yt])
a2=a.twinx(); a2.plot(T,dt,color='k',lw=0.9,label="$|d|$ between classes"); a2.set_ylabel("$|d|$ (Cohen)"); a2.set_ylim(-1.8,1.8); a2.set_yticks([0,0.5,1.0,1.5])
h1,l1=a.get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); a.legend(h1+h2,l1+l2,loc='lower right',frameon=False)
a.set_title('(b) Contributions of the samples')
a=ax[2]; Ps=np.array(S1['scores']); yy=np.array(S1['y']); yh=np.array(S1['memb']['pred_matched']); dsc=np.array(S1['memb']['disc'])
for l,mk,lab in [(0,'o','MI'),(1,'^','normal')]:
    for cl,col in [(0,cMI),(1,cN)]:
        sel=(yy==l)&(yh==cl)
        a.scatter(Ps[sel,0],Ps[sel,1],s=9,marker=mk,facecolors=col if l==cl else 'none',edgecolors=col,linewidths=0.6,alpha=0.85)
pr=np.array(S1['imfcm']['proto_pc'])
a.scatter(pr[:,0],pr[:,1],marker='*',s=90,c=[cMI,cN],edgecolors='k',linewidths=0.6,zorder=5)
from matplotlib.lines import Line2D
hs=[Line2D([],[],marker='o',ls='',color='k',mfc='k',ms=3.5,label='MI beat'),Line2D([],[],marker='^',ls='',color='k',mfc='k',ms=3.5,label='normal beat'),
    Line2D([],[],marker='s',ls='',color=cMI,ms=3.5,label='MI cluster'),Line2D([],[],marker='s',ls='',color=cN,ms=3.5,label='normal cluster'),
    Line2D([],[],marker='o',ls='',color='k',mfc='none',ms=3.5,label='misassigned'),Line2D([],[],marker='*',ls='',color='k',ms=6,label='prototype')]
a.set_ylim(-16.5,11.5); a.legend(handles=hs,loc='upper center',frameon=False,ncol=2,handletextpad=0.1,labelspacing=0.2,columnspacing=0.6,fontsize=6)
a.set_xlabel('PC1 score'); a.set_ylabel('PC2 score'); a.set_title('(c) Beats and clusters')
plt.tight_layout(pad=0.3,w_pad=0.6); plt.savefig(os.path.join(FIGURES,'fig_ecg200_pca.pdf')); plt.savefig(os.path.join(FIGURES,'fig_ecg200_pca.png'),dpi=200); plt.close()
# ---------- Figure 2: interpretation
fig,ax=plt.subplots(1,3,figsize=(7.16,2.4)); x=np.arange(5); w=0.38
A=np.array(S1['imfcm']['A']); lo,hi=np.array(S2['A_ci'][0]),np.array(S2['A_ci'][1])
a=ax[0]
for i,(col,lab) in enumerate([(cMI,'MI cluster'),(cN,'normal cluster')]):
    a.bar(x+(i-0.5)*w,A[i],w,color=col,alpha=0.85,label=lab,yerr=[A[i]-lo[i],hi[i]-A[i]],capsize=1.5,error_kw=dict(lw=0.6))
a.axhline(0.2,color=cG,ls=':',lw=0.8); a.set_ylim(0.14,0.24); a.set_xticks(x,['PC%d'%(j+1) for j in range(5)])
a.set_ylabel(r'$a_{ij}$ (95% bootstrap CI)'); a.legend(frameon=False,loc='upper left'); a.set_title(r'(a) Feature weights ($1/p$ dotted)')
C=np.array(S1['imfcm']['CTRij']); lo,hi=np.array(S2['CTR_ci'][0]),np.array(S2['CTR_ci'][1]); dpc=S1['coherence']['d_pc']
a=ax[1]
for i,(col,lab) in enumerate([(cMI,'MI cluster'),(cN,'normal cluster')]):
    a.bar(x+(i-0.5)*w,C[i],w,color=col,alpha=0.85,label=lab,yerr=[C[i]-lo[i],hi[i]-C[i]],capsize=1.5,error_kw=dict(lw=0.6))
a.set_xticks(x,['PC%d'%(j+1) for j in range(5)]); a.set_ylabel(r'$\mathrm{CTR}(i,j)$ (95% bootstrap CI)')
a2=a.twinx(); a2.plot(x,dpc,'D',color='k',ms=3.5,label="$|d|$ between classes"); a2.set_ylim(0,1.25); a2.set_ylabel('$|d|$ (Cohen)')
h1,l1=a.get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); a.legend(h1+h2,l1+l2,frameon=False,loc='center right')
a.set_title('(b) Contributions and effect sizes')
a=ax[2]; cm=S1['imfcm']['class_mean']; pt=S1['imfcm']['proto_time']
a.fill_between(T,0,dt,color=cG,alpha=0.18,transform=a.get_xaxis_transform() if False else a.transData)
a2=a.twinx(); a2.fill_between(T,0,dt,color=cG,alpha=0.2); a2.set_ylim(0,3); a2.set_ylabel('$|d|$ (Cohen), shaded')
a.cla()
a.plot(T,cm[0],color=cMI,lw=0.8,alpha=0.8,label='class mean, MI'); a.plot(T,cm[1],color=cN,lw=0.8,alpha=0.8,label='class mean, normal')
a.plot(T,pt[0],color=cMI,lw=1.6,ls='--',label='prototype, MI cluster'); a.plot(T,pt[1],color=cN,lw=1.6,ls='--',label='prototype, normal cluster')
a.set_zorder(a2.get_zorder()+1); a.patch.set_visible(False)
a.set_xlabel(r'sample $\tau$'); a.set_ylabel('amplitude'); a.legend(frameon=False,loc='lower right',fontsize=6); a.set_title('(c) Prototypes in the time domain')
plt.tight_layout(pad=0.3,w_pad=0.6); plt.savefig(os.path.join(FIGURES,'fig_ecg200_interpretation.pdf')); plt.savefig(os.path.join(FIGURES,'fig_ecg200_interpretation.png'),dpi=200); plt.close()
# ---------- Figure 3: m and memberships
fig,ax=plt.subplots(1,3,figsize=(7.16,2.3)); G=[float(k) for k in S3['grid']]
a=ax[0]; a.plot(G,S3['Jbar'],'-o',color=cG,ms=2.5,lw=0.9,label=r'$\bar J$'); a.set_xlabel('fuzzifier $m$'); a.set_ylabel(r'$\bar J$ (30 bootstrap resamples)')
a2=a.twinx(); a2.plot(G,S3['D3'],'--^',color=cMI,ms=2.5,lw=0.9,label=r'$d^3\bar J/dm^3$'); a2.set_ylabel('third derivative')
a.axvline(S3['sel'][2],color=cMI,ls=':',lw=0.9); a.text(S3['sel'][2]+0.08,1350,r'$\hat m^{(3)}=%.1f$'%S3['sel'][2],color=cMI,fontsize=6.5,bbox=dict(fc='white',ec='none',pad=0.5))
h1,l1=a.get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); a.legend(h1+h2,l1+l2,frameon=False,loc='upper right'); a.set_title('(a) Third-order rule')
a=ax[1]; g=S3['grid']
a.plot(G,[g[k]['ARI'] for k in g],'-o',color=cN,ms=2.5,lw=0.9,label='ARI'); a.set_xlabel('fuzzifier $m$'); a.set_ylabel('ARI')
a2=a.twinx(); a2.plot(G,[g[k]['maxA'] for k in g],'--s',color=cG,ms=2.5,lw=0.9,label=r'largest weight'); a2.set_ylabel(r'$\max_{i,j} a_{ij}$')
h1,l1=a.get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); a.legend(h1+h2,l1+l2,frameon=False,loc='center right'); a.set_title('(b) Sensitivity of IMFCM to $m$')
a=ax[2]; mx=np.array(S1['memb']['maxu']); dsc=np.array(S1['memb']['disc'])
bp=a.boxplot([mx[~dsc],mx[dsc]],widths=0.5,patch_artist=True,tick_labels=['concordant\n(n=%d)'%(~dsc).sum(),'discordant\n(n=%d)'%dsc.sum()],flierprops=dict(ms=2))
for b_,col in zip(bp['boxes'],[cN,cMI]): b_.set_facecolor(col); b_.set_alpha(0.45)
for md in bp['medians']: md.set_color('k')
a.set_ylabel(r'largest membership $\max_i \delta_{ki}$'); a.set_title('(c) Membership degrees')
plt.tight_layout(pad=0.3,w_pad=1.4); plt.savefig(os.path.join(FIGURES,'fig_ecg200_m_memberships.pdf')); plt.savefig(os.path.join(FIGURES,'fig_ecg200_m_memberships.png'),dpi=200); plt.close()
print('ok')
