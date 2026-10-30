import numpy as np
EPS=1e-12
def _memb(D,m):
    Dm=np.maximum(D,EPS)**(-1/(m-1)); return Dm/Dm.sum(1,keepdims=True)
def fcm(X,V,m=2.0,T=150,tol=1e-6):
    Jo=np.inf
    for t in range(T):
        D=((X[:,None,:]-V[None])**2).sum(2); U=_memb(D,m); Um=U**m
        V=(Um.T@X)/Um.sum(0)[:,None]; J=(Um*D).sum()
        if abs(Jo-J)<tol*J: break
        Jo=J
    return U,V,J
def fcm_adapt(X,V,m=2.0,T=150,tol=1e-6,per_cluster=True):
    n,p=X.shape; c=V.shape[0]; lam=np.ones((c,p)); Jo=np.inf
    D=((X[:,None,:]-V[None])**2); U=_memb((D*lam[None]).sum(2),m)
    for t in range(T):
        Um=U**m; V=(Um.T@X)/Um.sum(0)[:,None]
        D=((X[:,None,:]-V[None])**2)
        S=np.einsum('ki,kij->ij',Um,D)+EPS
        if per_cluster: lam=np.exp(np.log(S).mean(1,keepdims=True))/S
        else:
            s=S.sum(0); lam=np.tile(np.exp(np.log(s).mean())/s,(c,1))
        Dl=(D*lam[None]).sum(2); U=_memb(Dl,m); J=((U**m)*Dl).sum()
        if abs(Jo-J)<tol*J: break
        Jo=J
    return U,V,J
def gk(X,V,m=2.0,T=150,tol=1e-6,reg=1e-6):
    n,p=X.shape; c=V.shape[0]; Jo=np.inf
    D=((X[:,None,:]-V[None])**2).sum(2); U=_memb(D,m)
    for t in range(T):
        Um=U**m; V=(Um.T@X)/Um.sum(0)[:,None]
        Dk=np.empty((n,c))
        for i in range(c):
            R=X-V[i]; F=(Um[:,i,None]*R).T@R/Um[:,i].sum()+reg*np.eye(p)
            A=np.linalg.det(F)**(1/p)*np.linalg.inv(F); Dk[:,i]=np.einsum('kj,jl,kl->k',R,A,R)
        U=_memb(Dk,m); J=((U**m)*Dk).sum()
        if abs(Jo-J)<tol*J: break
        Jo=J
    return U,V,J
def mfcm(X,V,m=2.0,T=150,tol=1e-6):
    Jo=np.inf
    for t in range(T):
        d=(X[:,None,:]-V[None])**2
        Dm=np.maximum(d,EPS)**(-1/(m-1)); U=Dm/Dm.sum(axis=(1,2),keepdims=True)
        Um=U**m; V=(Um*X[:,None,:]).sum(0)/Um.sum(0); J=(Um*d).sum()
        if abs(Jo-J)<tol*J: break
        Jo=J
    return U.sum(2),V,J,U
def imfcm(X,V,m=2.0,T=150,tol=1e-6):
    n,p=X.shape; c=V.shape[0]; beta=1/(m-1); q=2/(p-1); A=np.ones((c,p))
    def memb(V,A):
        d=(X[:,None,:]-V[None])**2
        E=np.exp(1-A[:,:,None]/A[:,None,:])
        D=d+np.einsum('kil,ijl->kij',d,E)
        Dm=np.maximum(D,EPS)**(-beta)
        return Dm/Dm.sum(axis=(1,2),keepdims=True), D
    U,D=memb(V,A); Jo=np.inf
    for t in range(T):
        Um=U**m; E=np.exp(1-A[:,:,None]/A[:,None,:])
        W=Um+np.einsum('kis,isj->kij',Um,E)
        V=(W*X[:,None,:]).sum(0)/W.sum(0)
        U,D=memb(V,A); Uq=U**q; A=Uq.sum(0)/Uq.sum(axis=(0,2))[:,None]
        U,D=memb(V,A); J=(U**m*D).sum()
        if abs(Jo-J)<tol*J: break
        Jo=J
    return U.sum(2),V,J,(U,A,D)
