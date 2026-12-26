"""Kinematic increment test on the source solver's local geometry. No native field is inferred."""
import numpy as np,pandas as pd
from scipy.linalg import qr,svd
from scipy import sparse
from analysis import Grid,sdf,h,data,results
def active(s,r):
    W=s.W
    ok=np.ones_like(W);ok[W]=s.ix
    rows=np.full(W.shape,-1);rows[W]=np.where(s.ix,s.ix.cumsum()-1,-1)
    y,x=(np.indices(W.shape)-31.5)*h
    lo=[];hi=[];alpha=[];comp=[]
    for k in (0,1):
        p,q=np.where(ok&np.roll(ok,-1,axis=1-k)&((x if k==0 else y)<.98))
        a=x[p,q]+(1-k)*h/2;b=y[p,q]+k*h/2
        mid=sdf(a,b,r)
        t=h*np.linspace(-.5,.5,33)
        phi=sdf(a[:,None]+k*t,b[:,None]+(1-k)*t,r)
        f,g=phi[:,:-1],phi[:,1:]
        u,v=f<=0,g<=0
        w=np.divide(f,f-g,out=np.zeros_like(f),where=u!=v)
        af=1-np.where(u==v,u,np.where(u,w,1-w)).mean(1)
        take=(mid>1e-12)&(af>=.02)
        j=(64*p+q)[take]
        lo.extend(j);hi.extend(j+1+63*k);comp.extend([k]*len(j));alpha.extend(af[take])
    l,m,alpha,k=map(np.asarray,(lo,hi,alpha,comp))
    ends=np.r_[l,m];cols=np.tile(np.arange(len(l)),2)
    D=sparse.csr_matrix((np.r_[alpha,-alpha],(ends,cols)),shape=(W.size,len(l)))
    D=D[np.unique(ends)]
    row=rows.ravel()[ends];t=row>=0
    H=sparse.csr_matrix((np.full(sum(t),.5),(row[t]+np.tile(k,2)[t]*sum(s.ix),cols[t])),shape=(2*sum(s.ix),len(l)))
    stat=sparse.csr_matrix((alpha[k==0],(l[k==0]%64, np.where(k==0)[0])),shape=(63,len(l)))
    assert (np.bincount(k)==len(k)//2).all()
    return D,H,stat,alpha
def rank(w):
    assert not np.any((abs(w)>1e-11)&(abs(w)<1e-9))
    return sum(abs(w)>1.e-10)
def spaces(r,s):
    D,H,F,alpha=active(s,r)
    q,R,_=qr(D.toarray().T,pivoting=True)
    N=q[:,rank(R.diagonal()):]
    X=H@N
    A=s.obs['Q'][:,s.ix]/h
    P=A@X[:s.ix.sum()]
    _,w,v=svd(P,full_matrices=True)
    t=rank(w)
    assert abs(F@N).max()<1e-11
    n=N@v[t:].T
    assert abs(D@n).max()<1e-11 and abs(P@v[t:].T).max()<1.e-11
    c=np.tile(s.c[s.ix],2)
    d=dict(r=r,faces=len(alpha),weight=sum(alpha)/2,nullity=N.shape[1],added_Q=t,station_max=abs(F@N).max(),balance_max=abs(D@N).max())
    U={}
    for label,Z in [('bal',N),('both',n)]:
        M=(H@Z)[c]
        u,w,v=svd(M,full_matrices=False)
        k=rank(w)
        U[label]=u[:,:k]
        d['rank_'+label]=k
        d['minsv_'+label]=w[k-1]
        # Lift each independent corner direction to explicit admissible face velocities.
        Y=Z@(v[:k].T/w[:k])
        e=max(abs(D@Y).max(),abs((H@Y)[c]-U[label]).max(),abs(F@Y).max())
        if label=='both':e=max(e,abs(A@(H@Y)[:s.ix.sum()]).max())
        d['witness_'+label]=e
        assert e<1.e-8
    d['lost']=d['rank_bal']-d['rank_both']
    print(d,flush=True)
    return d,U
def main():
    a=np.load(data/'means.npz')
    rows=[];geom=[]
    for r,f in pd.read_csv(data/'design.csv',float_precision='round_trip').groupby('r'):
        s=Grid(r)
        d,U=spaces(r,s);geom.append(d)
        for t in f.itertuples():
            j=int(t.region.startswith('rear'))
            b=a['a%d'%t.i][j][:2,s.c].ravel()
            scale=1e4*h*h*(900 if t.i<210 else 1)/t.N
            var=max(0,1e4*t.ss/t.N-scale*b@b)
            scores={k:np.sqrt(var+scale*np.linalg.norm(b-u@(u.T@b))**2) for k,u in U.items()}
            gain=scores['both']-scores['bal']
            assert gain>=-1e-8
            rows.append(dict(r=r,i=t.i,g=t.S,Re=t.Re,site=['front','rear'][j],**scores,gain=gain))
    pd.DataFrame(geom).to_csv(results/'native_geometry.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(results/'native_limits.csv',index=False)
    print(df.groupby(['r','site'])[['bal','both','gain']].median())
if __name__=='__main__':main()
