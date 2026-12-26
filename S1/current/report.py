"""Balanced starts, reference-free increments and reference-assisted scores.
Run from the S1 directory. No training. See REPORT_PLAN.md."""
import numpy as np, pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.linalg import qr,svd
from analysis import Grid,sdf,h,data,results
from native import active,rank
from transport import Mesh

class Lift:
    """Outer faces are free ONLY in the construction of the start."""
    def __init__(self,s,r):
        self.s=s
        a=pd.read_csv('archive/native_counts.csv').set_index('rho').loc[r]
        p,q=np.indices((64,65))
        x=(q-32)*h
        y=(p-31.5)*h
        z=sdf(x[...,None],y[...,None]+np.linspace(-.5,.5,33)*h,r)
        u,v=z[:,:,:-1],z[:,:,1:]
        cut=(u>0)!=(v>0)
        af=np.where(cut,np.divide(np.maximum(u,v),abs(v-u),out=np.zeros_like(u),where=cut),u>0).mean(2)
        af[(af<.02)|(z[:,:,16]<=1e-12)]=0
        assert (af>0).sum()==a.open and abs(af.sum()-a.aperture_sum)<1e-10
        wet=s.W
        n=wet.sum()
        cells=np.arange(wet.size).reshape(wet.shape)
        ids=np.full(wet.size,-1)
        ids[wet.ravel()]=np.arange(n)
        ok=np.ones_like(wet)
        ok[wet]=s.ix
        ends=[]
        for m,w in enumerate((af,af.T)):
            iy,ix=np.nonzero(w)
            l=cells[np.maximum(0,iy-m),np.maximum(0,ix-1+m)]
            t=cells[np.minimum(63,iy),np.minimum(63,ix)]
            b=(ix,iy)[m]
            ends.append(np.array([m+iy*0,l,t,b,w[iy,ix]]))
        m,l,t,b=map(lambda u:u.astype(int),np.hstack(ends)[:4])
        weights=np.hstack(ends)[4]
        col=np.arange(len(l))
        internal=(b>0)&(b<64)
        self.compact=internal&ok.ravel()[l]&ok.ravel()[t]
        self.ext=~internal
        E=np.r_[l,t]
        j=np.tile(col,2)
        take=np.r_[b>0,b<64]
        C=sparse.csr_matrix((np.r_[weights,-weights][take],(E[take],j[take])),shape=(wet.size,len(col)))
        self.C=C[np.unique(E[take])]
        assert self.C.shape[0]==a.active
        self.lu=splu((self.C@self.C.T).tocsc())
        k=ids[E]>=0
        def avg(keep):
            return sparse.csr_matrix((np.ones(keep.sum())*.5,(ids[E[keep]]+np.tile(m,2)[keep]*n,j[keep])),shape=(2*n,len(col)))
        self.H=avg(k&take)
        self.interp=avg(k).T.tocsr()
        self.factor=np.where(self.interp@np.ones(2*n)==.5,2.,1.)
        self.stations=sparse.csr_matrix((weights[m==0],(b[m==0],col[m==0])),shape=(65,len(col)))
        D,H,F,alpha=active(s,r)
        assert abs(weights[self.compact]-alpha).max()<1e-11
        short=self.C[:,self.compact]
        short=short[short.getnnz(axis=1)>0]
        assert abs(D-short).max()<1e-12
        assert abs(self.H[:,self.compact][np.tile(s.ix,2)]-H).max()<1e-12
        assert abs(self.stations[1:-1,self.compact]-F).max()<1e-12
        self.mask=np.tile(s.ix,2)
        self.c=np.tile(s.c[s.ix],2)
        R=s.obs['Q'][:,s.ix]/h
        Q=R@H[:s.ix.sum()]
        O,T,_=qr(D.toarray().T,pivoting=True)
        N=O[:,rank(T.diagonal()):]
        _,w,v=svd(Q@N,full_matrices=True)
        self.sol={}
        for key,Z in [('free',N),('fixed',N@v[rank(w):].T)]:
            M=H@Z
            U,w,V=svd(M,full_matrices=False)
            p=rank(w)
            A,w2,_=svd(M[self.c],full_matrices=False)
            self.sol[key]=(Z,U[:,:p],V[:p].T/w[:p],A[:,:rank(w2)])
            print('r',r,key,'face, support and corner dimensions',Z.shape[1],p,rank(w2),'min sv',w[p-1],flush=True)
        self.Q=Q
    def start(self,z,wet=False):
        provisional=self.interp@z.ravel()
        if wet:provisional*=self.factor
        f=provisional-self.C.T@self.lu.solve(self.C@provisional)
        assert abs(self.C@f).max()<1e-10
        return f,(self.H@f).reshape(z.shape),abs((f-provisional)[self.ext]).max()
    def update(self,B,key,face=False):
        Z,U,Y,A=self.sol[key]
        if face:
            temp=np.zeros(self.mask.shape)
            temp[self.mask]=B.ravel()
            coeff=Z.T@(self.interp@temp)[self.compact]
        else:
            coeff=Y@(U.T@B.ravel())
        v=Z@coeff
        f=np.zeros(self.C.shape[1])
        f[self.compact]=v
        d=self.H@f
        assert abs(d[~self.mask]).max()==0
        if not face:assert abs(d[self.mask]-U@(U.T@B.ravel())).max()<1e-9
        if key=='fixed':assert abs(self.Q@v).max()<1e-10
        assert max(abs(self.C@f).max(),abs(self.stations@f).max())<1e-10
        return f,d.reshape(2,-1)

def scoring(s,t,b):
    n=900 if t.i<210 else 1
    V=1e4*h*h*n/t.N
    fluct=max(0.,1e4*t.ss/t.N-V*np.sum(b[:,s.c]**2))
    if n==1:
        assert fluct<1.e-8
        fluct=0.
    def score(d,A=None):
        u=(b-d)[:,s.c].ravel()
        if A is not None:u=u-A@(A.T@u)
        return np.sqrt(fluct+V*(u@u))
    return score,V
def time_scores(blocks,s,j,i,d):
    b=blocks['b%d'%i][:,j]
    N=blocks['N%d'%i][:,j]
    ss=blocks['ss%d'%i][:,j]
    a=d[:,s.c]
    return np.sqrt(1e4/N*(ss+300*h*h*np.sum(a*(a-2*b),axis=(1,2))))
def release(t,z,mesh,small):
    f,e,_,_=mesh.repair(z)
    for method in ('fit','up','split'):
        m=small if method=='split' else mesh
        q,x=mesh.split(f,e,m) if method=='split' else (f,e)
        w,_,_,cl,res=m.solve(q,x,1/t.Re,'up' if method=='up' else 'fit')
        yield method,(w,e,cl,res)
def run():
    a=np.load(data/'means.npz')
    blocks=np.load(data/'block_stats.npz')
    table=[]; trans=[]; windows=[]; summary=[]
    for r,frame in pd.read_csv(data/'design.csv',float_precision='round_trip').groupby('r'):
        s=Grid(r)
        L=Lift(s,r)
        m=Mesh(s.W,h)
        small=Mesh(s.W.repeat(2,axis=0).repeat(2,axis=1),h/2,False)
        for t in frame.itertuples(index=False):
            j=int(t.region.startswith('rear'))
            tag=dict(i=t.i,r=r,g=t.S,Re=t.Re,site=['front','rear'][j])
            b,dns=np.split(a['a%d'%t.i][j],2,axis=0)
            base=dns-b
            B=a['d%d'%t.i][j]
            full=np.zeros_like(base)
            full[:,s.ix]=B
            score,V=scoring(s,t,b)
            f0,z0,edge=L.start(base)
            fw,zw,edgew=L.start(base,True)
            floors={}
            for name,d in [('original',base*0),('proposal',full),('start',z0-base)]:
                floors[name]=score(d)
                for k in L.sol:floors[name+'_'+k]=score(d,L.sol[k][-1])
            row=dict(**tag,**floors,edge=edge,init_Q=abs(s.obs['Q']@(z0-base)[0]).max(),
                     initial_change=np.sqrt(V)*np.linalg.norm((z0-base)[:,s.c]))
            for label in ('center','wet','face'):
                f,z=(fw,zw) if label=='wet' else (f0,z0)
                du={}
                rec=dict(**tag,variant=label,start=score(z-base))
                for k in L.sol:
                    df,d=L.update(B,k,label=='face')
                    du[k]=z-base+d
                    rec[k]=score(du[k])
                    rec[k+'_min']=score(z-base,L.sol[k][-1])
                    assert rec[k]>=rec[k+'_min']-1e-8
                    rec[k+'_Q']=abs(s.obs['Q']@d[0]).max()
                    rec[k+'_Qerror']=np.mean((s.obs['Q']@(du[k]-b)[0])**2)**.5
                    rec[k+'_max']=abs(df).max()
                    rec[k+'_speed']=abs(f+df).max()
                    rec[k+'_balance']=abs(L.C@(f+df)).max()
                    rec[k+'_station']=abs(L.stations@df).max()*h
                    rec[k+'_rms']=np.sqrt(np.mean(df[L.compact]**2))
                rec['gain']=rec['fixed']-rec['free']
                dist=np.sqrt(V)*np.linalg.norm((du['fixed']-du['free'])[:,s.c])
                rec['tie']=(rec['fixed']**2-rec['free']**2)/(2*dist)
                rec['separation']=dist
                table.append(rec)
                if label!='center':continue
                row.update({k:rec[k] for k in ['free','fixed','gain','tie','separation','free_Q']})
                if t.i>=210:continue
                w={k:time_scores(blocks,s,j,t.i,d) for k,d in du.items()}
                gains=w['fixed']-w['free']
                row['block_change']=max(abs(gains-rec['gain']))
                row['block_excess']=rec['gain']-row['block_change']
                for l in range(3):windows.append(dict(**tag,block=l+1,free=w['free'][l],fixed=w['fixed'][l],gain=gains[l]))
                truth=dict(release(t,dns,m,small))
                common={}
                tr={}
                for k,d in dict(start=z-base,**du).items():
                    for scheme,(q,ex,c,u) in release(t,base+d,m,small):
                        tq,_,tc,tu=truth[scheme]
                        assert abs(common.setdefault(scheme,ex)-ex).max()<1e-11
                        metrics=dict(total=100*abs(q.sum()-tq.sum())/tq.sum(),profile=100*np.linalg.norm(q-tq)/np.linalg.norm(tq))
                        trans.append(dict(**tag,scheme=scheme,method=k,**metrics,ref=tq.sum(),release=q.sum(),closure=max(c,tc),residual=max(u,tu)))
                        tr[k,scheme]=metrics
                for y in ['total','profile']:
                    g=np.array([tr['fixed',sch][y]-tr['free',sch][y]for sch in ('fit','up','split')])
                    row[y+'_gain']=g[0]
                    row[y+'_change']=max(abs(g-g[0]))
                    row[y+'_excess']=g[0]-row[y+'_change']
                row['boundary_shift']=max(abs(common['fit']-truth['fit'][1]))/h
            summary.append(row)
        print('completed',r,flush=True)
    for key,rows in [('paired',summary),('velocity',table),('blocks',windows),('scalar',trans)]:
        pd.DataFrame(rows).to_csv(results/('report_'+key+'.csv'),index=False)
    print('PASS. Balanced starts, face corrections, velocity and receiving calculation.')
if __name__=='__main__':run()
