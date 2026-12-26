"""Direct recovery of the supplied reports. Run from S1, no source fields required."""
import sys
import clarabel as cl
from sections6 import *
from check_start import matrices, masks, pos, neg, verts
from internal6 import reduce
from report import scoring
from transport import transmissibility
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from time import perf_counter

def basis(m,alpha,lock):
    opened=alpha>0
    closed=~opened
    if lock:closed=closed|~internal
    size,lab=connected_components(sp.coo_matrix((np.ones(sum(closed)),(pos[closed],neg[closed])),
        shape=(verts.size,verts.size)),directed=False)
    a=alpha[opened]
    Z=csr_matrix((np.r_[1/a,-1/a],(np.tile(np.arange(len(a)),2),lab[np.r_[pos[opened],neg[opened]]])),
            shape=(len(a),size))[:,1:]
    Z.eliminate_zeros()
    assert maxabs((m.C@Z).data)<1e-12
    assert Z.shape[1]==len(a)-m.C.shape[0]-(4*n-1)*lock
    if lock:assert Z[m.edges].nnz==0
    return Z,sp.triu(Z.T@Z).tocsc(),csr_matrix(m.G@Z)

def quadratic(m,mat,q,d,t=None,lock=False):
    Z,P,G=mat[lock]
    constraints=[G] if d==0 else [G,-G]
    rhs=[q] if d==0 else [q+d,d-q]
    cones=[cl.ZeroConeT(n)] if d==0 else [cl.NonnegativeConeT(2*n)]
    cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_iter=180;cfg.max_threads=1
    cfg.tol_gap_abs=cfg.tol_gap_rel=cfg.tol_feas=1.e-10
    idx=np.array([],int) if lock or t is None else m.edges
    # Add interior caps in batches. A solution of a relaxation satisfying
    # every omitted constraint is optimal for the complete problem too.
    for step in range(60):
        mats=constraints.copy();rhs1=rhs.copy();cs=cones.copy()
        if len(idx):
            cap=np.full(len(idx),t+3e-9)
            mats+=[Z[idx],-Z[idx]]; rhs1+=[cap,cap]
            cs.append(cl.NonnegativeConeT(len(idx)*2))
        a=sp.vstack(mats,format='csc');b=np.concatenate(rhs1)
        sol=cl.DefaultSolver(P,np.zeros(Z.shape[1]),a,b,cs,cfg).solve()
        v=np.asarray(sol.x);x=Z@v
        gap=abs(sol.obj_val-sol.obj_val_dual)/(1+abs(sol.obj_val))
        err=max(gap,sol.r_prim,sol.r_dual,maxabs(m.C@x),h*(maxabs(m.G@x-q)-d))
        assert str(sol.status) in ('Solved','AlmostSolved') and err<1e-7,(sol.status,err,step,d,t,len(idx))
        if not lock or t is None:break
        extra=np.setdiff1d(np.where(abs(x)>t+2e-9)[0],idx)
        if not len(extra):break
        idx=np.r_[idx,extra]
    else:raise RuntimeError('caps')
    return x,err

class Bath:
    """Steady scalar on the active graph. Blocked fractions release scalar.
    Inputs are signed open-face speeds, not reinterpolated center arrays."""
    def __init__(self,m,alpha):
        wet=alpha>0; node=np.zeros(nc,bool)
        u,v=low[wet],high[wet]
        for z in [u,v]:node[z[z>=0]]=True
        self.size=node.sum();idx=np.cumsum(node)-1
        a=alpha[wet]; inter=internal[wet]
        self.i=inter;self.af=a[inter]
        self.l,self.r=idx[u[inter]],idx[v[inter]]
        self.e=idx[np.maximum(u,v)[~inter]];self.sign=np.where(u[~inter]<0,-1.,1.)
        assert len(self.e)==4*n and self.size==m.C.shape[0]
        # Sum blocked lengths at a cell. Keep separate wall segments in the profile.
        wall=np.r_[low,high]; rem=np.tile(1-alpha,2)
        use=(wall>=0)&node[wall]&(rem>0)
        self.w=idx[wall[use]];self.frac=rem[use]
        self.ij=(np.r_[self.l,self.r,self.l,self.r,np.arange(self.size)],
                 np.r_[self.l,self.r,self.r,self.l,np.arange(self.size)])
        self.surf=self.count(self.w,self.frac)
    def count(self,i,x):return np.bincount(i,weights=x,minlength=self.size)
    def run(self,f,k,method):
        q=f[self.i]*h
        e=h*f[~self.i]*self.sign
        beta=transmissibility(q,k,method)
        p=self.af*(beta+np.maximum(q,0));b=self.af*(beta+np.maximum(-q,0))
        wall=2*k*self.surf
        diag=wall+self.count(self.e,np.maximum(e,0))
        M=csc_matrix((np.r_[p,b,-b,-p,diag],self.ij),shape=(self.size,self.size))
        c=spsolve(M,wall)
        w=2*k*self.frac*(1.-c[self.w])
        err=max(maxabs(M@c-wall),-c.min(),c.max()-1,abs(w.sum()-np.maximum(e,0)@c[self.e]),
                maxabs(M@np.ones(self.size)-wall-self.count(self.e,np.maximum(-e,0))))
        assert err<1e-9,err
        return w,err

def run(r,count=1000):
    start=perf_counter();m=Model(r)
    wet,_,_,alpha,_=masks(r)
    _,H,_=matrices(alpha,alpha>0)
    H=H[np.tile(wet,2)]
    assert maxabs(m.Q@H[:wet.sum()]-m.G)<1e-12
    mat=[basis(m,alpha,k) for k in (False,True)]
    mini,_=reduce(m)
    bath=Bath(m,alpha)
    ii=np.ones(len(alpha[alpha>0]),bool);ii[m.edges]=False
    def init(z):
        p=m.P@z.ravel()
        return p,p-m.C.T@m.solve(m.C@p)
    rows=[];files=[];vectors=[]
    for j,(tag,z,dns,B) in enumerate(samples(r)):
        if j>=count:break
        rec=design[(design.i==tag['i'])&design.region.str.startswith(tag['site'])].iloc[0]
        E,_=scoring(m.s,rec,dns-z)
        p,f0=init(z);fd=init(dns)[1]
        e0=maxabs((p-f0)[m.edges]);i0=maxabs((p-f0)[ii])
        raw=h*m.Q@z[0];Q0=h*m.G@f0;ref=h*m.Q@dns[0]
        assert maxabs(raw-Q0-h*(m.K@z.ravel()))<1e-10
        k=1/tag['Re']
        refs={key:bath.run(fd,k,key)[0] for key in ('fit','up')}
        def score(x):
            f=f0+x
            out=h*m.G@f
            row=dict(edge=maxabs(x[m.edges]),inside=maxabs(x[ii]),norm=np.linalg.norm(x),speed=maxabs(f),
                     change=maxabs(out-raw),qrms=np.mean((out-ref)**2)**.5,
                     corner=E((H@f).reshape(2,-1)-z),e0=e0,i0=i0,raw_rms=np.mean((raw-ref)**2)**.5,
                     balance=maxabs(m.C@f),scalar_error=0.,match=int(sum(np.rint(out*100)==np.rint(raw*100))))
            for scheme,w0 in refs.items():
                w,err=bath.run(f,k,scheme)
                row['scalar_error']=max(row['scalar_error'],err)
                row['total_'+scheme]=100*abs(w.sum()/w0.sum()-1.)
                row['profile_'+scheme]=100*np.linalg.norm(w-w0)/np.linalg.norm(w0)
                row['rate_'+scheme]=w.sum();row['target_'+scheme]=w0.sum()
            return row
        base=score(np.zeros_like(f0))
        rows.append(dict(**tag,case='start',method='Start',**base,peak=0.,inner=0.,excess=0.,error=0.))
        saved=[raw,Q0]
        for name,dig,delta in [('exact',0,0.),('abs005',0,.005),('abs030',0,.03),('file1',1,.05),('file3',3,.0005),('file2',2,.005)]:
            target=raw
            if dig:
                scale=10**dig
                target=np.rint(raw*scale)/scale
                delta-=1.e-8
            q=(target-Q0)/h
            d=delta/h
            t,_,err=m.peak(q,delta)
            if t<1e-10:t=0.
            same=maxabs(q)<=d+1e-11
            inner=0.
            if not t and not same:inner=mini(q,d)[0]
            if dig:
                files.append(dict(**tag,digits=dig,match=int(sum(np.rint(Q0*scale)==np.rint(raw*scale))),
                    unchanged=same,t=t,m=inner,edge_init=e0,inner_init=i0,delta=delta))
                if dig!=2:continue
            for method in ('Energy','Edge'):
                if same:x=np.zeros_like(f0);err=0.;result=base
                else:
                    cap=None if method=='Energy' else (t or inner)
                    x,err=quadratic(m,mat,q,d,cap,cap is not None and not t)
                    result=score(x)
                excess=h*(maxabs(m.G@x-q)-d)
                err=max(err,excess,result['balance'],result['scalar_error'],t-result['edge'])
                if method=='Edge':
                    err=max(err,abs(t-result['edge']),abs(inner-result['inside']) if not t else 0.)
                if dig:saved.append(h*m.G@(f0+x))
                if dig:assert result['match']==64,(tag,result)
                assert err<1e-7 and excess<5.e-9,(tag,err,excess)
                rows.append(dict(**tag,case=name,method=method,**result,peak=t,inner=inner,excess=excess,error=err))
        vectors.append((tag["i"],tag["site"],*saved))
        if j%5==0:print(r,j,round(perf_counter()-start,2),flush=True)
    return rows,files,vectors

if __name__=='__main__':
    if len(sys.argv)>1:
        a,b=run(float(sys.argv[1]),int(sys.argv[2]))
        print(pd.DataFrame(a).iloc[:9,:13])
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=4) as pool:records=list(pool.map(run,sorted(design.r.unique())))
        vectors=[v for pair in records for v in pair[2]]
        np.savez(out/'exchange.npz',tags=np.array([v[:2] for v in vectors]),**{k:np.stack([v[i] for v in vectors]) for i,k in enumerate(['source','Start','Energy','Edge'],2)})
        for ix,key in enumerate(['receiver','files']):
            df=pd.DataFrame([v for pair in records for v in pair[ix]])
            df.to_csv(out/('v7_'+key+'.csv'),index=False)
            print(key,len(df),flush=True)
