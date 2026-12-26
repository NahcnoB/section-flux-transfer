"""Independent all-face audit, without importing receiver7.
From S1 run python -B audit7.py .
Uses geometry7.py for its separate assembly of the open-face operators.
"""
import sys
import geometry7 as geom
from geometry7 import np, pd, sp, splu, Path
import clarabel as cl
n,h=64,1./32
def norm(x):return geom.norm(np.asarray(x))


def transport(u,v,f,k):
    # Assemble one row for each active cell by walking its four sides.
    # q is outward for each side, in units U_inf D. A common cell-side
    # order is used to compare reference and candidate release vectors.
    x=np.zeros_like(u); y=np.zeros_like(v)
    x[u>0],y[v>0]=np.split(f,[np.count_nonzero(u)])
    alpha=np.array([u[:,:-1],u[:,1:],v[:-1],v[1:]])
    flux=h*np.array([-x[:,:-1],x[:,1:],-y[:-1],y[1:]])
    active=alpha.sum(axis=0)>0
    ids=-np.ones(active.shape,int)
    ids[active]=np.arange(active.sum())
    r,c=np.nonzero(active)
    a,q=alpha[:,active],flux[:,active]
    nb=np.array([np.pad(ids,1,constant_values=-1)[r+1+dr,c+1+dc] for dr,dc in [(0,-1),(0,1),(-1,0),(1,0)]])
    inside=(a>0)&(nb>=0)
    ext=(a>0)&~inside
    assert ext.sum()==4*n and (a[ext]==1).all()
    wall=2*k*(1-a)
    rhs=wall.sum(axis=0)
    diag0=rhs+np.maximum(0.,q*ext).sum(axis=0)
    m=active.sum()
    out={}
    for name in ('fit','up'):
        def forward(q):
            # Independent signed Bernoulli coefficient.
            if name=='up':return k+np.maximum(q,0.)
            return np.divide(q,-np.expm1(-q/k),out=np.full_like(q,k),where=q!=0)
        diag=diag0+(inside*a*forward(q)).sum(axis=0)
        off=(-a*forward(-q))[inside]
        A=sp.diags(diag,format='csc')+sp.csc_matrix((off,(np.nonzero(inside)[1],nb[inside])),shape=(m,m))
        s=splu(A.tocsc()).solve(rhs)
        release=(wall*(1-s))[wall>0]
        err=max(norm(A@s-rhs),-s.min(),s.max()-1.,abs(release.sum()-(diag0-rhs)@s))
        assert err<1.e-9,err
        out[name]=release
    return out


def boundary(C,G,J,desired,tol):
    # Solve on all faces without using a coordinate elimination or loop.
    nc,nf=C.shape
    a=sp.vstack([G,-G,J,-J],format='csr')
    b=np.r_[desired+tol,tol-desired,np.zeros(2*J.shape[0])]
    A=sp.hstack([a,np.r_[np.zeros(2*n),-np.ones(2*J.shape[0])][:,None]],format='csr')
    E=sp.hstack([C,sp.csr_matrix((nc,1))],format='csr')
    return geom.solve(A,b,E,np.zeros(nc))[0]


def primal(C,G,J,desired,tol,cap,lock):
    # Full Euclidean objective. No streamfunction variables and no omitted caps.
    nf=C.shape[1]
    lhs=[C];rhs=[np.zeros(C.shape[0])]
    if lock:
        lhs.append(J);rhs.append(np.zeros(J.shape[0]))
    if tol==0:
        lhs.append(G);rhs.append(desired)
    eq=len(np.concatenate(rhs));cones=[cl.ZeroConeT(eq)]
    if tol>0:
        lhs.extend([G,-G]);rhs.extend([tol+desired,tol-desired])
    if cap is not None:
        lim=sp.eye(nf,format='csr') if lock else J
        lhs.extend([lim,-lim]);rhs.extend([np.full(lim.shape[0],cap+3e-9)]*2)
    A=sp.vstack(lhs,format='csc');b=np.concatenate(rhs)
    if eq<len(b):cones.append(cl.NonnegativeConeT(len(b)-eq))
    cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_threads=1;cfg.max_iter=220;cfg.static_regularization_constant=1e-11
    cfg.tol_feas=cfg.tol_gap_rel=cfg.tol_gap_abs=1e-11
    res=cl.DefaultSolver(sp.eye(nf,format='csc'),np.zeros(nf),A,b,cones,cfg).solve()
    x=np.array(res.x)
    err=max(norm(A[:eq]@x-b[:eq]),np.max(A[eq:]@x-b[eq:],initial=0.),
            abs(res.obj_val-res.obj_val_dual)/(1+abs(res.obj_val)),res.r_dual)
    assert err<1e-7,(res.status,err)
    return x


def run(root):
    ref=root/('result' if (root/'result/v7_receiver.csv').exists() else 'reference')
    data=pd.read_csv(ref/'v7_receiver.csv',float_precision='round_trip')
    files=pd.read_csv(ref/'v7_files.csv',float_precision='round_trip')
    ar=np.load(root/'data/means.npz')
    assert len(data)==2520 and len(files)==840
    edge=data.query('method=="Edge"').set_index(['i','site','case']).sort_index()
    energy=data.query('method=="Energy"').set_index(['i','site','case']).sort_index()
    assert edge.index.equals(energy.index)
    print('records, repair pairs',len(data),len(edge))
    print('maximum peak deviation, Energy norm excess, Edge minus Energy peak',
          norm(edge.edge-edge.peak),(energy.norm-edge.norm).max(),(edge.edge-energy.edge).max())
    print('maximum inner peak deviation at t=0',norm((edge.inside-edge.inner)[edge.peak==0]))
    assert norm(edge.edge-edge.peak)<1e-7 and norm((edge.inside-edge.inner)[edge.peak==0])<1e-7
    assert (energy.norm-edge.norm).max()<1e-7 and (edge.edge-energy.edge).max()<1e-7
    assert data.query('case=="file2"').match.eq(64).all()
    assert data.balance.max()<1e-10 and data.scalar_error.max()<1e-9
    assert ((files['match']==64)==files.unchanged).all()
    for label in ('fit','up'):
        own=100*abs(data['rate_'+label]/data['target_'+label]-1.)
        assert norm(own-data['total_'+label])<1e-10
    cols=['profile_fit','total_fit','profile_up','total_up']
    start=data.query('method=="Start"')[['i','site']+cols]
    changed=data[data['norm']>0].merge(start,on=['i','site'],suffixes=('','_ref'))
    smallest=min((changed[key]-changed[key+'_ref']).abs().min() for key in cols)
    print('smallest nonzero scalar error change from Start in percentage points',smallest)
    selections=data.groupby('r')['speed'].idxmax().tolist()
    selections+=data.query('case=="file2" and method=="Edge" and peak==0').index.tolist()
    selections.append(data.error.idxmax())
    sites=data.loc[selections,['i','site']].drop_duplicates()
    print('selected sites (peak final speed at each radius, file2 with zero t, max solver error)')
    print(sites.to_string(index=False))
    detail=[]
    for r,group in data.merge(sites).groupby('r'):
        wet,u,v=geom.mask(n,r)
        C,G,P,_,_,_,_,inside=geom.operators(wet,u,v)
        J=sp.eye(C.shape[1],format='csr')[~inside]
        I=sp.eye(C.shape[1],format='csr')[inside]
        solve=splu((C@C.T).tocsc()).solve
        a=np.stack((u[:,:-1],u[:,1:],v[:-1],v[1:]))
        active=a.sum(axis=0)>0
        print('rho, nominal exchange length/D',r,h*(1.-a[:,active]).sum(),flush=True)
        for (i,site),df in group.groupby(['i','site']):
            b,dns=np.split(ar['a%d'%i][int(site=='rear')],2)
            z=dns-b
            def initial(z):
                field=np.zeros((2,n,n))
                field[:,wet]=z
                p=P@field.ravel()
                return p,p-C.T@solve(C@p),field[0].sum(axis=0)
            p,f0,raw=initial(z)
            _,fd,refq=initial(dns)
            k=1/df.Re.iloc[0]
            target=transport(u,v,fd,k)
            for rec in df.itertuples():
                if rec.case=='start':
                    x=np.zeros_like(f0);lp_gap=0.
                else:
                    tol={'exact':0.,'abs005':.005,'abs030':.03,'file2':.005-1e-8}[rec.case]/h
                    desired=(np.rint(raw*h*100)/100/h if rec.case=='file2' else raw)-G@f0
                    t=boundary(C,G,J,desired,tol)
                    if abs(t)<1e-10:t=0.
                    inner=0.
                    if not t and norm(desired)>tol+1.e-11:
                        inner=boundary(sp.vstack((C,J)),G,I,desired,tol)
                    lp_gap=max(abs(t-rec.peak),abs(inner-rec.inner))
                    lock=rec.method=='Edge' and t==0
                    cap=(inner if lock else t) if rec.method=='Edge' else None
                    if norm(desired)<=tol+1e-11:x=np.zeros_like(f0)
                    else:x=primal(C,G,J,desired,tol,cap,lock)
                    assert h*(norm(G@x-desired)-tol)<1e-8
                f=f0+x
                out=h*(G@f)
                assert np.sum(np.rint(out*100)==np.rint(raw*h*100))==rec.match
                metrics=dict(speed=norm(f),inside=norm(x[inside]),edge=norm(J@x),norm=np.linalg.norm(x),
                             change=norm(out-h*raw),qrms=np.mean((out-h*refq)**2)**.5,
                             e0=norm(J@(p-f0)),i0=norm((p-f0)[inside]))
                for key,vec in transport(u,v,f,k).items():
                    metrics['rate_'+key]=vec.sum()
                    metrics['target_'+key]=target[key].sum()
                    metrics['total_'+key]=100*abs(vec.sum()/target[key].sum()-1.)
                    metrics['profile_'+key]=100*np.linalg.norm(vec-target[key])/np.linalg.norm(target[key])
                detail.append(dict(i=i,site=site,case=rec.case,method=rec.method,lp_gap=lp_gap,
                                   **{a:abs(v-getattr(rec,a)) for a,v in metrics.items()}))
    checks=pd.DataFrame(detail)
    print('number of independent rows',len(checks))
    print('maximum absolute differences from all-face programs and cell-side scalar assembly')
    print(checks.groupby('method').max(numeric_only=True).drop(columns='i').T.to_string())
    print(checks.sort_values('speed',ascending=False).head(4).to_string(index=False))
    assert checks.lp_gap.max()<1e-8
    assert checks[['speed','inside','edge','norm','change','qrms','e0','i0']].to_numpy().max()<1e-7
    assert checks[cols].to_numpy().max()<smallest
    print('Audit complete. Differences above are absolute, including percentage points for total and profile scores.')
    return checks


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
