"""Relative size of two speed caps and simple alternatives. Reads computed results only."""
from capped7 import *
def mix(x,y,bounds):
    lo,hi=0.,1.
    for sign in [-1,1]:
        a=sign*(x-y);b=bounds-sign*y
        if np.any((a==0)&(b<0)):return False
        hi=min(hi,np.min(b[a>0]/a[a>0],initial=1.))
        lo=max(lo,np.max(b[a<0]/a[a<0],initial=0.))
    return lo<=hi
def job(r):
    m=Model(r);wet,_,_,alpha,_=masks(r)
    mat=[basis(m,alpha,k) for k in (False,True)]
    Z,_,G=mat[0]
    # A full-face peak ratio program in unconstrained boundary stream coordinates.
    nvar=Z.shape[1]
    cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_threads=1
    cfg.tol_gap_abs=cfg.tol_gap_rel=cfg.tol_feas=1e-10
    data=pd.read_csv(out/'v7_caps.csv',float_precision='round_trip').query('case=="file2" and r==@r').set_index(['i','site'])
    mini=reduce(m)[0];records=[]
    for tag,z,_,_ in samples(r):
        rr=data.loc[tag['i'],tag['site']]
        raw=h*m.Q@z[0];p=m.P@z.ravel();f0=p-m.C.T@m.solve(m.C@p)
        q=np.rint(raw*100)/(100*h)-m.G@f0;d=rr.delta/h
        cap=np.full(Z.shape[0],rr.i0);cap[m.edges]=rr.e0
        block=sp.vstack([G,-G,Z,-Z],format='csc')
        A=sp.hstack([block,-np.r_[np.zeros(2*n),cap,cap][:,None]],format='csc')
        b=np.r_[d+q,d-q,np.zeros(len(cap)*2)]
        sol=cl.DefaultSolver(csc_matrix((nvar+1,nvar+1)),np.r_[np.zeros(nvar),1.],A,b,[cl.NonnegativeConeT(len(b))],cfg).solve()
        v=np.array(sol.x);ratio=v[-1];x=Z@v[:-1]
        err=max((A@v-b).max(),maxabs(m.C@x),sol.r_prim,sol.r_dual,abs(sol.obj_val-sol.obj_val_dual)/(1+ratio))
        assert err<1e-7 and str(sol.status) in ('Solved','AlmostSolved') and (ratio<=1)==rr.both
        blended=outer=False
        if rr.edge_min<=rr.e0:
            t=rr.edge_min
            xe=quadratic(m,mat,q,d)[0]
            xb=quadratic(m,mat,q,d,t if t>1.e-10 else mini(q,d)[0],t<=1e-10)[0]
            blended=mix(xe,xb,cap+1.e-8)
            xo=quadratic(m,mat,q,d,rr.e0)[0]
            outer=np.max(abs(xo)-cap)<1.e-8
            assert rr.both or not(blended or outer)
        records.append(dict(**tag,ratio=ratio,blend=blended,boundary_cap=outer,error=err))
    return records
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:res=list(pool.map(job,sorted(design.r.unique())))
    df=pd.DataFrame([x for rr in res for x in rr])
    df.to_csv(out/'v7_sensitivity.csv',index=False)
    for _,x in df.groupby(df.r<.25):
        print(len(x),x.blend.sum(),x.boundary_cap.sum(),x.error.max(),[(i,(x.ratio<=i).sum()) for i in [.5,1,2]],x.ratio.median(),x.ratio.min(),x.ratio.max())
