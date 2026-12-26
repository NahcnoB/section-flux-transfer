"""Budget-constrained transfer from bracketing simulation totals. See POLICY8.md."""
from noise8 import *
def go(r):
    m=Model(r);wet,_,_,alpha,_=masks(r)
    _,H,_=matrices(alpha,alpha>0);H=csr_matrix(H[np.tile(wet,2)])
    bath=Bath(m,alpha)
    ii=np.ones(H.shape[1],bool);ii[m.edges]=False
    Z,P,G=basis(m,alpha,False)
    nz=Z.shape[1]
    def init(z):
        p=m.P@z.ravel()
        return p,p-m.C.T@m.solve(m.C@p)
    bank=list(samples(r));lookup={(t['site'],t['g'],t['Re']):m.Q@dns[0] for t,z,dns,_ in bank}
    rows=[];cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_threads=1
    cfg.tol_gap_abs=cfg.tol_gap_rel=cfg.tol_feas=1e-10
    cfg.max_iter=180
    for tag,z,dns,B in bank:
        if not 100<tag['Re']<150:continue
        tgt=.5*sum(lookup[tag['site'],tag['g'],tag['Re']+d] for d in (-12.5,12.5))
        p,f0=init(z);diff=tgt-m.G@f0
        e0=maxabs((p-f0)[m.edges]);i0=maxabs((p-f0)[ii])
        caps=np.where(ii,i0,e0)
        fd=init(dns)[1];k=1/tag['Re']
        rec=design[(design.i==tag['i'])&design.region.str.startswith(tag['site'])].iloc[0]
        E,V=scoring(m.s,rec,dns-z)
        refs={s:bath.run(fd,k,s)[0] for s in ('fit','up')}
        def score(f):
            row={'corner':E((H@f).reshape(2,-1)-z),'qrms':np.mean((h*m.G@f-h*m.Q@dns[0])**2)**.5}
            for scheme,ref in refs.items():
                a=bath.run(f,k,scheme)[0]
                row[scheme+'_p']=100*np.linalg.norm(a-ref)/np.linalg.norm(ref)
                row[scheme+'_t']=100*abs(a.sum()/ref.sum()-1)
            return row
        start=score(f0)
        for mode,D in [('all',np.eye(64)),('blocks',np.kron(np.eye(16),np.ones((1,4))/4)),('sparse',np.eye(64)[1::4])]:
            # Minimum common multiplier for the two caps. Feasible iff <= 1.
            nr=len(D);K=csr_matrix(D@G)
            M=sp.vstack([K,Z,-Z],format='csc')
            cones=[cl.ZeroConeT(nr),cl.NonnegativeConeT(2*len(caps))]
            A=sp.hstack([M,-np.r_[np.zeros(nr),caps,caps][:,None]],format='csc')
            d=D@diff
            result=cl.DefaultSolver(csc_matrix((nz+1,nz+1)),np.r_[np.zeros(nz),1.],A,
                            np.r_[d,np.zeros(2*len(caps))],cones,cfg).solve()
            def check(s):
                assert str(s.status) in ('Solved','AlmostSolved'),s.status
                return max(s.r_dual,s.r_prim,abs(s.obj_val-s.obj_val_dual)/(1+abs(s.obj_val)))
            err=check(result)
            ratio=result.x[-1];x=Z@result.x[:-1]
            err=max(err,maxabs(D@(m.G@x-diff)),maxabs(m.C@x),np.max(abs(x)-caps*ratio))
            assert abs(ratio-1)>1e-7
            use=bool(ratio<1)
            if use:
                a=cl.DefaultSolver(P,np.zeros(nz),M,np.r_[d,caps,caps],cones,cfg).solve()
                x=Z@a.x
                err=max(err,check(a),maxabs(D@(m.G@x-diff)),maxabs(m.C@x),np.max(abs(x)-caps))
                after=score(f0+x)
            else:x=np.zeros_like(f0);after=start
            assert err<1.e-7,err
            rows.append(dict(**tag,mode=mode,e0=e0,i0=i0,ratio=ratio,used=use,edge=maxabs(x[m.edges]),
                        inside=maxabs(x[ii]),error=err,**after,**{k+'0':v for k,v in start.items()}))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:res=list(pool.map(go,sorted(design.r.unique())))
    df=pd.DataFrame([x for sub in res for x in sub])
    df.to_csv(out/'v8_policy.csv',index=False)
    print(df.groupby([df.r<.25,'mode']).used.sum())
