"""Two regional speed caps. Also construct the least change in the two-place case."""
from receiver7 import *
from scipy.sparse.csgraph import dijkstra
def bounded(m,alpha,Z,G):
    on=alpha>0
    size,lab=connected_components(sp.coo_matrix((np.ones(sum(~on)),(pos[~on],neg[~on])),
        shape=(verts.size,verts.size)),directed=False)
    u,v=lab[pos[on]],lab[neg[on]]
    assert size==Z.shape[1]+1
    G=G.toarray();G=np.c_[-G.sum(axis=1),G]
    keep=np.where(np.max(abs(G),axis=0)>1e-11)[0]
    a,b=np.where(~np.eye(len(keep),dtype=bool))
    ii=np.arange(len(a))
    diff=csr_matrix((np.r_[np.ones(len(a)),-np.ones(len(a))],(np.r_[ii,ii],np.r_[a,b])),shape=(len(a),len(keep)))
    B=csr_matrix(G[:,keep])
    mat=sp.vstack((B,-B,diff),format='csr')
    lp=sp.hstack([mat[:,1:],np.r_[-np.ones(2*n),np.zeros(len(a))][:,None]],format='csr')
    idx=np.flatnonzero(u!=v)
    index=np.lexsort((v[idx],u[idx]))
    idx=idx[index]
    keys=u[idx]*size+v[idx]
    _,loc=np.unique(keys,return_index=True)
    def distance(cap):
        lengths=alpha[on]*cap
        # Include both orientations and retain the shorter parallel edge.
        graph=csr_matrix((np.minimum.reduceat(lengths[idx],loc),(u[idx][loc],v[idx][loc])),shape=(size,size))
        D=dijkstra(graph,directed=False,indices=keep)
        assert np.isfinite(D).all() and maxabs(D[:,keep]-D[:,keep].T)<1e-10
        def solve(q):
            rhs=np.r_[q,-q,D[a,keep[b]]]
            s,err=runlp(np.r_[np.zeros(len(keep)-1),1.],lp,rhs)
            psi=np.r_[0,s.x[:-1]]
            ext=(psi[:,None]+D).min(axis=0)
            x=Z@(ext[1:]-ext[0])
            err=max(err,maxabs(psi-ext[keep]),np.max(abs(x)-cap),maxabs(m.C@x),abs(maxabs(m.G@x-q)-s.fun))
            assert err<1.e-8,err
            return max(s.fun,0.)*h,err
        return solve
    return distance,len(keep)
def energy(m,mat,q,d,cap):
    Z,P,G=mat
    idx=m.edges.copy()
    for i in range(100):
        a=sp.vstack([G,-G,Z[idx],-Z[idx]],format='csc')
        b=np.r_[d+q,d-q,cap[idx],cap[idx]]
        cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_threads=1
        cfg.tol_gap_abs=cfg.tol_gap_rel=cfg.tol_feas=1e-10
        sol=cl.DefaultSolver(P,np.zeros(Z.shape[1]),a,b,[cl.NonnegativeConeT(len(b))],cfg).solve()
        x=Z@sol.x
        err=max(abs(sol.obj_val-sol.obj_val_dual)/(1+abs(sol.obj_val)),sol.r_prim,sol.r_dual,maxabs(m.C@x),h*(maxabs(m.G@x-q)-d))
        assert str(sol.status) in ('Solved','AlmostSolved') and err<1e-7
        extra=np.setdiff1d(np.where(abs(x)>cap+1e-10)[0],idx)
        if not len(extra):break
        idx=np.r_[idx,extra]
    else:raise RuntimeError('caps')
    assert np.max(abs(x)-cap)<1e-8
    return x,err
def process7(r):
    m=Model(r);wet,_,_,alpha,_=masks(r)
    _,H,_=matrices(alpha,alpha>0);H=H[np.tile(wet,2)]
    mat=basis(m,alpha,False);factory,nkeep=bounded(m,alpha,mat[0],mat[2])
    bath=Bath(m,alpha)
    ii=np.ones(len(alpha[alpha>0]),bool);ii[m.edges]=False
    def init(z):
        p=m.P@z.ravel()
        return p,p-m.C.T@m.solve(m.C@p)
    rows=[];start=perf_counter()
    for j,(tag,z,dns,B) in enumerate(samples(r)):
        p,f0=init(z);e0=maxabs((p-f0)[m.edges]);i0=maxabs((p-f0)[ii])
        raw=h*m.Q@z[0];Q0=h*m.G@f0
        cap=np.where(ii,i0,e0);solve=None
        for name,dig,delta in [('exact',0,0.),('abs005',0,.005),('abs030',0,.03),('file1',1,.05),('file3',3,.0005),('file2',2,.005)]:
            target=raw
            if dig:
                scale=10**dig;target=np.rint(raw*scale)/scale;delta-=1.e-8
            q=(target-Q0)/h
            t,_,err=m.peak(q,delta)
            ans=np.nan
            if t<=e0+1e-10:
                if solve is None:solve=factory(cap)
                ans,err=solve(q)
                assert abs(ans-delta)>1e-10
            row=dict(**tag,case=name,terminals=nkeep,e0=e0,i0=i0,edge_min=t,delta=delta,cap_min=ans,
                both=bool(ans<delta),error=err)
            if name=='file2' and row['both']:
                x,err=energy(m,mat,q,delta/h,cap)
                f=f0+x;out=h*m.G@f
                assert np.array_equal(np.rint(out*100),np.rint(raw*100))
                rec=design[(design.i==tag['i'])&design.region.str.startswith(tag['site'])].iloc[0]
                E,_=scoring(m.s,rec,dns-z)
                row.update(edge=maxabs(x[m.edges]),inside=maxabs(x[ii]),norm=np.linalg.norm(x),speed=maxabs(f),
                     qrms=np.mean((out-h*m.Q@dns[0])**2)**.5,corner=E((H@f).reshape(2,-1)-z),error=max(err,row['error']))
                fd=init(dns)[1]
                for key in ('fit','up'):
                    w=bath.run(f,1/tag['Re'],key)[0];w0=bath.run(fd,1/tag['Re'],key)[0]
                    row['total_'+key]=100*abs(w.sum()/w0.sum()-1.)
                    row['profile_'+key]=100*np.linalg.norm(w-w0)/np.linalg.norm(w0)
            rows.append(row)
        if j%10==0:print(r,j,nkeep,round(perf_counter()-start,1),flush=True)
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:records=list(pool.map(process7,sorted(design.r.unique())))
    df=pd.DataFrame([v for pair in records for v in pair])
    df.to_csv(out/'v7_caps.csv',index=False)
    print(df.groupby(['case',df.r<.25]).both.sum())
