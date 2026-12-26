"""Internal minimax repair. Eliminate all graph potentials absent from reports.
A full extension and all cell balances are checked case by case."""
from sections6 import *
from scipy import sparse as sp
from scipy.sparse.csgraph import dijkstra
from check_start import pos,neg,verts,masks
def reduce(m):
    _,_,_,alpha,_=masks(m.r)
    free=(alpha>0)&internal
    count,lab=connected_components(sp.coo_matrix((np.ones(sum(~free)),(pos[~free],neg[~free])),
        shape=(verts.size,verts.size)),directed=False)
    # Each interior balanced change is a difference of potentials divided by aperture.
    nz=alpha>0
    u,v=lab[pos[nz]],lab[neg[nz]]
    ii=np.arange(len(u))
    Z=csr_matrix((np.r_[1/alpha[nz],-1/alpha[nz]],(np.tile(ii,2),np.r_[u,v])),shape=(len(u),count))
    Z.eliminate_zeros()
    assert maxabs((m.C@Z).data)<1e-12 and Z[m.edges].nnz==0
    assert count-1==free.sum()-m.C.shape[0]+1
    pairs={}
    for i,j,d in zip(u,v,alpha[nz]):
        if i==j:continue
        for key in [(i,j),(j,i)]:pairs[key]=min(d,pairs.get(key,10.))
    graph=csr_matrix((list(pairs.values()),tuple(zip(*pairs))),shape=(count,count))
    A=m.G@Z
    keep=np.flatnonzero(np.max(abs(A),axis=0)>1.e-11)
    dist=dijkstra(graph,indices=keep,directed=False)
    assert np.isfinite(dist).all() and maxabs(A.sum(axis=1))<1.e-10
    a,b=np.where(~np.eye(len(keep),dtype=bool))
    edges=np.c_[np.eye(len(keep))[a,1:]-np.eye(len(keep))[b,1:],-dist[a,keep[b]]]
    B=A[:,keep[1:]]
    limits=np.vstack((np.c_[B,np.zeros(n)],np.c_[-B,np.zeros(n)],edges))
    def best(q,tol):
        s,err=runlp(np.r_[np.zeros(len(keep)-1),1.],limits,np.r_[tol+q,tol-q,np.zeros(len(a))])
        t=s.fun
        vec=np.r_[0,s.x[:-1]]
        # Minimum of cones gives an extension to the discarded potentials.
        allpsi=(vec[:,None]+t*dist).min(axis=0)
        x=Z@allpsi
        error=max(err,maxabs(allpsi[keep]-vec),maxabs(m.C@x),maxabs(x[m.edges]),
                  maxabs(m.G@x-q)-tol,abs(maxabs(x)-t))
        assert error<1e-8
        return t,error
    return best,len(keep)
def run():
    repairs=pd.read_csv(out/'v6_repairs.csv',float_precision='round_trip')
    data=repairs.query('(variant=="base" and scale=="example") or (variant=="dns" and scale=="control")')
    rows=[]
    for r in sorted(design.r.unique()):
        m=Model(r)
        solve,terminals=reduce(m)
        for tag,base,dns,B in samples(r):
            pair=data[(data.i==tag['i'])&(data.site==tag['site'])]
            for row in pair.itertuples():
                q=m.K@(base if row.variant=='base' else dns).ravel()
                tol=row.delta/h
                if maxabs(q)<=tol+1e-10:
                    t=error=0.
                else:
                    t,error=solve(q,tol)
                assert error<1.e-8 and t<=row.peak+1e-8
                rows.append(dict(**tag,variant=row.variant,delta=row.delta,peak=t,local=row.peak,terminals=terminals,error=error))
        print(len(rows),'complete',flush=True)
    assert len(rows)==len(data)
    table(rows,'internal')
if __name__=='__main__':run()
