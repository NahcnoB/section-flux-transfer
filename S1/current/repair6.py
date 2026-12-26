"""A constructive, local upper bound on the internal face change at fixed edges.
This is a supplementary analysis of the cases that pass the feasibility test.
Only four-face cycles with nonzero section changes are allowed in this step.
No minimum over arbitrary interior velocities is claimed for this construction."""
from sections6 import *
def make():
    rows=[];margins=[]
    read=lambda key:pd.read_csv(out/('v6_'+key+'.csv'),float_precision='round_trip')
    cases=read('cases')
    tol=cases.query('variant=="dns" and r>=.25').fixed_delta.max()
    lookup=cases.set_index(['i','site','variant'])
    for r in sorted(design.r.unique()):
        m=Model(r)
        wet,alpha,_,R,A,G,W,L,D,U,V=operators(r)
        a,b=np.indices((n-1,n-1)).reshape(2,-1)
        edges=np.array([U[a,b+1],V[a+1,b+1],U[a+1,b+1],V[a+1,b]])
        e=edges[:,(edges>=0).all(axis=0)]
        Z=csc_matrix((np.repeat([1.,1.,-1.,-1.],e.shape[1])/alpha[alpha>0][e.ravel()],
                      (e.ravel(),np.tile(np.arange(e.shape[1]),4))),shape=(G.shape[1],e.shape[1]))
        Z=Z[:,np.max(abs(G@Z),axis=0)>1e-12]
        assert maxabs((D@Z).data)<1.e-10 and Z[m.edges].nnz==0
        M=Z.toarray();M=M[np.any(M!=0,axis=1)]
        assert np.linalg.matrix_rank(G@Z)==m.B.shape[1]
        M=np.vstack([M,-M]); N=np.vstack([G@Z,-G@Z])
        ub=np.vstack([np.c_[M,-np.ones(len(M))],np.c_[N,np.zeros(len(N))]])
        cost=np.r_[np.zeros(Z.shape[1]),1.]
        for tag,base,dns,B in samples(r):
            for variant,w in [('base',base),('dns',dns)]:
                q=m.K@w.ravel()
                key=(tag['i'],tag['site'],variant)
                exact=lookup.loc[key].fixed_delta
                for name,d in [('control',tol),('example',.005),('own',exact)]:
                    if exact>d+1.e-10:continue
                    if maxabs(q)*h<=d+1e-11:
                        inc=np.zeros(G.shape[1]);er=0.
                    else:
                        s,er=runlp(cost,ub,np.r_[np.zeros(len(M)),d/h+q,d/h-q])
                        inc=Z@s.x[:-1]
                        assert abs(s.fun-maxabs(inc))<1e-8
                    post=h*maxabs(G@inc-q)
                    err=max(er,maxabs(D@inc),maxabs(inc[m.edges]),post-d)
                    assert err<1.e-8
                    rows.append(dict(**tag,variant=variant,scale=name,delta=d,initial=h*maxabs(q),final=post,
                                cycles=Z.shape[1],peak=maxabs(inc),used=sum(abs(inc)>1e-9),error=err))
    table(rows,'repairs')
if __name__=='__main__':make()
