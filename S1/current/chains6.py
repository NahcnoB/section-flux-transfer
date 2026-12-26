"""Closed form threshold via adjacent pairs. No SVD is used to find the weights.
After deriving the weights we check them against both the span and the optimizations.
Each output row of v6_chain_weights contains one nondimensional coefficient.
"""
from sections6 import *
def constraints(R):
    n=len(R);forced=np.zeros(n,dtype=bool)
    links=[[] for _ in range(n)]
    for col in R.T:
        ids=np.flatnonzero(abs(col)>1.e-12)
        if not len(ids):continue
        if len(ids)==1:
            forced[ids[0]]=True
        else:
            i,j=ids;assert j==i+1
            links[i].append(-col[i]/col[j])
    modes=[];i=0
    while i<n:
        w=np.zeros(n);w[i]=1.;ok=not forced[i]
        while links[i]:
            w[i+1]=w[i]*links[i][0]
            if maxabs(np.array(links[i])-links[i][0])>1e-10:ok=False
            i+=1;ok=ok and not forced[i]
        if ok:modes.append(w/np.linalg.norm(w,1))
        i+=1
    return np.array(modes)
def run():
    summaries=[];coefs=[];tests=[]
    ref=pd.read_csv(out/'v6_cases.csv',float_precision='round_trip')
    relative=pd.read_csv(out/'v6_limits.csv',float_precision='round_trip')
    rng=np.random.default_rng(551021)
    for r in sorted(design.r.unique()):
        m=Model(r);W=constraints(m.R)
        size=(W!=0).sum(axis=1)
        assert len(W)+m.B.shape[1]==n and maxabs(W@m.R)<1e-10
        assert maxabs(W@m.B)<1e-10 and ((W!=0).sum(axis=0)<=1).all()
        print(r,len(W),np.unique(size,return_counts=True),flush=True)
        for k,w in enumerate(W):
            for j in np.flatnonzero(w):
                coefs.append(dict(r=r,mode=k,j=j,weight=w[j],size=size[k]))
        bank=list(samples(r))
        lookup={(tag['site'],tag['g'],tag['Re']):dns for tag,_,dns,_ in bank}
        for tag,base,dns,B in bank:
            for name,z in variants(m,tag,base,dns,B,lookup):
                q=m.K@z.ravel()
                bound=h*abs(W@q);k=np.argmax(bound)
                v=bound[k]
                # Explicit optimal residual on each disjoint component.
                err=(W@q)@np.sign(W)
                assert maxabs(W@(q-err))<1.e-10 and abs(h*maxabs(err)-v)<1.e-10
                assert maxabs(q-err-m.B@(m.B.T@(q-err)))<1.e-10
                row=ref[(ref.i==tag['i'])&(ref.site==tag['site'])&(ref.variant==name)]
                delta=row.fixed_delta.item()
                assert abs(delta-v)<1.e-9
                locked=bound[size==1].max()
                summaries.append(dict(**tag,variant=name,threshold=v,locked=locked,
                    gap=v-locked,mode=k,first=np.flatnonzero(W[k])[0],last=np.flatnonzero(W[k])[-1],
                    size=size[k],error=abs(delta-v)))
                if name in ('base','dns'):
                    req=abs(m.Q@z[0])
                    value=max(abs(W@q)/(abs(W)@req))
                    t=relative[(relative.i==tag['i'])&(relative.site==tag['site'])&(relative.variant==name)]
                    assert abs(value-t.relative.item())<1e-9
        # Selected sections and nonuniform tolerances on synthetic discrepancies.
        for case in range(40):
            keep=rng.random(n)<[.25,.5,.75,1.][case%4]
            req=rng.uniform(.25,2.,size=n)
            q=rng.normal(size=n)
            active=(W[:,~keep]==0).all(axis=1)
            val=max(abs(W[active]@q)/(abs(W[active])@req),default=0.)
            T=m.B[keep]; d=req[keep]
            A=np.c_[np.vstack([T,-T]),-np.tile(d,2)]
            A=np.vstack([A,np.r_[np.zeros(T.shape[1]),-1.]])
            lp,er=runlp(np.r_[np.zeros(T.shape[1]),1.],A,np.r_[q[keep],-q[keep],0.])
            assert abs(val-lp.fun)<1.e-9
            tests.append(dict(r=r,case=case,sections=keep.sum(),threshold=val,lp=lp.fun,error=abs(val-lp.fun)))
    result=table(summaries,'chains')
    table(coefs,'chain_weights');table(tests,'chain_tests')
    assert len(result)==len(ref)
    print('max gap from LP',result.error.max(),'minimax error in random tests',max(t['error'] for t in tests))
    a=result.query('variant=="base" or variant=="dns"')
    print(a.groupby(['variant','r']).gap.agg(['max',lambda s:sum(s>1.e-8)]))
    print(result.query('variant=="base"').sort_values('gap').tail(2).to_string(index=False))
if __name__=='__main__':run()
