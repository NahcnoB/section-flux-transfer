"""Exploratory feasibility check. Cost of retaining raw wet reports at the boundary.
Compute the least peak change from the balanced mean's edge flows, allowing
arbitrary interior face changes. Check feasibility and dual bounds on every record.
"""
from report import Lift,Grid,scoring,data,results,h
from scipy.linalg import eigh
from scipy.optimize import linprog
import numpy as np,pandas as pd
def run():
    a=np.load(data/'means.npz')
    rows=[]
    for r,frame in pd.read_csv(data/'design.csv',float_precision='round_trip').groupby('r'):
        if r<.25:continue
        s=Grid(r)
        L=Lift(s,r)
        G=(s.obs['Q']/h)@L.H[:s.W.sum()]
        whole=G
        for mode in ('all','outer','inner','dns'):
            cols={'outer':np.r_[0:16,48:64],'inner':np.r_[16:48]}.get(mode,np.arange(64))
            G=whole[cols]
            Z=G.T.toarray()-L.C.T@L.lu.solve((L.C@G.T).toarray())
            S=G@Z
            Y=np.linalg.solve(S.T,Z.T).T
            n=L.ext.sum()
            P=np.zeros((L.C.shape[1],n))
            P[L.ext]=np.eye(n)
            P-=L.C.T@L.lu.solve(L.C[:,L.ext].toarray())
            # P = orthogonal projection of the edge selectors onto ker(C,G).
            P-=Y@(G@P)
            assert max(abs(G@P).max(),abs(L.C@P).max())<1e-9
            D=P[L.ext]
            assert abs(P.T@P-D).max()<1e-9
            w,U=eigh(D)
            keep=w>1e-9
            assert max(abs(w[~keep]))<1e-11 and min(w[keep])>1e-7
            W=U[:,~keep].T
            extend=(P@U[:,keep]/w[keep])@U[:,keep].T
            print(r,'edge restrictions',len(W),'min retained eigenvalue',min(w[keep]),flush=True)
            Aeq=np.c_[W,np.zeros(len(W))]
            I=np.eye(n)
            Aub=np.c_[np.vstack([I,-I]),-np.ones(2*n)]
            for t in frame.itertuples(index=False):
                j=int(t.region.startswith('rear'))
                b,dns=np.split(a['a%d'%t.i][j],2,axis=0)
                base=dns-b
                if mode=='dns':base=dns
                f,z,_=L.start(base)
                rhs=(s.obs['Q']/h)@(base-z)[0]
                ref=Y@rhs[cols]
                target=W@ref[L.ext]
                # z_edge lies in the attainable affine space iff W z_edge = target.
                o=linprog(np.r_[np.zeros(n),1.],Aub,np.zeros(2*n),Aeq,target,bounds=(None,None),
                          method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
                assert o.success
                dev=o.x[:-1]
                dual=o.eqlin.marginals
                dual/=max(1.,np.linalg.norm(W.T@dual,1))
                lb=target@dual
                witness=ref+extend@(dev-ref[L.ext])
                gap=max(abs(witness[L.ext]))-lb
                err=max(abs(L.C@witness).max(),abs(G@witness-rhs[cols]).max(),abs(witness[L.ext]-dev).max())
                assert max(err,abs(gap))<1e-8 and (mode!='all' or lb>1e-6)
                rows.append(dict(i=t.i,scope=mode,site=['front','rear'][j],r=r,g=t.S,Re=t.Re,
                          restrictions=len(W),min_peak=lb,feasible_peak=max(abs(witness[L.ext])),
                          peak_l2_solution=max(abs(ref[L.ext])),min_rms=np.linalg.norm(target)/np.sqrt(n),
                          error=err,gap=gap,interior_peak=max(abs(witness[~L.ext]))))
    df=pd.DataFrame(rows)
    # The minimum is unique but individual LP witnesses can differ across solvers.
    df.drop(columns='interior_peak').to_csv(results/'report_edge.csv',index=False)
    print(df.groupby(['scope','site','r'])[['min_peak','peak_l2_solution','min_rms','interior_peak']].median())
    print(df.query("scope=='all'")[['min_peak','error','gap','interior_peak']].agg(['min','max','median']))
if __name__=='__main__':run()
