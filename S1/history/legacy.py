"""Post hoc same-original-report control. Preserve all raw predicted wet reports already at lifting.
A second post hoc control changes the target increment by the starting repair on the support."""
import numpy as np,pandas as pd
from scipy.linalg import eigh
from scipy import sparse
from report import Lift,Grid,scoring,data,results,h
def run():
    a=np.load(data/'means.npz')
    rows=[]
    for r,frame in pd.read_csv(data/'design.csv',float_precision='round_trip').groupby('r'):
        s=Grid(r)
        L=Lift(s,r)
        G=(s.obs['Q']/h)@L.H[:s.W.sum()]
        # Project the transpose of the report operator into the balance nullspace.
        Z=G.T.toarray()-L.C.T@L.lu.solve((L.C@G.T).toarray())
        S=G@Z
        assert abs(S-S.T).max()<1e-10
        w,U=eigh(S)
        assert w.min()>1e-10
        Y=(Z@U/w)@U.T
        print('lift control',r,'eigenvalue range',w.min(),w.max(),flush=True)
        assert abs(G@Y-np.eye(64)).max()<1e-9 and abs(L.C@Y).max()<1e-9
        for t in frame.itertuples(index=False):
            j=int(t.region.startswith('rear'))
            b,dns=np.split(a['a%d'%t.i][j],2,axis=0)
            base=dns-b
            B=a['d%d'%t.i][j]
            score,V=scoring(s,t,b)
            f0,z0,edge=L.start(base)
            f1=f0+Y@((s.obs['Q']/h)@(base-z0)[0])
            z1=(L.H@f1).reshape(z0.shape)
            for label,f,z,T in [('legacy',f1,z1,B),('matched',f0,z0,B-(z0-base)[:,s.ix])]:
                d0=z-base
                row=dict(i=t.i,r=r,g=t.S,Re=t.Re,site=['front','rear'][j],variant=label,
                    start=score(d0),Q0=abs(s.obs['Q']@d0[0]).max(),extra_edge=abs((f-f0)[L.ext]).max(),
                    extra_speed=abs(f-f0).max(),condition=w.max()/w.min(),
                    edge=abs((f-L.interp@base.ravel())[L.ext]).max(),peak=abs(f).max())
                for k in L.sol:
                    df,d=L.update(T,k)
                    assert abs(L.C@(f+df)).max()<1e-10
                    row[k]=score(d0+d)
                    row[k+'_min']=score(d0,L.sol[k][-1])
                    row[k+'_q']=abs(s.obs['Q']@(d0+d)[0]).max()
                if label=='legacy':assert max(row['Q0'],row['fixed_q'])<1.e-10
                row['gain']=row['fixed']-row['free']
                rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(results/'report_legacy.csv',index=False)
    print(df.groupby(['variant','site','r'])[['start','free','fixed','gain','free_min','fixed_min','extra_edge','edge','extra_speed','peak']].median().to_string())
if __name__=='__main__':run()
