"""Maximize the weighted lower bound, without selecting supports by observed performance.
This family was investigated after seeing the programs on the full grid."""
from scipy.optimize import linprog
from check_stencils import *
def run():
    refs=pd.read_csv('result/report_edge.csv',float_precision='round_trip')
    records=[]
    design=pd.read_csv('data/design.csv')
    with np.load('data/means.npz') as archive:
        for r,df in design.query('r>=.25').groupby('r'):
            wet,alpha,q,R,A,G,W,L,D,idu,idv=operators(r)
            Y=weights(r,R,A,G,W,L)
            cols=R[:,np.max(abs(R),axis=0)>0]
            eq=np.vstack((np.ones(n),cols.T))
            eq=np.c_[eq,np.zeros_like(eq)]
            ub=np.vstack((np.c_[A.T,-np.eye(n)],np.c_[-A.T,-np.eye(n)],np.r_[np.zeros(n),2*np.ones(n)]))
            fields=np.stack([archive[f'a{t.i}'][int(t.region.startswith('rear'))]for t in df.itertuples()],axis=2)
            b,truth=(u.reshape(-1,len(df))for u in np.split(fields,2))
            (shift,_),_,_,_=balanced_start(alpha,np.c_[truth-b,truth],wet)
            for scope,block in zip(['all','dns'],np.split(shift,2,axis=1)):
                defects=-q@block[:wet.sum()]
                for t,d in zip(df.itertuples(),defects.T):
                    sol=linprog(-np.r_[d,np.zeros(n)],A_ub=ub,b_ub=np.r_[np.zeros(2*n),1.],
                        A_eq=eq,b_eq=np.zeros(len(eq)),bounds=(None,None),method='highs',
                        options={'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})
                    assert sol.success
                    y=sol.x[:n]
                    assert max(abs(y.sum()),maxabs(cols.T@y),2*np.linalg.norm(A.T@y,1)-1.)<1.e-9
                    records.append(dict(i=t.i,site=t.region.split('_')[0],scope=scope,
                                        weighted=abs(y@d),local=max(abs(Y@d))))
    z=refs.merge(pd.DataFrame(records),on=['i','site','scope'],validate='1:1')
    assert len(z)==420 and (z.weighted+1.e-8>=z.local).all() and (z.weighted<=z.feasible_peak+1.e-8).all()
    for k in ['weighted','local']:
        z[k+'_gap']=z.feasible_peak-z[k]
        print(k,z.groupby('scope')[k+'_gap'].agg(['min','median','max',lambda a:sum(abs(a)<1e-8)]))
    z[['i','site','r','scope','weighted','local','weighted_gap','local_gap']].to_csv('result/report_weights.csv',index=False)
if __name__=='__main__':run()
