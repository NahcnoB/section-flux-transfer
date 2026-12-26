"""Cross-check policy decisions on full face variables, no potential reduction."""
from receiver7 import *
from scipy.optimize import linprog
def run():
    df=pd.read_csv('result/v8_policy.csv',float_precision='round_trip')
    rows=[]
    for r in sorted(design.r.unique()):
        m=Model(r)
        data=list(samples(r))
        lookup={(t['site'],t['g'],t['Re']):m.Q@ref[0] for t,_,ref,_ in data}
        # One site on each side of the feasibility limit for each radius
        # and report definition, using the closest records where available.
        for mode,D in [('all',np.eye(64)),('blocks',np.kron(np.eye(16),np.ones((1,4))/4)),('sparse',np.eye(64)[1::4])]:
            sub=df.query('r==@r and mode==@mode')
            for flag,g in sub.groupby('used'):
                a=g.loc[(g.ratio-1).abs().idxmin()]
                t,z,_,_=next(row for row in data if (row[0]['i'],row[0]['site'])==(a.i,a.site))
                p=m.P@z.ravel();f=p-m.C.T@m.solve(m.C@p)
                q=.5*sum(lookup[a.site,a.g,a.Re+s] for s in (-12.5,12.5))-m.G@f
                n=len(p);b=np.full(n,a.i0);b[m.edges]=a.e0
                A=sp.hstack([sp.vstack((sp.eye(n),-sp.eye(n))),-np.r_[b,b][:,None]],format='csr')
                F=sp.vstack((m.C,csr_matrix(D@m.G)),format='csr')
                E=sp.hstack([F,csr_matrix((F.shape[0],1))],format='csr')
                ans=linprog(np.r_[np.zeros(n),1.],A_ub=A,b_ub=np.zeros(2*n),A_eq=E,b_eq=np.r_[np.zeros(m.C.shape[0]),D@q],bounds=(None,None),method='highs-ipm',options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
                assert ans.success and (ans.fun<=1)==flag and abs(ans.fun-a.ratio)<1e-6,(a,ans.message,ans.fun)
                rows.append(dict(**t,mode=mode,cap=a.ratio,full=ans.fun,gap=abs(ans.fun-a.ratio)))
    v=pd.DataFrame(rows);v.to_csv(out/'v8_policy_check.csv',index=False);print(len(v),v.gap.max())
if __name__=='__main__':run()
