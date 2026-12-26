"""Independent verification of selected fixed-edge minima. Change variables
from x, t to x/t, 1/t. This is used only when zero flow change is infeasible.
Six nonzero cases at g=4 and Re=100 (two predictions and four DNS controls)."""
from sections6 import *
from scipy import sparse as sp
def audit():
    compare=pd.read_csv(out/'v6_internal.csv',float_precision='round_trip')
    selected=compare.query('g==4 and Re==100 and peak>1.e-8')
    assert len(selected)==6
    rows=[]
    for r in sorted(design.r.unique()):
        m=Model(r)
        keep=np.ones(m.C.shape[1],bool);keep[m.edges]=False
        C=m.C[:,keep];G=sp.csr_matrix(m.G[:,keep])
        k=C.shape[1];cost=np.r_[np.zeros(k),-1.]
        E=sp.hstack([C[:-1],sp.csc_matrix((C.shape[0]-1,1))])
        for tag,base,dns,B in samples(r):
            for row in selected[(selected.i==tag['i'])&(selected.site==tag['site'])].itertuples():
                q=m.K@(base if row.variant=='base' else dns).ravel()
                eps=row.delta/h
                assert maxabs(q)>eps+1.e-8
                D=sp.hstack([sp.vstack([G,-G]),-np.r_[q+eps,-q+eps][:,None]])
                bnd=np.tile([-1.,1.],(k+1,1))
                bnd[-1]=[0.,np.inf]
                res=linprog(cost,A_ub=D,b_ub=np.zeros(2*n),A_eq=E,b_eq=np.zeros(E.shape[0]),
                    bounds=bnd,method='highs-ds',options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
                assert res.success,res.message
                peak=1/res.x[-1];x=res.x[:-1]*peak
                check=max(maxabs(C@x),maxabs(G@x-q)-eps,abs(maxabs(x)-peak),abs(peak-row.peak))
                assert check<1.e-8
                print(r,row.variant,peak,check,flush=True)
                rows.append(dict(**tag,variant=row.variant,peak=peak,score=row.peak,error=check))
    table(rows,'full_inside')
if __name__=='__main__':audit()
