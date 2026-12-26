"""Additional checks. Construct a separate incidence matrix, compare projections by sparse LSMR, 
and attain the two diagnostic static optima using minimum-norm exterior completions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg,sparse
from scipy.sparse.linalg import lsmr
from analysis import Grid,h
from divcontrol import Control


def balances(s):
    y,x=np.nonzero(s.W)
    n=len(y)
    ix=np.flatnonzero(s.ix)
    # Enumerate faces exactly once. Outflow at the left/lower cell,
    # inflow at the right/upper cell. Fluxes are normalized by h.
    grid=np.full(s.W.shape,-1,dtype=int)
    grid[y,x]=np.arange(n)
    rows=[];cols=[];weights=[]
    for k,(left,right) in enumerate(((grid[:,:-1],grid[:,1:]),(grid[:-1],grid[1:]))):
        ok=(left>=0)&(right>=0)
        for sign,p in [(1,left[ok]),(-1,right[ok])]:
            for q in [left[ok],right[ok]]:
                rows.append(p)
                cols.append(n*k+q)
                weights.append(sign*.5*np.ones(len(p)))
    A=sparse.csr_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),shape=(n,2*n))
    A=A[:,np.r_[ix,n+ix]]
    A.eliminate_zeros()
    sums=sparse.csr_matrix((np.ones(n),(x,np.arange(n))),shape=(64,n))
    empty=sparse.csr_matrix((1,len(ix)))
    F=s.obs['F'][:,ix]/h
    T=sparse.vstack([F,empty])-sparse.vstack([empty,F])
    assert (sums@A-sparse.hstack([T,0*T])).nnz==0
    return A[A.getnnz(axis=1)>0]


def run():
    samples=pd.read_csv('data/design.csv',float_precision='round_trip')
    z=pd.read_csv('result/divcontrol.csv',float_precision='round_trip').set_index(['i','site','method'])
    arrays=np.load('data/means.npz')
    checks=[]
    for r,x in samples.groupby('r'):
        s=Grid(r)
        op=Control(s)
        A=balances(s)
        assert (A-op.D).nnz==0
        corner=op.corner
        loc=op.local()
        estimates=[]
        for rec in x.itertuples():
            j=int(rec.region.startswith('rear'))
            estimates.append(arrays['a%d'%rec.i][j,:2,s.c].T.ravel())
        E=np.array(estimates).T
        for name in ['D','DQ']:
            U=op.U if name=='D' else np.column_stack((op.U,op.V))
            C=A if name=='D' else sparse.vstack((A,op.Q),format='csr')
            # Check both sites at the first case of each radius independently.
            projection_error=0.
            for B in arrays['d%d'%x.i.iloc[0]]:
                b=B.ravel()
                fit=lsmr(C.T,b,atol=1.e-15,btol=1.e-15,maxiter=10000)
                assert fit[1] in [1,2,4,5]
                d=b-C.T@fit[0]
                projection_error=max(projection_error,np.max(abs(d-op.apply(B)[name][:,s.ix].ravel())))
            assert projection_error<1.e-10
            G=loc[name]
            Z=np.empty((U.shape[0],E.shape[1]))
            Z[corner]=E-G.T@(G@E)
            Z[~corner],_,_,_=linalg.lstsq(U[~corner].T,-U[corner].T@Z[corner],cond=1.e-10,lapack_driver='gelsd')
            residual=max(abs((C@Z).ravel()))
            assert residual<1.e-10
            mismatch=0.
            for j,rec in enumerate(x.itertuples()):
                T=900 if rec.i<210 else 1
                b=E[:,j]
                d=Z[corner,j]
                score=np.sqrt(1.e4/rec.N*(rec.ss+T*h*h*d@(d-2*b)))
                truth=z.loc[(rec.i,rec.region.split('_')[0],name),'static']
                mismatch=max(mismatch,abs(score-truth))
            assert mismatch<1.e-8
            checks.append(dict(r=r,method=name,lsmr_max=projection_error,
              completion_max=np.max(abs(Z[~corner])),row_max=residual,score_max=mismatch))
    y=pd.DataFrame(checks)
    y.to_csv(Path('result')/'divcheck.csv',index=False)
    print(y.to_string(index=False))
    print('PASS. Exact telescoping, LSMR projections and static completions checked.')


if __name__=='__main__':
    run()
