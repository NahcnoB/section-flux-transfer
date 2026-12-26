"""Exploratory six-stencil audit of full and central report LPs.
Run with check_start.py in the same directory:
  python -B check_stencils.py S1 S1/result/report_edge.csv --output stencils.csv

Patterns of nonzero coefficients were found AFTER inspection of this archive.
Only the retained indices, internal zero pattern, grid and geometry determine
each coefficient. The six lower bounds are valid without a reference velocity,
but their sharpness beyond these cases is not established. No LP or target
values are used to form the weights in this script.

For column j and a balanced face change f, let d_j=Delta Q_j/h and let
x_j=Delta F_j/h be the left vertical station change. Write
w_j=Delta v_{bottom,j} - Delta v_{top,j}. Summed balance implies
x_{j+1}-x_j = w_j. With the staggered report mismatch matrix R,
2d_j = x_j + x_{j+1} + (R f)_j, so
d = x_0 1 + A w + R f/2.
A is lower triangular with 1/2 on the diagonal and ones below it.
For sum(y)=0, R.T@y=0 and 2 norm(A.T@y,1)=1,
abs(y.T@d) <= max(abs(f_edge)).
Neither small interior speeds nor a compact correction are assumed.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from check_start import masks, matrices, balanced_start, n, nc, maxabs

# Inclusive first and last column for y; internal zeros of A.T@y.
# Patterns were identified by maximizing y.T@d over the dual family above,
# separately per record, after the direct numerical comparisons.
patterns={
    .25: ((22,26,(23,24,25)), (20,23,(22,))),
    .375: ((18,20,(19,)), (18,26,(19,20,21,23,24,25))),
    .5: ((20,23,()), (21,28,(25,))),
}

# Explicit weights at the retained zero-based column indices. The function
# weights() independently recomputes them before looking at any archived field.
explicit={
    .25: ((-.5,1.,-1.,1.,-.5),
          (.18430427516550107,.13139144966899619,-.6313914496689945,
           .31569572483449737)),
    .375: ((-.5,1.,-.5),
           (-.15192451450633915,.3038490290126786,-.3038490290126787,
            .30384902901267874,.19615097098731746,-.6961509709873137,
            .6961509709873134,-.6961509709873134,.3480754854936566)),
    .5: ((-.29733583859705603,.13240114952571602,.12720521673973662,
           .037729472331603404),
         (-.06772495870278375,-.06506716959284442,-.019299129687989337,
          .1155430135126574,.07309648894192015,.03774692160509026,
          -.03774692160509019,-.036548244470960146)),
}


def operators(r):
    wet,_,_,alpha,_=masks(r)
    au=alpha[:n*(n+1)].reshape(n,n+1)
    av=alpha[n*(n+1):].reshape(n+1,n)
    assert (av[[0,-1]]==1.).all() and (au[:,[0,-1]]==1.).all()
    active=alpha>0
    D,H,_=matrices(alpha,active)
    q=(np.arange(n)[:,None]==(np.flatnonzero(wet)%n)[None,:]).astype(float)
    G=q@H[:nc][wet]
    # X and W return station sums and bottom-minus-top from active speeds.
    ids=np.full(alpha.shape,-1)
    ids[active]=np.arange(active.sum())
    idu=ids[:au.size].reshape(au.shape)
    idv=ids[au.size:].reshape(av.shape)
    X=np.zeros((n+1,active.sum()))
    jj,kk=np.where(au>0)
    X[kk,idu[jj,kk]]=au[jj,kk]
    W=np.zeros_like(G)
    W[np.arange(n),idv[0]]=1.
    W[np.arange(n),idv[-1]]=-1.
    # R uses the individual coefficients chi-alpha on open vertical faces.
    # A closed velocity node has no column in these matrices.
    R=np.zeros_like(G)
    chi=wet.reshape(n,n)
    for k in (0,1):
        a=au[:,k:k+n]
        idx=idu[:,k:k+n]
        j,i=np.where(a>0)
        R[i,idx[j,i]]=chi[j,i]-a[j,i]
    assert maxabs(2*G-X[:-1]-X[1:]-R)<1e-13
    # Check the exact matrix identity with imbalance retained explicitly.
    # L maps active face speeds to the sum of signed imbalances in each column.
    L=(np.arange(n)[:,None]==(np.arange(nc)%n)[None,:]).astype(float)@D
    assert maxabs(X[1:]-X[:-1]-W-L)<1e-13
    A=np.tril(np.ones((n,n)),-1)+.5*np.eye(n)
    assert maxabs(G-X[[0]]-A@(W+L)-R/2)<1e-13
    return wet,alpha,q,R,A,G,W,L,D,idu,idv


def weights(r,R,A,G,W,L):
    rows=[]
    for j,(start,stop,zeros) in enumerate(patterns[r]):
        ind=np.arange(start,stop+1)
        # Unknowns are y[start:stop+1]. Require the sum to vanish and
        # eliminate every active vertical face coefficient in R.T@y.
        B=np.vstack((np.ones((1,n)),R.T,A.T[list(zeros)]))[:,ind]
        B=B[np.any(B!=0,axis=1)]
        _,s,Vt=np.linalg.svd(B,full_matrices=True)
        rank=np.count_nonzero(s>1.e-10)
        assert rank==len(ind)-1 and s[rank-1]>1.e-7
        if len(s)>rank:assert s[rank]<1.e-12
        y=np.zeros(n)
        y[ind]=Vt[-1]
        y/=2*np.linalg.norm(A.T@y,ord=1)
        # Orient the first entry consistently. Its sign has no effect on the bound.
        if (y[start]>0)!=(r==.25 and j==1):y=-y
        if explicit:
            printed=np.array(explicit[r][j])
            assert len(printed)==len(ind)
            assert maxabs(y[ind]-printed)<1.e-13
            y[ind]=printed
        z=A.T@y
        residual=max(abs(y.sum()),maxabs(R.T@y),abs(2*np.linalg.norm(z,1)-1.),
                     maxabs(y@G-z@(W+L)))
        assert residual<1.e-12
        assert maxabs(z[list(zeros)])<1.e-13
        print(f'  columns {start}..{stop}, nullity={len(ind)-rank}, '
              f'min nonzero singular value={s[rank-1]:.6g}, residual={residual:.3g}')
        print(f'  y={y[ind].tolist()}')
        print(f'  A.T@y={z[ind].round(10).tolist()}')
        rows.append(y)
    return np.vstack(rows)


def counterexample(Y,R,A,G,W,L,D,idu,idv):
    # Unit inflow at bottom cell 30, flow across to 31, out of its bottom.
    # Every cell balances. All six local stencils miss the resulting defect.
    f=np.zeros(G.shape[1])
    active=[idv[0,30],idu[0,31],idv[0,31]]
    assert min(active)>=0
    f[active]=[1.,1.,-1.]
    d=G@f
    assert maxabs(D@f)==0 and maxabs(Y@d)==0
    assert np.array_equal(np.flatnonzero(d),[30,31])
    # A different two-column stencil gives a strictly positive bound.
    y=np.zeros(n)
    y[29:31]=[-.5,.5]
    z=A.T@y
    assert maxabs(R.T@y)==0 and 2*sum(abs(z))==1 and y.sum()==0
    assert maxabs(y@G-z@(W+L))==0 and y@d==.25
    print('  synthetic case: both archive bounds zero, columns 29..30 give 0.25')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('s1',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    independent={}
    # Geometry only. No input field or LP file is opened until every stencil
    # has been computed, verified and normalized.
    for r in patterns:
        print(f'rho={r}')
        wet,alpha,q,R,A,G,W,L,D,idu,idv=operators(r)
        Y=weights(r,R,A,G,W,L)
        counterexample(Y,R,A,G,W,L,D,idu,idv)
        independent[r]=wet,alpha,q,Y
    design=pd.read_csv(args.s1/'data/design.csv')
    records=[]
    with np.load(args.s1/'data/means.npz',allow_pickle=False) as a:
        for r,df in design[design.r>=.25].groupby('r'):
            wet,alpha,q,Y=independent[r]
            fields=np.stack([a[f'a{t.i}'][int(t.region.startswith("rear"))]
                             for t in df.itertuples()],axis=2)
            b,truth=(u.reshape(-1,len(df)) for u in np.split(fields,2))
            (shift,_),_,_,_=balanced_start(alpha,truth-b,wet)
            defects=-q@shift[:wet.sum()]
            vals=np.abs(Y@defects)
            records.append(pd.DataFrame(dict(i=df.i.to_numpy(),
              site=df.region.str.split('_').str[0].to_numpy(),r=r,
              first=vals[0],second=vals[1],lower=vals.max(axis=0),
              winner=1+vals.argmax(axis=0),margin=abs(vals[0]-vals[1]))))
    scores=pd.concat(records)
    report=pd.read_csv(args.report,float_precision='round_trip')
    if 'scope' not in report:report['scope']='all'
    test=report[report.scope.isin(['all','inner'])].merge(
         scores,on=['i','site','r'],validate='many_to_one')
    assert len(test)==210*test.scope.nunique()
    test['lower_gap']=test.min_peak-test.lower
    test['upper_gap']=test.feasible_peak-test.lower
    test['err']=test[['lower_gap','upper_gap']].abs().max(axis=1)
    print(test.groupby(['scope','r','site','winner']).size().to_string())
    print(test.groupby('scope').agg(dict(err='max',margin='min')).to_string())
    assert test.err.max()<1.e-8
    assert test.margin.min()>1.e-8
    if args.output:test.to_csv(args.output,index=False)
    print('PASS. The larger of the two local bounds per radius meets the LP '
          'witness within numerical tolerance on the stated sample.')


if __name__=='__main__':main()
