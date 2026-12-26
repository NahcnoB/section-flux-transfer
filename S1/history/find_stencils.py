"""Reproduce exploratory discovery of the short supports on this archive.

Usage: python -B find_stencils.py PATH_TO_S1
Keep check_stencils.py and check_start.py alongside. This script does not use
the predefined support patterns or weights. It requires only the aperture and
report operators and the archived means. The script solves a new maximization
per record; different solvers could select different maximizers in a tie.
Use check_stencils.py itself for the field-independent coefficient construction
once the six patterns have been fixed.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from check_start import balanced_start, n, maxabs
from check_stencils import operators


def discover(R,A,d):
    # Maximize d.T@y subject to sum(y)=0, R.T@y=0, 2||A.T@y||_1 <=1.
    # The feasible set is symmetric in y. Absolute value in the objective
    # therefore gives the same maximum. Drop identically zero equations.
    basis=np.vstack((np.ones(n),R.T[np.any(R.T!=0,axis=1)]))
    aeq=np.hstack((basis,np.zeros_like(basis)))
    aub=np.vstack((np.hstack((A.T,-np.eye(n))),np.hstack((-A.T,-np.eye(n))),
                   np.r_[np.zeros(n),2*np.ones(n)]))
    sets=Counter()
    for delta in d.T:
        optimum=linprog(-np.r_[delta,np.zeros(n)],
                         A_ub=aub,b_ub=np.r_[np.zeros(2*n),1.],
                         A_eq=aeq,b_eq=np.zeros(len(aeq)),bounds=(None,None),
                         method='highs',options={'dual_feasibility_tolerance':1e-10,
                                                 'primal_feasibility_tolerance':1e-10})
        assert optimum.success
        y=optimum.x[:n]
        z=A.T@y
        assert max(maxabs(basis@y),abs(2*sum(abs(z))-1))<1e-8
        support=np.flatnonzero(abs(y)>1.e-8)
        first,last=int(support.min()),int(support.max())
        assert np.array_equal(support,np.arange(first,last+1))
        zeros=tuple(int(j) for j in support if abs(z[j])<1.e-8)
        sets[(first,last,zeros)]+=1
    return sets


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('s1',type=Path)
    args=p.parse_args()
    design=pd.read_csv(args.s1/'data/design.csv')
    with np.load(args.s1/'data/means.npz',allow_pickle=False) as a:
        for r,df in design[design.r>=.25].groupby('r'):
            wet,alpha,q,R,A,*_=operators(r)
            fields=np.stack([a[f'a{t.i}'][int(t.region.startswith("rear"))]
                             for t in df.itertuples()],axis=2)
            b,truth=(u.reshape(-1,len(df)) for u in np.split(fields,2))
            (shift,_),_,_,_=balanced_start(alpha,truth-b,wet)
            defects=-q@shift[:wet.sum()]
            groups=discover(R,A,defects)
            print('rho',r,'(first, last, internal zeros of A.T@y), count')
            for shape,count in groups.most_common():print(shape,count)


if __name__=='__main__':main()
