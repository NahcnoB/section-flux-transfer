"""Sparse LP audit for three boundary witnesses, one per primary radius.

Usage (with check_start.py in the same directory):
    python -B check_edge_lp.py PATH_TO_S1 PATH_TO_S1/result/report_edge.csv

This direct formulation uses every active normal speed as an unknown, without
eliminating any interior velocity or reducing the constraints to the edges.
The primary front cases have fixed g=4, Re=100. Geometry and balanced starts
come from the independent dual-vertex calculation in check_start.py. This is
a feasibility test with no limits on interior velocities or the support.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.optimize import linprog
from check_start import masks, matrices, balanced_start, internal, nc, n, h, maxabs


def solve(r,pred):
    wet,_,_,alpha,_=masks(r)
    active=alpha>0
    D,H,_=matrices(alpha,active)
    D=D[D.getnnz(axis=1)>0]
    # Wet-section rows in units of h. The common factor h cancels.
    U=sp.csr_matrix((np.ones(wet.sum()),(np.arange(nc)[wet]%n,
                      np.flatnonzero(wet))),shape=(n,nc))
    G=U@H[:nc]
    q=U[:,wet]@pred[:wet.sum()]
    _,_,(f0,_),_=balanced_start(alpha,pred[:,None],wet)
    f0=f0[:,0]
    # E extracts the patch edge velocities. One scalar t bounds the
    # departure from f0 on all four sides, with no change bound inside.
    edge=~internal[active]
    ext=np.flatnonzero(edge)
    nf,ne=len(edge),len(ext)
    assert ne==4*n
    E=sp.csr_matrix((np.ones(ne),(np.arange(ne),ext)),shape=(ne,nf))
    A=sp.vstack([D,G],format='csr')
    Aeq=sp.hstack([A,sp.csr_matrix((A.shape[0],1))],format='csr')
    beq=np.r_[np.zeros(D.shape[0]),q]
    Uedge=sp.vstack([E,-E],format='csr')
    Aineq=sp.hstack([Uedge,-np.ones((2*ne,1))],format='csr')
    bineq=Uedge@f0
    cost=np.r_[np.zeros(nf),1.]
    # The direct LP variables are the final velocities and the peak t.
    result=linprog(cost,A_ub=Aineq,b_ub=bineq,A_eq=Aeq,b_eq=beq,
                   bounds=(None,None),method='highs-ds',
                   options={'primal_feasibility_tolerance':1e-10,
                            'dual_feasibility_tolerance':1e-10})
    assert result.success,result.message
    f=result.x[:-1]
    peak=maxabs(E@(f-f0))
    err=max(maxabs(D@f),maxabs(G@f-q),abs(peak-result.fun))
    # Check both the final-field LP dual and its change-of-variables form.
    lam=result.eqlin.marginals
    mu=result.ineqlin.marginals
    station=maxabs(Aeq.T@lam+Aineq.T@mu-cost)
    dual_value=beq@lam+bineq@mu
    at=A.T@lam
    one=np.linalg.norm(at[edge],ord=1)
    alt_value=(q-G@f0)@lam[-n:]
    dualerr=max(station,maxabs(at[~edge]),abs(one-1.),mu.max(),
                abs(peak-dual_value),abs(peak-alt_value))
    assert max(err,dualerr)<1e-8
    print(f'  direct dimensions {nf+1} variables, {Aeq.shape[0]} equalities, '
          f'{Aineq.shape[0]} inequalities')
    print(f'  peak={peak:.12g}, dual={dual_value:.12g}, primal residual={err:.3g}, '
          f'dual stationarity={station:.3g}, edge dual l1={one:.12g}, '
          f'section residual={h*maxabs(G@f-q):.3g}')
    return peak,err,dualerr


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('s1',type=Path)
    p.add_argument('report',type=Path)
    args=p.parse_args()
    design=pd.read_csv(args.s1/'data/design.csv')
    tests=design[(design.r>=.25)&(design.S==4)&(design.Re==100)&
                 (design.region=='front_corner')].sort_values('r')
    assert list(tests.r)==[.25,.375,.5]
    answers=[]
    with np.load(args.s1/'data/means.npz',allow_pickle=False) as a:
        for t in tests.itertuples():
            residual,truth=np.split(a[f'a{t.i}'][0],2)
            print(f'i={t.i}, rho={t.r}, front, g=4, Re=100')
            peak,err,dualerr=solve(t.r,(truth-residual).ravel())
            answers.append((t.i,t.r,peak,err,dualerr))
    report=pd.read_csv(args.report,float_precision='round_trip')
    if 'scope' in report.columns:
        report=report[report.scope=='all']
    assert len(report)==210
    check=report.set_index(['i','site'],verify_integrity=True)
    errors=[]
    for i,r,v,e,d in answers:
        row=check.loc[(i,'front')]
        assert row.r==r and row.g==4 and row.Re==100
        gap=max(abs(v-row.min_peak),abs(v-row.feasible_peak))
        assert gap<1.e-8,(i,v,row.min_peak,row.feasible_peak)
        errors.append([e,d,gap])
        print(f'rho={r}, reported lower={row.min_peak:.12g}, '
              f'upper={row.feasible_peak:.12g}, maximum absolute difference={gap:.3g}')
    print('Maxima over three checks (primal residual, dual residual including gap, endpoint difference):')
    print(np.max(errors,axis=0))
    print('PASS. These are checks on three peak values. Interior witnesses need not be unique.')


if __name__=='__main__':main()
