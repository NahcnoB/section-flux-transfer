"""Independent full-face LP audit of the section tolerance tests.

From the unpacked supplement, run python -B check_full6.py.
Optionally specify the directory containing data/ and check_start.py.
The only written file is result/v6_full.csv below the working directory.
The four tests use the front patch at g=4 and Re=100. In each of four
fields, all center reports and boundary speeds are recomputed before
the optimization. Velocities and flux per unit span use U_inf and U_inf D.
"""
from pathlib import Path
import os
import sys

if not __debug__:
    raise RuntimeError("Run without -O to keep numerical checks enabled.")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.ndimage import binary_dilation
from scipy.optimize import linprog

N = 64
H = 1.0 / 32
DELTAS = np.array([0., .0001, .001, .005])
TOL = 1.e-8


def peak(x):
    return np.max(np.abs(x), initial=0.)


def full_operators(wet, alpha):
    """Build C, G and J for all open normal speeds from face IDs."""
    open_faces = alpha > 0
    ids = np.full(alpha.size, -1)
    nf = open_faces.sum()
    ids[open_faces] = np.arange(nf)
    u, v = np.split(ids, 2)
    u = u.reshape(N, N+1)
    v = v.reshape(N+1, N)
    c = np.arange(N*N)
    inc = np.stack([u[:, :-1], u[:, 1:], v[:-1], v[1:]])
    nz = inc.ravel() >= 0
    iw = inc.ravel()[nz]
    values = alpha[open_faces][iw] * np.repeat([-1.,1.,-1.,1.], N*N)[nz]
    C = sp.coo_matrix((values, (np.tile(c,4)[nz],iw)),
                      shape=(N*N,nf)).tocsr()
    C = C[C.getnnz(axis=1) != 0]
    # Each wet center contributes half of the two neighboring streamwise
    # speeds. Closed faces have speed zero, even at a wet center.
    uf = inc[:2].reshape(2,-1)[:,wet].ravel()
    cols = np.tile(c[wet] % N,2)
    valid = uf >= 0
    G = sp.coo_matrix((np.full(valid.sum(),.5),
                       (cols[valid],uf[valid])),shape=(N,nf)).tocsr()
    edge = np.r_[u[:,0],u[:,-1],v[0],v[-1]]
    assert len(np.unique(edge)) == 4*N and edge.min() >= 0
    J = sp.eye(nf, format='csr')[edge]
    return C, G, J


def sections(vel, wet):
    """Column reports divided by h, prior to balancing."""
    ans = np.zeros(N*N)
    ans[wet] = vel[0]
    return ans.reshape(N,N).sum(axis=0)


def trial_fields(meta, archive, wet, corner, support):
    """Read the archived prediction, DNS mean and tapered velocity proposal."""
    w = wet.reshape(N,N)
    # All wet corner cells sharing a streamwise face with a dry center.
    strips = corner.reshape(N,N) & (~np.roll(w,-1,axis=1) |
                                     ~np.roll(w,+1,axis=1))
    assert not strips[:,[0,-1]].any() and np.all(w[strips])
    take = strips.ravel()[wet]
    assert corner.sum() == meta.cells
    assert take.sum() == {.1875:16, .25:20, .375:36, .5:48}[meta.r]
    # Independently reconstruct support by dilating the wet corners.
    a, b = np.ogrid[-7:8,-7:8]
    active = binary_dilation(corner.reshape(N,N), a*a+b*b < 64) & w
    assert np.array_equal(active.ravel(),support)
    residual,dns = np.split(archive[f'a{meta.i}'][0],2,axis=0)
    assert dns.shape == (2,wet.sum())
    base = dns - residual
    modified = base.copy()
    modified[:,take] = dns[:,take]
    proposed = base.copy()
    proposed[:,active.ravel()[wet]] += archive[f'd{meta.i}'][0]
    return dict(base=base,dns=dns,plus_B=proposed,strip=modified)


def column(A, value=0.):
    return sp.hstack([A,np.full((A.shape[0],1),value)],format="csr")


def bounds(A,target,slack,variable=False):
    block = column(sp.vstack([A,-A]), -1. if variable else 0.)
    return block, np.r_[target,-target]+slack


def solve(C,G,J,reports,outer,delta):
    """Optimize final velocities f and a scalar t or delta/h.

    For prescribed tolerances, minimize t subject to C f=0,
    abs(G f-reports)<=delta/h and abs(J f-outer)<=t.
    With fixed exterior, minimize the section tolerance divided by h.
    In each case all face velocities are unrestricted in sign.
    """
    eq = column(C)
    rhs = np.zeros(C.shape[0])
    if delta is None:
        eq = sp.vstack([eq,column(J)],format="csr")
        rhs = np.r_[rhs,outer]
        A,b = bounds(G,reports,0.,variable=True)
    else:
        A,b = bounds(J,outer,0.,variable=True)
        if delta == 0.:
            eq = sp.vstack([eq,column(G)],format="csr")
            rhs = np.r_[rhs,reports]
        else:
            S,d = bounds(G,reports,delta/H)
            A = sp.vstack([A,S],format="csr")
            b = np.r_[b,d]
    c = np.r_[np.zeros(C.shape[1]),1.]
    lp = linprog(c,A_ub=A,b_ub=b,A_eq=eq,b_eq=rhs,
                 bounds=(None,None),method='highs-ds',
                 options={'primal_feasibility_tolerance':1.e-10,
                          'dual_feasibility_tolerance':1.e-10})
    if not lp.success:
        raise ArithmeticError(lp.message)
    f = lp.x[:-1]
    terr = peak(J@f-outer)
    qerr = peak(G@f-reports)
    if delta is None:
        primal = max(peak(C@f),terr,abs(qerr-lp.fun))
    else:
        primal = max(peak(C@f),qerr-delta/H,abs(terr-lp.fun))
    # Verify dual stationarity, inequality signs and the objective gap.
    lam,mu = lp.eqlin.marginals,lp.ineqlin.marginals
    dual = max(peak(eq.T@lam+A.T@mu-c),mu.max(),
               abs(lp.fun-rhs@lam-b@mu))
    assert max(primal,dual) < TOL
    return max(0.,lp.fun)*(H if delta is None else 1.), primal, dual


def main(root):
    sys.path.insert(0,str(root))
    import check_start as cross
    design = pd.read_csv(root/'data'/'design.csv')
    choose = design.query("S == 4 and Re == 100 and region == 'front_corner'")
    assert sorted(choose.r) == [.1875,.25,.375,.5]
    records=[]
    with np.load(root/'data'/'means.npz',allow_pickle=False) as archive:
        for rec in choose.sort_values('r').itertuples(index=False):
            wet,corner,support,alpha,_ = cross.masks(rec.r)
            C,G,J = full_operators(wet,alpha)
            fields = trial_fields(rec,archive,wet,corner,support)
            stacked = np.column_stack([x.ravel() for x in fields.values()])
            # Full streamfunction projection from the independent start audit.
            (shift,_),_,(initial,_),_ = cross.balanced_start(alpha,stacked,wet)
            assert peak(C@initial) < TOL
            for j,(name,field) in enumerate(fields.items()):
                target = sections(field,wet)
                diff = sections(shift[:,j].reshape(2,-1),wet)
                assert peak(G@initial[:,j] - target - diff) < TOL
                outer = J@initial[:,j]
                fixed,p0,d0 = solve(C,G,J,target,outer,None)
                assert fixed <= H*peak(diff) + TOL
                curve=[]
                for delta in DELTAS:
                    t,p,d = solve(C,G,J,target,outer,delta)
                    if fixed < delta-TOL:
                        assert t < TOL
                    if fixed > delta+TOL:
                        assert t > 0.
                    curve.append(t)
                    records.append(dict(r=rec.r,g=rec.S,Re=rec.Re,site='front',
                                        i=rec.i,variant=name,delta=delta,t=t,
                                        fixed_delta=fixed,faces=C.shape[1],
                                        primal=max(p0,p),dual=max(d0,d)))
                assert np.all(np.diff(curve) <= TOL)
                slopes = np.diff(curve)/np.diff(DELTAS)
                assert np.all(np.diff(slopes) >= -1.e-6)
                print(f"r={rec.r:<6g} {name:<7} fixed_delta={fixed:.11g}, "
                      f"peak curve={np.array(curve)}",flush=True)
    result=pd.DataFrame(records)
    assert len(result) == 64
    dest=Path("result")
    dest.mkdir(exist_ok=True)
    result.to_csv(dest/'v6_full.csv',index=False)
    print(f"PASS. {len(result)} peak minima and 16 fixed-edge minima. "
          f"Max primal residual {result.primal.max():.4g}, "
          f"max dual residual {result.dual.max():.4g}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
