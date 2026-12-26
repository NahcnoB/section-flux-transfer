"""Geometry and spacing checks, in units D=U_inf=1. From S1 run
python -B geometry7.py
This file requires NumPy, SciPy and pandas only. See GEO_PLAN.md for scope.
All CSVs are written below result/. No archive or DNS is needed.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
if not __debug__:
    raise RuntimeError("Use Python without -O for all numerical checks.")
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.optimize import linprog


def norm(x):
    return float(np.max(np.abs(x), initial=0.))


def mask(n, rho, deg=0., cx=0., cy=0.):
    """Exterior of a translated, rotated unit rounded square. First index y."""
    h = 2/n
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))

    def distance(x, y):
        x = x-cx
        y = y-cy
        a = abs(c*x+s*y)+rho-.5
        b = abs(-s*x+c*y)+rho-.5
        d = np.where((a>0)&(b>0), np.hypot(a,b), np.maximum(a,b))-rho
        # Treat points within 1e-12 D of the wall as wall, including grid ties.
        d[np.abs(d)<1.e-12] = 0.
        return d

    def opening(z):
        a, b = z[..., :-1], z[..., 1:]
        cuts = (a>0) != (b>0)
        length = ((a>0)&(b>0)).astype(float)
        length[cuts] = np.maximum(a[cuts],b[cuts])/abs(a[cuts]-b[cuts])
        return np.where(z[...,16]>1.e-12, length.mean(axis=-1), 0.)

    z = (np.arange(n+1)-n/2)*h
    m = (np.arange(n)+.5-n/2)*h
    samples = z[:-1,None]+h*np.arange(33)/32
    wet = distance(m[None,:],m[:,None])>0
    u = opening(distance(z[None,:,None],samples[:,None,:]))
    v = opening(distance(samples[None,:,:],z[:,None,None]))
    assert (u[u>0]>=.5).all() and (v[v>0]>=.5).all()
    return wet, u, v


def operators(wet, u, v):
    """Cell balance, report, interpolation and residual matrices on open faces."""
    n = len(wet)
    assert (u[:,[0,-1]]==1).all() and (v[[0,-1],:]==1).all()
    assert wet[:,[0,-1]].all() and wet[[0,-1],:].all()
    alpha = np.r_[u[u>0],v[v>0]]
    nf = len(alpha)
    U, V = np.full(u.shape,-1), np.full(v.shape,-1)
    U[u>0], V[v>0] = np.split(np.arange(nf),[np.count_nonzero(u)])
    outside = np.r_[U[:,0],U[:,-1],V[0],V[-1]]
    inner = np.ones(nf,bool)
    inner[outside] = False
    inc = np.array([U[:,:-1],U[:,1:],V[:-1],V[1:]])
    k,r,j = np.nonzero(inc>=0)
    f = inc[k,r,j]
    i = n*r+j
    a = alpha[f]
    C = sp.csr_matrix((a*(2*(k%2)-1),(i,f)),shape=(n*n,nf))
    C = C[np.diff(C.indptr)>0]
    P = sp.csr_matrix((wet[r,j]*np.where(inner[f],.5,1.),(f,i+(k//2)*n*n)),shape=(nf,2*n*n))
    take = k<2
    pos = j[take],f[take]
    G = sp.csr_matrix((.5*wet[r[take],j[take]],pos),shape=(n,nf))
    R = sp.csr_matrix(((wet[r,j]-a)[take],pos),shape=(n,nf))
    R.eliminate_zeros()
    dead = C[np.diff(C.indptr)==1].indices
    assert inner[dead].all()
    trim = np.ones(nf)
    trim[dead] = 0.
    Rt = R.multiply(trim).tocsr()
    Rt.eliminate_zeros()
    # Ordered lower u, right v, upper u, left v on each 2x2 block.
    block = np.stack([U[:-1,1:-1],V[1:-1,1:],U[1:,1:-1],V[1:-1,:-1]])
    e = block[:,(block>=0).all(axis=0)]
    count = e.shape[1]
    Z = sp.csc_matrix((np.repeat([1.,1.,-1.,-1.],count)/alpha[e.ravel()],
                       (e.ravel(),np.tile(np.arange(count),4))),shape=(nf,count))
    assert norm((C@Z).data)<1e-12 and not Z[~inner].nnz
    assert norm(((2*G-Rt)@Z).data)<1e-12
    return C,G,P,R,Rt,Z,e,inner


def paths(Rt, e):
    """Multi-source search from zero columns over open vertical loop links."""
    nonzero = np.asarray(Rt.getnnz(axis=0)>0)
    d = np.where(nonzero,-1,0)
    lo,hi = e[[0,2]]
    used = nonzero[lo] | nonzero[hi]
    lo,hi = lo[used],hi[used]
    a,b = np.r_[lo,hi],np.r_[hi,lo]
    depth = 0
    while True:
        reached = b[(d[a]==depth)&(d[b]<0)]
        if not len(reached):
            break
        depth += 1
        d[reached] = depth
    return dict(defect_faces=nonzero.sum(), unreachable=(d<0).sum(), longest_path=depth)


def image(X):
    """Absolute SVD cutoff as on the original masks. Delete exactly zero columns."""
    X = X.tocsr()
    X.eliminate_zeros()
    A = X[:,X.getnnz(axis=0)>0].toarray()
    B,s,_ = np.linalg.svd(A,full_matrices=False)
    ok = s>1e-8
    return A,B[:,ok],s[ok].min(initial=np.inf),s[~ok].max(initial=0.)


def weights(R):
    """Build disjoint l1-normalized chain weights without using a null-space basis."""
    n = R.shape[0]
    forced = np.zeros(n,bool)
    links = [[] for _ in range(n)]
    for col in R.T:
        ids = np.flatnonzero(col)
        if len(ids)==1:
            forced[ids[0]] = True
        else:
            i,j = ids
            assert j==i+1
            links[i].append(-col[i]/col[j])
    W = []
    j = 0
    while j<n:
        w = np.zeros(n)
        w[j] = 1.
        keep = not forced[j]
        while links[j]:
            ratio = links[j][0]
            keep = keep and norm(np.array(links[j])-ratio) <= 1.e-10*max(1.,abs(ratio))
            w[j+1] = ratio*w[j]
            j += 1
            keep = keep and not forced[j]
        if keep:
            W.append(w/abs(w).sum())
        j += 1
    return np.array(W).reshape(-1,n)


def solve(A,b,E=None,d=None):
    """Free variables with last variable minimized. Check primal/dual optima."""
    c = np.zeros(A.shape[1])
    c[-1] = 1.
    out = linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=d,bounds=(None,None),method='highs-ds',
                  options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    assert out.success,out.message
    y = out.ineqlin.marginals
    stat = c-A.T@y
    gap = out.fun-b@y
    err = max((A@out.x-b).max(),y.max())
    if E is not None:
        z = out.eqlin.marginals
        stat -= E.T@z
        gap -= d@z
        err = max(err,norm(E@out.x-d))
    err = max(err,abs(gap),norm(stat))
    assert err<1.e-8,err
    return out.fun,err


def fixed(B,q):
    A = np.c_[np.vstack([B,-B]),-np.ones(2*len(q))]
    return solve(A,np.r_[q,-q])


def exterior(B,q):
    n,k = B.shape
    A = np.tril(np.ones((n,n)))-.5*np.eye(n)
    E = np.c_[np.ones(n),A,B,np.zeros(n)]
    X = np.zeros((n+2,1+n+k))
    X[0,0] = 1.
    X[1,:n+1] = 1.
    X[2:,1:n+1] = np.eye(n)
    D = np.c_[np.vstack([X,-X]),-np.tile(np.r_[n,n,2*np.ones(n)],2)]
    return solve(D,np.zeros(2*n+4),E,q)


def inspect(wet,u,v):
    n = len(wet)
    C,G,P,R,Rt,Z,e,inner = operators(wet,u,v)
    Ci = C[:,inner]
    nc = connected_components(Ci@Ci.T,directed=False,return_labels=False)
    _,raw,_,_ = image(R)
    T,B,sb,zb = image(Rt)
    _,L,sl,zl = image(Rt@Z)
    project = norm(B@B.T-L@L.T)
    passed = B.shape[1]==L.shape[1] and project<1e-8
    path = paths(Rt,e)
    assert path['unreachable'] or passed
    W = weights(T)
    lengths = np.count_nonzero(W,axis=1)
    null_err = max(norm(W@T),norm(W@B))
    assert len(W)+B.shape[1]==n and null_err<1e-8 and ((W!=0).sum(axis=0)<=1).all()
    row = dict(n=n,h=2/n,wet=wet.sum(),active=C.shape[0],components=nc,open_faces=C.shape[1],
               dead=(np.diff(C.indptr)==1).sum(),cycles=Z.shape[1],raw_rank=raw.shape[1],
               rank=B.shape[1],cycle_rank=L.shape[1],smallest=sb,cycle_sv=sl,largest_rejected=max(zb,zl),
               projector_gap=project,range_ok=passed,**path,chains=len(W),single=(lengths==1).sum(),
               longest_chain=lengths.max(initial=0),null_error=null_err)
    basis = T/np.max(abs(T),axis=0)
    if passed and nc==1:
        # Include a nontrivial coupled component when present, to avoid a
        # threshold always determined by an isolated report.
        q = discrepancy(W)
        # Use the original two-entry columns with unit infinity norms in the LP.
        # This avoids densely mixed singular vectors with insignificant entries.
        lp,err = fixed(basis,q)
        val = norm(W@q)
        assert abs(lp-val)<1e-8
        row.update(test_delta=2/n*val,test_lp=2/n*lp,test_gap=2/n*abs(lp-val),lp_error=err,
                   test_separate=2/n*norm(W[lengths==1]@q))
    return row,(C,G,P,inner,basis,W)


def discrepancy(W):
    n = W.shape[1]
    chosen = W[np.argmax(np.count_nonzero(W,axis=1))]
    return .25*np.sin(np.arange(n)+1.)+np.sign(chosen)


def sweep():
    rows = []
    seen = {}
    for n in (64,96,128):
        h = 2/n
        for rho in (3/16,1/4,3/8,1/2):
            for deg in ((0,) if rho==.5 else (0,17,39)):
                for offset,cx,cy in [('zero',0.,0.),('subcell',.37*h,-.23*h),('fixed',.081,-.067)]:
                    wet,a,b = mask(n,rho,deg,cx,cy)
                    for cut in (.02,.25,.60,.80,.95):
                        u,v = np.where(a>=cut,a,0.),np.where(b>=cut,b,0.)
                        key = hashlib.sha256(wet.tobytes()+u.tobytes()+v.tobytes()).digest()
                        if key not in seen:
                            row,_ = inspect(wet,u,v)
                            seen[key] = (len(seen),row)
                        ix,row = seen[key]
                        rows.append(dict(mask_id=ix,r=rho,angle_deg=deg,offset=offset,cx=cx,cy=cy,cutoff=cut,**row))
        print('completed n',n,'cumulative configurations',len(rows),'unique masks',len(seen),flush=True)
    df = pd.DataFrame(rows)
    native = df.query('n==64 and cutoff==.02 and angle_deg==0 and offset=="zero"')
    assert native['rank'].tolist()==[6,10,6,18] and native.longest_chain.tolist()==[4,2,2,3]
    assert native.open_faces.tolist()==[6304,6360,6504,6720]
    return df


def direct(C,G,inner,q):
    """Full LPs without range or chain assumptions."""
    ni = int(inner.sum())
    nc,nf = C.shape
    n = len(q)
    J = sp.eye(nf,format='csr')[~inner]
    B = sp.vstack((J,-J),format='csr')
    A = sp.hstack((B,-np.ones((B.shape[0],1))),format='csr')
    E = sp.hstack((sp.vstack((C,G)),sp.csr_matrix((nc+n,1))),format='csr')
    t,err1 = solve(A,np.zeros(A.shape[0]),E,np.r_[np.zeros(nc),q])
    H = G[:,inner]
    A = sp.hstack((sp.vstack((H,-H)),-np.ones((2*n,1))),format='csr')
    E = sp.hstack((C[:,inner],sp.csr_matrix((nc,1))),format='csr')
    assert E.shape==(nc,ni+1)
    delta,err2 = solve(A,np.r_[q,-q],E,np.zeros(nc))
    return dict(t_full=t,delta_full=(2/n)*delta,full_error=max(err1,err2))


def negative():
    """Counterexample from the prior review, checked independently of the small LP."""
    n = 3
    wet,u,v = mask(n,.5)
    row,(C,G,P,inner,B,W) = inspect(wet,u,v)
    assert row['components']==1 and not row['range_ok']
    assert row['rank']==2 and row['cycle_rank']==0 and row['cycles']==0
    Ci = C[:,inner].toarray()
    rank = lambda A: np.linalg.matrix_rank(A,tol=1e-8)
    N = np.linalg.svd(Ci,full_matrices=True)[2][rank(Ci):].T
    assert N.shape[1]==1 and norm(G[:,inner]@N)<1e-12
    M = P.toarray()
    F = M-C.T@np.linalg.solve((C@C.T).toarray(),C@M)
    Q = np.c_[np.tile(np.eye(n),(1,n))*wet.ravel(),np.zeros((n,n*n))]
    K = Q-G@F
    q = np.array([1.,1.,0.])
    z = np.linalg.lstsq(K,q,rcond=None)[0]
    assert rank(K)==n and norm(K@z-q)<1e-12
    observed = direct(C,G,inner,q)
    relaxed = 2/n*fixed(B,q)[0]
    assert norm(W@q)<1e-12 and abs(relaxed)<1e-12
    assert abs(observed['delta_full']-2/n)<1e-12
    row.update(r=.5,cutoff=.02,h=2/n,ker_inner=N.shape[1],rank_G_inner=rank(G[:,inner]@N),
               rank_K=rank(K),realization_error=norm(K@z-q),q0=1.,q1=1.,q2=0.,
               delta_relaxed=relaxed,**observed)
    return pd.DataFrame([row])


def spacing():
    rows = []
    for n in (64,96,128):
        h = 2/n
        wet,u,v = mask(n,.5)
        row,(C,G,P,inner,B,W) = inspect(wet,u,v)
        assert row['range_ok'] and row['components']==1
        factor = splu((C@C.T).tocsc())
        j = int(np.floor((1.-.81)/h))
        assert wet[:,j-1:j+2].all() and (u[:,j-1:j+3]==1).all()
        y,x = (np.indices((n,n))+.5)*h-1.
        d = x*x+y*y-.25
        smooth = np.array([d*(d+4*y*y),-4*x*y*d])*wet/12.
        unit = np.zeros_like(smooth)
        unit[0,j,j] = 1.
        discrepancies = []
        for label,z in [('smooth',smooth),('unit',unit),('sum',smooth+unit)]:
            p = P@z.ravel()
            balanced = p-C.T@factor.solve(C@p)
            balance = norm(C@balanced)
            assert balance<1.e-10
            q = z[0].sum(axis=0)-G@balanced
            discrepancies.append(q)
            t,err1 = exterior(B,q)
            lp,err2 = fixed(B,q)
            delta = h*norm(W@q)
            assert abs(delta-h*lp)<1.e-10
            lower = abs(2*q[j]-q[j-1]-q[j+1])/2
            assert lower<=t+1e-8
            values = dict(n=n,h=h,r=.5,cutoff=.02,field=label,j=j,cell_xy=x[j,j],
                          t0=t,delta=delta,delta_over_h=delta/h,lower_3col=lower,
                          q_inf=norm(q),balance_error=balance,lp_error=max(err1,err2),
                          chain_lp_gap=abs(delta-h*lp))
            check = direct(C,G,inner,q)
            values.update(check,t_gap=abs(t-check['t_full']),delta_gap=abs(delta-check['delta_full']))
            assert max(values['t_gap'],values['delta_gap'])<1e-8
            rows.append(values)
            print('n',n,label,t,delta,flush=True)
        assert norm(discrepancies[0]+discrepancies[1]-discrepancies[2])<1.e-10
    return pd.DataFrame(rows)


def longest(table):
    """Post hoc full check at the maximum chain length at each spacing."""
    rows = []
    for n,index in table.groupby('n')['longest_chain'].idxmax().items():
        r = table.loc[index]
        wet,a,b = mask(n,r.r,r.angle_deg,r.cx,r.cy)
        u,v = np.where(a>=r.cutoff,a,0.),np.where(b>=r.cutoff,b,0.)
        _,(C,G,P,inner,B,W) = inspect(wet,u,v)
        q = discrepancy(W)
        t,err = exterior(B,q)
        check = direct(C,G,inner,q)
        d_t = abs(t-check['t_full'])
        d_delta = abs(r.test_delta-check['delta_full'])
        assert max(d_t,d_delta)<1e-8
        rows.append(dict(n=n,mask_id=r.mask_id,longest_chain=r.longest_chain,delta=r.test_delta,
                         separate=r.test_separate,t0=t,lp_error=err,t_gap=d_t,delta_gap=d_delta,**check))
    return pd.DataFrame(rows)


def main():
    out = Path('result')
    out.mkdir(exist_ok=True)
    tables = dict(masks=sweep(),negative=negative(),spacing=spacing())
    tables['longest'] = longest(tables['masks'])
    for key,df in tables.items():
        df.replace([np.inf,-np.inf],np.nan).to_csv(out/('v7_geo_'+key+'.csv'),index=False)
    d = tables['masks'].drop_duplicates('mask_id')
    print('unique, connected, range pass, longest chain > 4, rank zero, faces, unreachable')
    print(len(d),d.components.eq(1).sum(),d.range_ok.sum(),d.longest_chain.gt(4).sum(),
          d['rank'].eq(0).sum(),d.defect_faces.sum(),d.unreachable.sum())
    print(d.groupby('n').agg({'rank':['min','max','count'],'longest_chain':['max'],
                              'longest_path':['max'],'defect_faces':['sum']}).to_string())


if __name__=='__main__':
    main()
