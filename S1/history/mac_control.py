"""Staggered-face control for the two manufactured ellipse perturbations.

Run from the S1 root with one BLAS thread. All inputs are analytic. No archive
velocities, underlying solver fluxes or simulations enter this calculation.
First array dimension is x. Every geometrically open face supports one speed.
"""
from pathlib import Path
import csv
import numpy as np

A, B = .5, .375
PHASES = (0., .125, .25, .375)
LEVELS = (16, 32, 64, 128, 256)
OUT = Path('result')


def peak(u):
    return float(np.max(np.abs(u), initial=0.))


def l2(u):
    return float(np.linalg.norm(u.ravel()))


def aperture(x, edges, a, b, m):
    """Fraction of each 1/m interval at fixed x outside the ellipse."""
    block = b*m*np.sqrt(np.maximum(0., 1.-(x[:, None]/a)**2))
    lo = np.maximum(m*edges[None, :-1], -block)
    hi = np.minimum(m*edges[None, 1:], block)
    return 1.-np.clip(hi-lo, 0., 1.)


def geometry(m, a, b):
    x, y = [(np.arange(-m, m+1, dtype=float)-shift)/m for shift in (a,b)]
    s = (x[:,None]/A)**2 + (y[None,:]/B)**2 - 1.
    wet = (((x[:-1,None]+.5/m)/A)**2 + ((y[None,:-1]+.5/m)/B)**2 > 1.)
    ax = aperture(x, y, A, B, m)
    ay = aperture(y, x, B, A, m).T
    return wet, ax, ay, x, y, s


def fluxes(s, y, parity):
    t = np.clip(s, 0., 1.)
    psi = (y[None,:] if parity=='even' else B) * t*t*(1.-t)**4
    return np.diff(psi, axis=1), -np.diff(psi, axis=0)


def residual(ux, vy):
    return np.diff(ux, axis=0)+np.diff(vy, axis=1)


def remove(z, basis):
    """Subtract projection of each row of z onto corresponding row of basis."""
    c = np.sum(z*basis,axis=1)/np.sum(basis*basis,axis=1)
    return z-c[:,None]*basis


def dense_check(wet, ax, mode, u, change, rank):
    loc = -np.ones(ax.shape,dtype=int)
    loc[ax>0] = np.arange(np.count_nonzero(ax))
    # Direct unreduced linear operator with no projected rows.
    M = np.zeros((2*len(wet)+1, np.count_nonzero(ax)))
    j, k = np.nonzero(ax)
    M[j,loc[j,k]] = ax[j,k]
    for side in (0,1):
        j,k = np.nonzero(wet & (ax[side:side+len(wet)]>0))
        M[len(ax)+j,loc[j+side,k]] = .5*(1. if mode=='speed' else ax[j+side,k])
    lam, _, r, _ = np.linalg.lstsq(M.T, u[ax>0], rcond=1.e-12)
    assert r == len(ax)+rank, (r, len(ax),rank)
    return peak(M.T@lam - change[ax>0])


def project(wet, ax, u, mode, m):
    """Station rows are disjoint. The Schur complement is tridiagonal."""
    # Simultaneously require ax dot u = 0 at each vertical face station
    # and Q = 0 in each column. Subtract the two neighboring station rows
    # from 2Q before projecting the residual row off the station row space.
    l, r = ax[:-1], ax[1:]
    dl = (wet*(l>0) if mode=='speed' else wet*l)-l
    dr = (wet*(r>0) if mode=='speed' else wet*r)-r
    local = (dl*u[:-1]+dr*u[1:]).sum(axis=1)
    def report(z):
        z = z if mode=='speed' else ax*z
        return .5*(wet*(z[:-1]+z[1:])).sum(axis=1)/m
    f = np.sum(ax*u,axis=1)/m
    initial = report(u)
    ident = peak(2*initial - f[:-1] - f[1:] - local/m)
    lp = remove(dl,l)
    rp = remove(dr,r)
    norms = np.sqrt((lp*lp+rp*rp).sum(axis=1))
    active = norms > 0.
    assert np.array_equal(active, ((dl!=0)|(dr!=0)).any(axis=1))
    norm = np.where(active,norms,1.)[:,None]
    lp, rp = lp/norm, rp/norm
    # Peel rows confined to one station. Removing the direction from the
    # data and the neighboring row avoids normal equations on long chains
    # of nearly parallel restrictions. Already-peeled directions are orthogonal.
    rank = int(np.sum(active))
    x = remove(u,ax)
    y = x.copy()
    done = 0
    while True:
        left = (lp!=0.).any(axis=1)
        right = (rp!=0.).any(axis=1)
        single = np.flatnonzero(left!=right)
        if not len(single):
            break
        i=single[0]
        if left[i]:
            d, adjacent, j = lp[i],rp[i-1],i
            assert i>0
        else:
            d, adjacent, j = rp[i],lp[i+1],i+1
            assert i+1<len(lp)
        q = d/l2(d)
        y[j] -= np.dot(q,y[j])*q
        old = l2(adjacent)
        if old:
            adjacent -= np.dot(q,adjacent)*q
            adjacent -= np.dot(q,adjacent)*q
            ratio = l2(adjacent)/old
            assert ratio<1.e-12 or ratio>1.e-7
            if ratio<1.e-12:
                adjacent[:] = 0.
        d[:] = 0.
        done += 1
    assert rank == done + int(np.sum(left))
    remain = np.sqrt((lp*lp+rp*rp).sum(axis=1))
    scale = np.where(left,remain,1.)[:,None]
    lp,rp = lp/scale,rp/scale
    # Compress the two vectors at each station to their two-dimensional
    # span before a reduced QR of the transpose of the remaining rows.
    # For a row with both ends nonzero the leftmost occupied station
    # supplies a pivot. This proves full row rank without a global cutoff.
    smin=1.
    if left.any():
        stations=np.flatnonzero(np.r_[left,False] | np.r_[False,right])
        left_rows=np.vstack((lp,np.zeros((1,lp.shape[1]))))[stations]
        right_rows=np.vstack((np.zeros((1,rp.shape[1])),rp))[stations]
        q,r=np.linalg.qr(np.stack((left_rows,right_rows),axis=-1))
        compressed=np.zeros((len(stations),2,len(lp)))
        j=np.arange(len(stations))
        assert stations.min()>0 and stations.max()<len(lp)
        compressed[j,:,stations]=r[:,:,0]
        compressed[j,:,stations-1]=r[:,:,1]
        C=compressed[:,:,left].reshape(2*len(stations),-1)
        basis,tri=np.linalg.qr(C)
        smin=float(np.linalg.svd(tri,compute_uv=False)[-1])
        assert smin>1.e-8, (m,mode,smin)
        vec=np.einsum('ijk,ij->ik',q,y[stations]).ravel()
        changed=(basis@(basis.T@vec)).reshape(len(stations),2)
        y[stations] -= np.einsum('ijk,ik->ij',q,changed)
    delta = u-y
    dense = dense_check(wet,ax,mode,u,delta,rank) if m==16 else None
    error = max(peak(report(y)),peak((ax*y).sum(axis=1)/m))
    pyth = abs(l2(delta)**2 - l2(u-x)**2 - l2(x-y)**2)
    assert ident<1.e-13 and error<1.e-13 and pyth<1.e-10
    assert dense is None or dense<1.e-11
    # The field initially satisfies each integrated cell balance. With v fixed
    # the change after projection is entirely due to this difference of q.
    balance = peak(np.diff(ax*delta,axis=0))/m
    return dict(rank_added=rank, max_Q=peak(initial), max_identity=ident,
                face_change=l2(delta), max_constraint=error,
                remaining_smin=smin, max_balance_change=balance,
                dense_max=dense)


def run(m,a,b):
    wet,ax,ay,x,y,s = geometry(m,a,b)
    rows=[]
    for parity in ('even','odd'):
        q,g = fluxes(s,y,parity)
        assert peak(q[ax==0])==0. and peak(g[ay==0])==0.
        u = np.divide(m*q,ax,out=np.zeros_like(q),where=ax>0)
        v = np.divide(m*g,ay,out=np.zeros_like(g),where=ay>0)
        norm = np.sqrt(l2(u)**2+l2(v)**2)
        F = np.sum(ax*u,axis=1)/m
        Qall = np.sum((ax*u)[:-1]+(ax*u)[1:],axis=1)/(2*m)
        bal = peak(residual(ax*u/m,ay*v/m))
        assert max(peak(F),peak(Qall),bal,peak(Qall-.5*(F[:-1]+F[1:])))<1.e-14
        fonly = 100*l2(u-remove(u,ax))/norm
        assert fonly<1.e-12
        for mode in ('speed','masked'):
            p = project(wet,ax,u,mode,m)
            rel = 100*p.pop('face_change')/norm
            if parity=='odd' and b==0.:
                assert rel < 1.e-11
            rows.append(dict(mode=mode,parity=parity,m=m,alpha=a,beta=b,
                             open_vertical=int((ax>0).sum()),open_horizontal=int((ay>0).sum()),
                             base_rank=len(ax),compatible_rank_added=0,
                             raw_max_F=peak(F),raw_max_Qcompatible=peak(Qall),
                             raw_max_balance=bal,face_only_pct=fonly,
                             speed_norm=norm/m,change_pct=rel,**p))
    return rows


def write(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    allrows=[]
    summary=[]
    previous={}
    for m in LEVELS:
        rows=[z for a in PHASES for b in PHASES for z in run(m,a,b)]
        allrows.extend(rows)
        for mode in ('speed','masked'):
            for parity in ('even','odd'):
                batch=[z for z in rows if z['mode']==mode and z['parity']==parity]
                rec=dict(mode=mode,parity=parity,m=m,n=len(batch))
                for key in ('rank_added','change_pct','max_Q','max_balance_change'):
                    values=[z[key] for z in batch]
                    for label,fn in [('min',np.min),('median',np.median),('max',np.max)]:
                        rec[key+'_'+label]=float(fn(values))
                k=(mode,parity)
                med=rec['change_pct_median']
                rec['observed_order']=float(np.log2(previous[k]/med)) if k in previous else None
                previous[k]=med
                summary.append(rec)
                print(mode,parity,m,'rank',rec['rank_added_min'],rec['rank_added_max'],
                      'pct',med,'order',rec['observed_order'],flush=True)
    write('mac_cases.csv',allrows)
    write('mac_summary.csv',summary)
    for key in ('raw_max_F','raw_max_Qcompatible','raw_max_balance','face_only_pct',
                'max_identity','max_constraint','dense_max','max_balance_change'):
        v=[z[key] for z in allrows if z[key] is not None]
        print(key,len(v),max(v))
    print('min remaining singular value',min(z['remaining_smin'] for z in allrows))


if __name__=='__main__':
    main()
