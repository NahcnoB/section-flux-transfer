"""A compact manufactured correction with zero physical streamwise flux.

Run with Python and NumPy. Tables are written next to this script. The number m
is the inverse grid spacing on [-1,1]^2. Arrays have x as their first index.
"""
from pathlib import Path
import csv
import numpy as np

OUT = Path(__file__).resolve().parent
A, B = 0.5, 0.375
PHASES = (0.0, 0.125, 0.25, 0.375)
LEVELS = (16, 32, 64, 128, 256)


def geometry(m, alpha, beta):
    t = np.arange(-m, m, dtype=float) + 0.5
    x = (t[:, None] - alpha) / m
    y = (t[None, :] - beta) / m
    s = (x/A)**2 + (y/B)**2 - 1.0
    wet = s > 0
    # A strip is indexed by its wet column. Membership is derived from the
    # two wet sets, without forming the difference of the fluxes.
    left = wet[:-1] & ~wet[1:]
    right = wet[1:] & ~wet[:-1]
    assert not np.any(left.any(axis=1) & right.any(axis=1))
    strip = np.zeros_like(wet)
    strip[:-1] |= left
    assert not np.any(strip[1:].any(axis=1) & right.any(axis=1))
    strip[1:] |= right
    assert strip.sum() == left.sum() + right.sum() <= 4 * B * m + 2
    return x, y, s, wet, strip, left, right


def velocity(x, y, s, parity):
    # u = partial_y psi, v = -partial_x psi. "even" and "odd" refer to u.
    r = np.clip(s, 0.0, 1.0)
    f = r**2 * (1.0-r)**4
    fp = 2.0*r * (1.0-r)**3 * (1.0-3.0*r)
    multiplier = y if parity == 'even' else B
    u = multiplier * fp * (2.0*y/B**2) + (f if parity == 'even' else 0.0)
    v = -multiplier * fp * (2.0*x/A**2)
    return u, v


def mean_field(u, region):
    n = region.sum(axis=1, keepdims=True)
    return region * ((u*region).sum(axis=1, keepdims=True) / np.maximum(1, n))


def flux(u, wet):
    q = (wet*u).sum(axis=1)
    face = ((wet[:-1] & wet[1:]) * (u[:-1]+u[1:])).sum(axis=1) * 0.5
    return q, face  # both divided by h


def dense_check(u, wet, residual, nstrips):
    # Independent minimum-norm calculation on the coarsest meshes. The row
    # space is built directly from section and shared-face functionals.
    x = np.indices(wet.shape)[0][wet]
    Q = np.eye(wet.shape[0])[:, x]
    F = np.zeros((len(Q)-1, len(x)))
    pos = np.full(wet.shape, -1, dtype=int)
    pos[wet] = np.arange(len(x))
    j, k = np.nonzero(wet[:-1] & wet[1:])
    F[j, pos[j, k]] = 0.5
    F[j, pos[j+1, k]] = 0.5
    rows = np.vstack((Q, F))
    lam, _, rank, _ = np.linalg.lstsq(rows.T, u[wet], rcond=1.e-12)
    assert rank == len(Q) + nstrips
    return abs(rows.T @ lam - residual[wet]).max()


def run(m, alpha, beta, parity):
    x, y, s, wet, strip, left, right = geometry(m, alpha, beta)
    u, v = velocity(x, y, s, parity)
    assert np.all(u[~wet] == 0) and np.all(v[~wet] == 0)
    q, face = flux(u, wet)
    measured = q[:-1]+q[1:]-2.0*face
    expected = (left*u[:-1]+right*u[1:]).sum(axis=1)
    gap = np.max(np.abs(measured-expected))
    ns = np.count_nonzero(strip.any(axis=1))
    esq = mean_field(u, wet)
    band = mean_field(u, strip)
    rest = mean_field(u, wet & ~strip)
    efq = band+rest
    dq, df = flux(u-efq, wet)
    cmax = max(np.max(abs(dq)), np.max(abs(df)), np.max(abs(flux(u-esq, wet)[0])))
    dense = dense_check(u, wet, efq, ns) if m == LEVELS[0] else None
    if dense is not None:
        assert dense < 1.0e-12
    norm = np.sqrt(np.sum(u*u+v*v))
    pct = lambda d: 100.0*np.sqrt((d*d).sum())/norm
    sq, fq, lb = map(pct, (esq, efq, band))
    assert max(gap, cmax) < 1.0e-11 and fq+1.e-12 >= max(sq, lb)
    assert abs(fq**2 - lb**2 - pct(rest)**2) < 1.e-10
    assert abs(fq**2 - sq**2 - pct(efq-esq)**2) < 1.e-10
    if parity=='odd' and beta==0:
        assert max(sq, fq, lb) < 1.0e-11
    return dict(parity=parity, m=m, h=1.0/m, alpha=alpha, beta=beta,
                nwet=int(wet.sum()), nstrips=ns, nstripcells=int(strip.sum()),
                norm=norm/m, sq_pct=sq, fq_pct=fq, lower_pct=lb,
                sq_max_flux=abs(q).max()/m, face_max_flux=abs(face).max()/m,
                identity_max=gap, constrained_max=cmax, dense_max=dense)


def save(filename, rows):
    with (OUT / filename).open('w', newline='', encoding='utf-8') as out:
        w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    data, summary = [], []
    for parity in ('even','odd'):
        for m in LEVELS:
            rows = [run(m,a,b,parity) for a in PHASES for b in PHASES]
            data.extend(rows)
            row = dict(parity=parity,m=m,h=1.0/m,n=len(rows))
            for key in ('sq_pct','fq_pct','lower_pct','sq_max_flux','face_max_flux'):
                vals = [z[key] for z in rows]
                for name, agg in (('min',np.min),('median',np.median),('max',np.max)):
                    row[key+'_'+name] = float(agg(vals))
                row[key+'_centered'] = vals[0]
            summary.append(row)
            print(parity, m, *(f'{k}={row[k+"_median"]:.7g}' for k in
                              ('sq_pct','fq_pct','lower_pct')))
    save('ellipse.csv', data)
    save('ellipse_summary.csv', summary)
    for key in ('identity_max', 'constrained_max', 'dense_max'):
        vals = [z[key] for z in data if z[key] is not None]
        print(key, len(vals), f'{max(vals):.5g}')


if __name__=='__main__':
    main()
