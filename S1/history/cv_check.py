"""Audit CV_PLAN.md after cv_select.py. Run with python3 -B cv_check.py from S1.

Reads the processed inputs and result and reference CSVs. Writes no files.
The reconstruction of decision rules does not call the original selector.
A separate perturbation test calls it to detect leakage into decisions.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

R = (.25, .375, .5)
EXTRA = .1875
EPS = (0., .00025, .0005, .001, .002, .004, .008, .016, .032, .064)
SITES = ('front', 'rear')
METHODS = ('clip', 'blend', 'shrink')
MODES = ('main', 'low', 'high', 'up', 'split', 'redraw')
SCORES = ('corner', 'total', 'profile', 'out')
KEY = ['i', 'site', 'variant', 'method', 'eps']
TOL = 1.e-8
H = 1./32


def read(name, folder='result'):
    t = pd.read_csv(Path(folder) / (name + '.csv'), float_precision='round_trip')
    assert not t.isna().any().any()
    assert np.isfinite(t.select_dtypes(include='number')).all().all()
    return t


def close(x, y, atol=1.e-9):
    np.testing.assert_allclose(x, y, rtol=0., atol=atol)


def compare(x, y, key, cols, label, tol=1.e-9):
    """Compare the entire keyed tables, including duplicate and missing keys."""
    a, b = (v.set_index(key, verify_integrity=True).sort_index() for v in (x, y))
    assert a.index.equals(b.index), label
    dif = abs(a[cols].to_numpy(float) - b[cols].to_numpy(float))
    assert dif.max() < tol, (label, dif.max(), cols[dif.argmax() % len(cols)])
    print('%s: %d rows, max difference %.3g' % (label, len(a), dif.max()))


def check_grid(design, sweep):
    pairs = set(product(np.arange(4, 5.51, .25), np.arange(100, 151, 12.5)))
    assert len(design) == 280 and design.i.nunique() == 140
    assert (design.groupby('i')[['r', 'S', 'Re']].nunique() == 1).all().all()
    m = {}
    for s, r in product(SITES, R + (EXTRA,)):
        d = design[(design.region == s + '_corner') & (design.r == r)]
        assert len(d) == 35 and set(zip(d.S, d.Re)) == pairs
        for q in d.itertuples():
            for mode in (MODES if r in R else ['main']):
                for method in (METHODS if mode == 'main' else ['clip']):
                    for e in EPS:
                        m[q.i, s, mode, method, e] = (r, q.S, q.Re)
    assert len(sweep) == len(m) == 18900
    for q in sweep.itertuples():
        assert m.pop((q.i, q.site, q.variant, q.method, q.eps)) == (q.r, q.g, q.Re)
    assert not m
    assert sweep[['closure', 'residual', 'Qmax']].min().min() >= 0
    assert sweep[['closure', 'residual', 'Qmax']].max().max() < 1.e-10
    assert (sweep[['release', 'reference', 'peak', 'scale_M', 'scale_W']] > 0).all().all()
    assert (sweep[['shift_M', 'shift_W', 'Fmax'] + list(SCORES)] >= 0).all().all()
    close(sweep.Fmax, np.minimum(sweep.eps, sweep.peak), 1.e-11)
    close(sweep.alpha, np.minimum(1., sweep.eps / sweep.peak), 1.e-11)
    close(sweep.total, 100 * abs(sweep.release / sweep.reference - 1))
    by = ['i', 'site', 'variant']
    fq = sweep[(sweep.eps == 0) & (sweep.method == 'clip')].set_index(by)
    base = fq.loc[pd.MultiIndex.from_frame(sweep[by])].reset_index()
    close(base[['reference', 'scale_M', 'scale_W', 'dns_edge', 'dns_repair']],
          sweep[['reference', 'scale_M', 'scale_W', 'dns_edge', 'dns_repair']])
    close(sweep.scale_M, base.release / sweep.reference)
    close(sweep.shift_M, 100 * abs(sweep.release / base.release - 1))
    close(fq[['shift_M', 'shift_W']], 0.)
    for name, symbol in [('total', 'M'), ('profile', 'W')]:
        length = sweep['shift_' + symbol] * sweep['scale_' + symbol]
        # Both triangle bounds use the reference, not FQ, as denominator.
        assert (length >= abs(sweep[name] - base[name]) - TOL).all()
        assert (length <= sweep[name] + base[name] + TOL).all()
    y = sweep.copy()
    for name in SCORES:
        y[name + '_FQ'] = base[name]
        y['d_' + name] = y[name] - base[name]
    print('Grid, section and face limits, closure and both triangle bounds:', len(y))
    return y


def crosscheck(y):
    # Earlier calculations were made outside this sweep, on the same records.
    p = read('transport', 'reference')
    p['variant'] = np.select([p.split == 2, p.scheme == 'up', p.Sc == .5, p.Sc == 2.],
                              ['split', 'up', 'low', 'high'], default='main')
    p['eps'] = p.method.map({'FQ': 0., 'C4': .004, 'SQ': .064})
    t = p[p.eps.notna()]
    q = y[(y.variant != 'redraw') & (y.method == 'clip') & y.eps.isin([0., .004, .064])]
    k = ['i', 'site', 'variant', 'eps']
    out = ['release', 'reference', 'total', 'profile', 'out']
    compare(t, q, k, out + ['corner', 'Fmax', 'Qmax'], 'Previous transport')
    p = read('stress', 'reference')
    p['variant'] = np.where(p.mult == 1, 'main', 'redraw')
    p['eps'] = p.method.map({'FQ': 0., 'SQ': .064})
    q = y[(y.r != EXTRA) & y.variant.isin(['main', 'redraw']) &
          (y.method == 'clip') & y.eps.isin([0., .064])]
    compare(p[p.eps.notna()], q, k, out, 'Previous original and redrawn meshes')
    # At zero amplitude the shrink comparator leaves the *uncorrected* field.
    a = p[(p.method == 'base') & (p.mult == 1)]
    b = y[(y.r != EXTRA) & (y.eps == 0) & (y.method == 'shrink')]
    compare(a, b, k[:2], out, 'Previous uncorrected field')
    t = read('relaxation', 'reference').rename(columns={'error': 'corner'})
    q = y[(y.variant == 'main') & (y.method == 'clip')]
    compare(t, q, ['i', 'site', 'eps'], ['corner', 'Fmax', 'Qmax'], 'Previous clipped scores')
    a = y.merge(t[['i', 'site', 'eps', 'L', 'H']], on=['i', 'site', 'eps'], validate='m:1')
    assert len(a) == len(y) and (a.corner + TOL >= a.H).all() and (a.H + TOL >= a.L).all()
    # Every saturated candidate is SQ. Blend at zero is FQ.
    sat = y[(y.eps == .064) & (y.method == 'clip')]
    active = y[y.eps >= y.peak]
    sk = ['i', 'site', 'variant']
    v = sat.set_index(sk).loc[pd.MultiIndex.from_frame(active[sk])]
    cols = out + ['corner', 'shift_M', 'shift_W']
    close(v[cols], active[cols])
    close(y.loc[(y.method == 'blend') & (y.eps == 0), ['d_' + k for k in SCORES]], 0.)
    print('Feasible lower bounds and saturation checked. Saturated rows:', len(active))


def geometry(r, n=64):
    xy = (np.arange(n) + .5) * (2./n) - 1
    a = np.maximum(0., abs(xy) - (.5-r))
    wet = a[:, None]**2 + a[None, :]**2 > r*r
    inner = abs(xy) < .5
    return wet, wet & inner[:, None] & inner[None, :]


def directions(r):
    """Construct projected common-face rows without the original strip routine."""
    wet, corner = geometry(r)
    support = wet & (distance_transform_edt(~corner) < 8)
    iy, ix = np.nonzero(support)
    Q = (np.arange(64)[:, None] == ix[None, :]).astype(float)
    n = Q.sum(axis=1)
    means = Q / np.maximum(n[:, None], 1.)
    F = np.zeros((63, len(ix)))
    for j in range(63):
        F[j] = .5 * H * ((ix == j) | (ix == j+1)) * wet[iy, j] * wet[iy, j+1]
    A = F - (F @ means.T) @ Q
    A = A[np.linalg.norm(A, axis=1) > 1.e-12]
    G = A @ A.T
    diag = np.diag(G)
    close(G, np.diag(diag), 1.e-14)
    assert np.min(diag) > 1.e-12
    return wet, corner[wet], support[wet], Q, means, F, A, diag


def fields(design, y):
    """Rebuild all candidate increments. Replay a fixed subset of scalar solves."""
    lookup = y.set_index(KEY, verify_integrity=True)
    geoms = {r: directions(r) for r in R + (EXTRA,)}
    replayed = set()
    values = []
    keys = []
    replays = []
    with np.load('data/means.npz') as data:
        for t in design.sort_values(['r', 'S', 'Re', 'region']).itertuples():
            site = t.region.split('_')[0]
            j = SITES.index(site)
            wet, c, s, Q, means, F, A, diag = geoms[t.r]
            B = data['d%d' % t.i][j]
            b, dns = np.split(data['a%d' % t.i][j], 2)
            assert c.sum() == t.cells and np.all(s[c])
            sq = B.copy()
            sq[0] -= Q.T @ (means @ B[0])
            flow = A @ sq[0]
            peak = np.abs(F @ sq[0]).max()
            assert peak > 0
            # Orthogonality reduces the inequality projection to scalar distances.
            caps = np.array(EPS)[:, None]
            err = np.sign(flow) * np.maximum(abs(flow) - caps, 0)
            clip = np.tile(sq, (len(EPS), 1, 1))
            clip[:, 0] -= (err / diag) @ A
            alpha = np.minimum(1., caps / peak)[:, None]
            methods = {'clip': clip, 'blend': clip[0] + alpha*(sq-clip[0]), 'shrink': alpha*sq}
            scale = H*H*(1 if t.r == EXTRA else 900)
            const = t.ss - scale * np.sum(b[:, c]**2)
            assert const >= -1.e-10
            for method, u in methods.items():
                residual = u[:, :, c[s]] - b[:, c]
                score = 100*np.sqrt((const + scale*np.sum(residual**2, axis=(1, 2))) / t.N)
                q = H*np.abs(u[:, 0] @ Q.T).max(axis=1)
                f = np.abs(u[:, 0] @ F.T).max(axis=1)
                for mode in (MODES if t.r in R and method == 'clip' else ['main']):
                    keys.extend((t.i, site, mode, method, e) for e in EPS)
                    values.extend(zip(score, q, f, [peak]*len(EPS)))
            if (site, t.r) not in replayed:
                assert t.S == 4 and t.Re == 100
                replayed.add((site, t.r))
                replays.extend(sample(lookup, t, site, wet, s, dns, dns-b, methods))
    original = lookup.loc[pd.MultiIndex.from_tuples(keys), ['corner', 'Qmax', 'Fmax', 'peak']].to_numpy()
    assert len(values) == len(y) == len(set(keys))
    close(values, original)
    print('Independent projected-face reconstruction: %d rows, max difference %.3g' %
          (len(values), np.max(abs(original-values))))
    print('Scalar replay at gap 4 and Re 100: %d rows, max difference %.3g' %
          (len(replays), max(replays)))


def sample(lookup, t, site, wet, support, dns, base, methods):
    """Reuse the transport operator. Recompute inputs and wall-vector ratios."""
    from transport import Mesh
    from scipy.interpolate import RegularGridInterpolator
    coarse = Mesh(wet, H)
    fine_wet = geometry(t.r, 128)[0]
    coords = np.clip((np.argwhere(fine_wet) + .5)/2 - .5, 0., 63.)
    for mode in (MODES if t.r in R else ['main']):
        mesh = coarse
        if mode == 'split':
            mesh = Mesh(np.kron(wet, np.ones((2, 2), bool)), H/2, False)
        if mode == 'redraw':
            mesh = Mesh(fine_wet, H/2)

        def solve(z):
            if mode == 'redraw':
                u = np.zeros((64, 64, 2))
                u[wet] = z.T
                interp = RegularGridInterpolator((np.arange(64),)*2, u)
                f, e, *_ = mesh.repair(interp(coords).T)
            else:
                f, e, *_ = coarse.repair(z)
                if mode == 'split':
                    f, e = coarse.split(f, e, mesh)
            k = {'low': 2., 'high': .5}.get(mode, 1.) / t.Re
            return mesh.solve(f, e, k, 'up' if mode == 'up' else 'fit')[:2]

        ref, leave = solve(dns)
        norm = np.linalg.norm
        for method in (METHODS if mode == 'main' else ['clip']):
            for eps in EPS[:6]:
                z = base.copy()
                z[:, support] += methods[method][EPS.index(eps)]
                wall, out = solve(z)
                if method == 'clip' and eps == 0:
                    fq = wall
                row = lookup.loc[(t.i, site, mode, method, eps)]
                check = np.array([wall.sum(), ref.sum(), 100*norm(wall-ref)/norm(ref),
                                  100*norm(out-leave)/norm(leave), 100*norm(wall-fq)/norm(fq),
                                  norm(fq)/norm(ref)])
                cols = ['release', 'reference', 'profile', 'out', 'shift_W', 'scale_W']
                actual = row[cols].to_numpy(float)
                close(check, actual)
                yield np.max(abs(check-actual))


def decisions(y):
    """Recreate all holdouts from arrays indexed by (case, limit, outcome)."""
    choices, summaries = [], []
    dcols = ['d_' + k for k in SCORES]
    for site in SITES:
        p = y[y.site == site]
        blocks = {(r, v, m): b.sort_values(['i', 'eps'])
                  for (r, v, m), b in p.groupby(['r', 'variant', 'method'])}
        for test in R + (EXTRA,):
            train = [r for r in R if r != test]
            spreads, medians = [], []
            for r in train:
                a, b = (blocks[r, v, 'clip'] for v in ('main', 'split'))
                assert np.array_equal(a.i, b.i) and not set(a.i).intersection(p[p.r == test].i)
                assert np.array_equal(a.eps, np.tile(EPS, 35))
                guards = ['total', 'profile']
                spreads.append(abs(a[guards].to_numpy()[::10] - b[guards].to_numpy()[::10]))
                scores = a[list(SCORES)].to_numpy().reshape(35, 10, 4)
                medians.append(np.median(scores - scores[:, :1], axis=0))
            medians = np.array(medians)
            allowance = np.median(np.vstack(spreads), axis=0)
            for scale in [0, 1, 2]:
                cap = scale * allowance
                ok = [j for j in range(10) if np.all(medians[:, j, 1:3] <= cap + TOL)]
                assert 0 in ok
                worst = {j: max(medians[:, j, 0]) for j in ok}
                best = min(worst.values())
                idx = next(j for j in ok if worst[j] <= best + TOL)
                meta = dict(site=site, r=test, scale=scale, eps=EPS[idx], ntrain=35*len(train),
                            nlimits=len(ok), train_worst=worst[idx], allow_total=cap[0],
                            allow_profile=cap[1])
                for (r, v, m), block in blocks.items():
                    if r != test or (m != 'clip' and scale != 1):
                        continue
                    c = block.iloc[idx::10].copy()
                    d = c[dcols].to_numpy()
                    assert len(d) == 35
                    accept = lambda w: (w[..., 0] < -TOL) & np.all(w[..., 1:3] <= cap + TOL, axis=-1)
                    c['scale'], c['accept'] = scale, accept(d).astype(int)
                    choices.append(c)
                    median = np.median(d, axis=0)
                    b = dict(**meta, variant=v, method=m, npass=sum(c.accept), passed=int(accept(median)))
                    for j, name in enumerate(SCORES):
                        b[name] = median[j]
                        b['wins_' + name] = np.sum(d[:, j] < -TOL)
                        b['q90_' + name] = np.quantile(d[:, j], .9)
                        b['max_' + name] = np.max(d[:, j])
                    summaries.append(b)
    a = pd.concat(choices)
    b = pd.DataFrame(summaries)
    verify_table(a, 'cv_choices', KEY + ['scale'])
    verify_table(b, 'cv_summary', ['site', 'r', 'scale', 'variant', 'method', 'eps'])
    print('Primary clip, groups and cases passing by allowance multiplier')
    prim = b[(b.method == 'clip') & (b.variant == 'main') & (b.r != EXTRA)]
    print(prim.groupby('scale')[['passed', 'npass']].sum().to_string())


def verify_table(expected, name, key):
    stored = read(name)
    assert set(stored.columns) == set(expected.columns)
    compare(expected, stored, key, [c for c in stored if c not in key], name, tol=1.e-10)


def contracts(y):
    """Choose by descending trial from the observed shifts. Never use reference accuracy."""
    p = y[(y.r != EXTRA) & (y.eps <= .004)]
    candidates = {(a.i, a.site, a.method, a.eps): max(a.shift_M, a.shift_W)
                  for a in p[p.variant == 'main'].itertuples()}
    keys, meta = [], []
    for i, site in set(zip(p.i, p.site)):
        assert candidates[i, site, 'clip', 0.] == 0.
        for m, cap in product(METHODS, [.25, .5, 1.]):
            # No positive feasible candidate implies an FQ fallback, even for shrink.
            e = next((w for w in reversed(EPS[1:6]) if candidates[i, site, m, w] <= cap), 0.)
            for mode in (MODES if m == 'clip' else ['main']):
                keys.append((i, site, mode, m if e > 0 else 'clip', e))
                meta.append((m, cap))
    a = p.set_index(KEY).loc[pd.MultiIndex.from_tuples(keys)].reset_index()
    a['family'], a['budget'] = zip(*meta)
    a['complies'] = (np.maximum(a.shift_M, a.shift_W) <= a.budget + 1.e-10).astype(int)
    assert len(a) == 5040 and a[a.variant == 'main'].complies.all()
    verify_table(a, 'cv_contract', KEY + ['family', 'budget'])
    print('Contract counts with frozen clip, 210 site records per column')
    print(a[a.family == 'clip'].groupby(['budget', 'variant']).complies.sum().unstack().to_string())
    print('FQ fallback counts among 210 per family')
    print(a[a.variant == 'main'].assign(fallback=lambda f: f.eps == 0)
          .groupby(['budget', 'family']).fallback.sum().unstack().to_string())


def perturb(y):
    """Stress the production selector, independently of the reconstruction above."""
    import cv_select as selector
    original = selector.fit(y)
    for test in R + (EXTRA,):
        changed = y.copy()
        # Replace all raw and paired scores at the held-out radius, for both sites.
        for j, k in enumerate(SCORES):
            mask = changed.r == test
            fq = (j + 1) * (100 + (changed.variant == 'split')*50.)
            diff = (j + 1) * 1000 * changed.eps
            changed.loc[mask, [k, k + '_FQ', 'd_' + k]] = np.column_stack(
                [v[mask] for v in (fq + diff, fq, diff)])
        again = selector.fit(changed)
        pd.testing.assert_frame_equal(original[original.r == test], again[again.r == test], check_exact=True)
        if test in R:
            assert not original[original.r != test].equals(again[again.r != test])
        else:
            pd.testing.assert_frame_equal(original, again, check_exact=True)
    # Remove every reference metric from the inputs to the contract selector.
    keys = KEY + ['budget', 'family']
    stripped = y[KEY + ['r', 'g', 'Re', 'shift_M', 'shift_W']]
    minimal = selector.contract(stripped)[keys].sort_values(keys).reset_index(drop=True)
    full = read('cv_contract')[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(minimal, full, check_exact=True)
    print('Omitted-score perturbations and contract selection without reference metrics passed.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python without -O to enable assertions.')
    design = read('design', 'data')
    y = check_grid(design, read('cv_sweep'))
    crosscheck(y)
    decisions(y)
    contracts(y)
    perturb(y)
    fields(design, y)
    print('PASS. Internal rule audit complete. The upstream fields are shared between folds.')
