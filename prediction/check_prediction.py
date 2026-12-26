"""Run a synthetic example and optionally check the released mean fields."""
import argparse
import csv
from pathlib import Path
import numpy as np

if __package__:
    from . import predictor as p
else:
    import predictor as p


def smoke():
    rng = np.random.default_rng(314159)
    # Artificial common mask with the same observation dimensions.
    mask = np.ones((64, 256), dtype=bool)
    mask[22:42, 35:47] = False
    keep, holes, key = p.observed_indices(mask)
    obs = rng.normal(size=len(keep))
    field = p.complete(obs, mask, rng.normal(size=(4, len(key))),
                       rng.normal(size=(4, len(holes))))
    np.testing.assert_array_equal(field.ravel()[keep], obs)
    np.testing.assert_allclose(field[:, ~mask], 0.)
    fit = dict(g=np.zeros(23), scale=1., m=np.zeros(352), s=1.,
               mean=np.log(.1), coef=np.zeros(375))
    omega = p.estimate_rate(4.5, .25, 125., p.clock_features(field, mask), fit)
    np.testing.assert_allclose(omega, .1)
    basis = np.zeros((272, 32768))
    basis[np.arange(200), keep[:200]] = 1.
    state = p.encode(field, mask, 4.5, basis, np.zeros_like(field),
                     np.zeros((200, 72)), np.zeros(200), np.eye(200), .01)
    assert np.isfinite(state).all() and np.linalg.norm(state) > 0
    model = dict(mu=np.zeros(201), sd=np.ones(201))
    for name in ('A', 'W'):
        # A shared constant and a state-dependent term on both source grids.
        arr = np.zeros((4032, 201, 4))
        arr[:, 0] = [1., 2., 3., 4.]
        arr[:, 1] = .2
        arr[:, 33] = .7
        model[name] = arr
    rates = np.linspace(.099, .6, 15)
    tags = np.arange(84) % 15
    inputs = (.25, state, tags, model, rates, omega)
    at_zero = p.predict(*inputs, leads=[0])[0]
    expected = np.arange(1., 5.) + .2*state[0] + .7*state[32]
    np.testing.assert_allclose(at_zero.reshape(4, -1), np.tile(expected[:, None], (1, at_zero.shape[-1])))
    pred = p.predict(*inputs)
    assert pred.shape == at_zero.shape and np.isfinite(pred).all()
    assert np.max(abs(pred - at_zero)) > 1e-5
    lo, hi = [np.ones((2, 2, p.wet(r).sum())) for r in (.125, .25)]
    static = p.mean_predictor(lo, hi)
    np.testing.assert_array_equal(np.unique(static), [.5, 1.])
    print('Synthetic observation, clock, encoder, patch and mean checks passed.')


def verify_static(data):
    worst = 0.
    checked = set()
    with (data/'design.csv').open(newline='') as fh:
        rows = list(csv.DictReader(fh))
    with np.load(data/'means.npz', allow_pickle=False) as fields, \
            np.load(data/'transfer.npz', allow_pickle=False) as source:
        lookup = {tuple(source[f'param{i}']): i for i in range(210)}
        for row in rows:
            i = int(row['i'])
            if float(row['r']) != 3/16 or i in checked:
                continue
            checked.add(i)
            gap, re = float(row['S']), float(row['Re'])
            ids = [lookup[gap, r, re] for r in (1/8, 1/4)]
            predicted = p.mean_predictor(*(source[f'mean{j}'] for j in ids))
            residual, reference = np.split(fields[f'a{i}'], 2, axis=1)
            expected = reference - residual
            np.testing.assert_allclose(predicted, expected, rtol=0, atol=1.e-12)
            worst = max(worst, float(abs(predicted - expected).max()))
    assert len(checked) == 35
    print(f'Separate predictor, {len(checked)} conditions, 70 sites. Max discrepancy {worst:.3g}.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, help='S1/current/data directory')
    args = ap.parse_args()
    smoke()
    if args.data is not None:
        verify_static(args.data)
