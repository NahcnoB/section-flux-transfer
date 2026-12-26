"""Local velocity predictors. Arrays in, arrays out. All inputs are nondimensional."""
import numpy as np
from scipy import linalg

if __package__:
    from . import patch_grid as grid
else:
    import patch_grid as grid


def wet(radius):
    """C-order Boolean mask for the 64 x 64 patch."""
    if not 0 <= radius <= .5:
        raise ValueError("radius must lie between zero and one half")
    x, y = grid.grid()
    return np.hypot(np.maximum(abs(x) - .5 + radius, 0),
                    np.maximum(abs(y) - .5 + radius, 0)) > radius


def mean_predictor(lower, upper):
    """Predict r/D=3/16 from the two neighboring radius means at the same gap and Re."""
    out = np.zeros((2, 2, 4096))
    for radius, mean in [(1/8, lower), (1/4, upper)]:
        mask = wet(radius)
        if mean.shape != (2, 2, mask.sum()) or not np.isfinite(mean).all():
            raise ValueError("expected finite means on the wet centers of each source")
        out[..., mask] += .5 * mean
    return out[..., wet(3/16)]


def observed_indices(mask):
    """Indices in a flattened component, row, column array on the registered grid."""
    if mask.shape != (64, 256):
        raise ValueError("expected a 64 x 256 fluid mask")
    indices = np.flatnonzero(np.tile(mask.ravel(), 2))
    downstream = [174, 185, 196, 207, 217, 228, 239, 250]
    keep = indices[(indices % 256 <= 160) | np.isin(indices % 256, downstream)]
    holes = np.setdiff1d(indices, keep)
    key = keep[np.isin(keep % 256, [138, 149, 160, *downstream])]
    if (len(keep), len(holes), len(key)) != (21152, 11136, 1408):
        raise ValueError("incompatible observation mask")
    return keep, holes, key


def complete(observed, mask, x_source, y_source):
    """Fit the source-only ridge completion and return a single registered field."""
    keep, holes, key = observed_indices(mask)
    if (observed.shape != (len(keep),) or x_source.shape[1] != len(key)
            or y_source.shape != (len(x_source), len(holes))):
        raise ValueError("incompatible completion data")

    def reflected_pairs(data):
        v = data.reshape(len(data), 2, 64, -1)
        other = v[:, :, ::-1] * np.array([1., -1.])[None, :, None, None]
        return np.concatenate((data, other.reshape(data.shape)))

    x, y = reflected_pairs(x_source), reflected_pairs(y_source)
    u, w = x.mean(0), y.mean(0)
    x -= u
    y -= w
    gram = x @ x.T
    lam = 1e-5 * np.trace(gram) / len(gram)
    if lam <= 0:
        raise ValueError("source features have no variation")
    gram.flat[::len(gram) + 1] += lam
    full = np.zeros(32768)
    full[keep] = observed
    coeff = linalg.cho_solve(linalg.cho_factor(gram), x @ (full[key] - u))
    full[holes] = coeff @ y + w
    return full.reshape(2, 64, 256)


def encode(field, mask, gap, basis, center, mixing, mu, covariance, eta):
    """Recover the 200 independent coordinates using the supplied conditional prior."""
    ix = np.flatnonzero(np.tile(mask.ravel(), 2))
    edges = np.interp(np.linspace(-1.5, 20.5, 257), [-1.5, 1, 6, 20.5],
                      [-1.5, 1, gap + 1, gap + 15.5])
    weights = np.tile((mask * np.diff(edges) * 6/64).ravel(), 2)
    b = basis[:, ix]
    effective = b[:200] + mixing @ b[200:]
    mat = effective * weights[ix]
    gram = mat @ effective.T
    rhs = mat @ (field.ravel()[ix] - center.ravel()[ix])
    return mu + linalg.solve(covariance @ gram + eta * np.eye(200),
                             covariance @ (rhs - mu @ gram))


def clock_features(field, mask):
    """352 features from the upstream 88 columns of the registered snapshot."""
    q = field[:, :, :88].astype(float, copy=True)
    q[0] -= 1.
    q *= mask[None, :, :88]
    v = .5 * (q[:, :32] + np.array([1., -1.])[:, None, None] * q[:, 63:31:-1])
    return v.reshape(2, 8, 4, 22, 4).mean((2, 4)).reshape(352)


def estimate_rate(gap, radius, reynolds, features, fit):
    """Source-fitted log fundamental rate in radians per saved sample."""
    def cheb(x):
        return np.array([1., x, 2*x*x - 1, 4*x**3 - 3*x])

    a = cheb((gap - 4.75) / .75)
    b = cheb(8*radius*radius - 1)[:2]
    c = cheb((reynolds - 125) / 25)[:3]
    terms = np.einsum('i,j,k->ijk', a, b, c).ravel()[1:]
    geom = (terms - fit['g']) / fit['scale']
    obs = (features - fit['m']) / fit['s']
    beta = fit['coef']
    log_rate = fit['mean'] + geom @ beta[:23] + obs @ beta[23:]
    return float(np.exp(np.clip(log_rate, *np.log([.08, .15]))))


def temporal_basis(rates, omega):
    """Time zero at input 90. The remaining rows give the 900 forecasts."""
    if rates.shape != (15,) or not np.all(np.isfinite(rates)) or not np.isfinite(omega):
        raise ValueError("expected 15 angular rates and one finite estimate")
    delta = 900 * (omega - rates[0]) * np.arange(1, 4)
    offsets = np.arange(-6, 7) * .5
    y = np.clip(delta, -3, 3)
    center = np.abs(offsets[1:-1] - y[:, None]).argmin(axis=1) + 1
    v = (y - offsets[center]) * 2
    mix = np.zeros((3, 13))
    k = np.arange(3)
    mix[k, center] = 1 - v*v
    mix[k, center-1] = .5*v*(v-1)
    mix[k, center+1] = .5*v*(v+1)
    t = np.arange(901)
    z = np.exp(1j*np.outer(t, rates))
    z[:, :3] *= np.exp(1j*np.outer(t/1800, np.arange(-6, 7))) @ mix.T
    return np.c_[np.ones(len(t)), z.real, z.imag]


def coefficients(state, tags):
    """Collect the static coordinates and complex pairs by rate."""
    if state.shape != (200,) or tags.shape != (84,) or not np.issubdtype(tags.dtype, np.integer):
        raise ValueError("expected 200 coordinates and 84 integer rate tags")
    if tags.min() < 0 or tags.max() >= 15:
        raise ValueError("rate tags must be zero-based integers in 0..14")
    real, imag = np.r_[32:104, 176:188], np.r_[104:176, 188:200]
    q = np.zeros((31, 201))
    q[0, 0] = 1.
    q[0, 1:33] = state[:32]
    q[1+tags, 1+real] = state[real]
    q[1+tags, 1+imag] = state[imag]
    q[16+tags, 1+real] = -state[imag]
    q[16+tags, 1+imag] = state[real]
    return q


def patch_basis(radius, state, tags, model):
    """Decode only the two native patches, omitting the global wake readout."""
    q = coefficients(state, tags)
    v = (q - q[:, :1] * model['mu']) / model['sd']
    mask = wet(radius)
    out = np.zeros((31, 4, mask.sum()))
    for name, weight in [('A', 1-4*radius**2), ('W', 4*radius**2)]:
        ix, interpolation = grid.mesh(radius, name, mask)
        if model[name].shape != (grid.nb, 201, 4):
            raise ValueError("each patch readout must be (4032, 201, 4)")
        coeff = np.einsum('ij,kjl->ikl', v, model[name], optimize=True)
        values = interpolation @ coeff.transpose(1, 0, 2).reshape(grid.nb, -1)
        out += weight * values.reshape(len(ix), 31, 4).transpose(1, 2, 0)
    return out.reshape(31, 2, 2, -1)


def predict(radius, state, tags, model, rates, omega, leads=None):
    """Return the mean of leads 1..900, or an array of the requested leads."""
    t = temporal_basis(rates, omega)
    if leads is None:
        t = t[1:].mean(axis=0)
    else:
        leads = np.asarray(leads)
        if (leads.ndim != 1 or not np.issubdtype(leads.dtype, np.integer)
                or np.any((leads < 0) | (leads > 900))):
            raise ValueError("expected a vector of leads between 0 and 900")
        t = t[leads]
    fields = patch_basis(radius, state, tags, model)
    return np.tensordot(t, fields, axes=(t.ndim-1, 0))
