"""run_case_ib.py -- as run_case.py, for bodies with rounded corners (--r: corner radius; 0 = square, 0.5 = circle) using dns2d_ib.SolverIB.

Uses the frozen copy of dns2d.py in this folder. Differences from dns2d.Case.run:
  * dt is chosen so that the snapshot interval is an integer number of steps (no time jitter);
  * snapshots are triggered by step count and store cell-centred u, v (float32) on the ROI only;
  * the fine wake zone is extended to cover the ROI.
Outputs <out>.h5 (ROI snapshots + grid + force history) and prints stationarity statistics.
"""
import argparse, json, os, sys, time
import numpy as np
import h5py
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dns2d, dns2d_ib

ap = argparse.ArgumentParser()
ap.add_argument('--Re', type=float, required=True)
ap.add_argument('--S', type=float, default=None, help='surface-to-surface gap; omit for a single cylinder')
ap.add_argument('--r', type=float, default=0.0, help='corner radius of the bodies (0 square ... 0.5 circle)')
ap.add_argument('--H', type=float, default=20.0, help='domain height (blockage 1/H)')
ap.add_argument('--Lu', type=float, default=10.0, help='inlet distance from the front face of the first body')
ap.add_argument('--h', type=float, default=1/32)
ap.add_argument('--dt', type=float, default=0.005)
ap.add_argument('--snap', type=float, default=0.1)
ap.add_argument('--Ttrans', type=float, default=200.0)
ap.add_argument('--nframes', type=int, default=2400)
ap.add_argument('--roi', type=float, nargs=4, default=[-1.5, 21.5, -3.0, 3.0])
ap.add_argument('--out', type=str, required=True)
a = ap.parse_args()

stride = int(round(a.snap / a.dt)); assert abs(stride * a.dt - a.snap) < 1e-12, 'snap must be a multiple of dt'
xb = 1.0 if a.S is None else 2.0 + round(a.S / a.h) * a.h
Lwake = a.roi[1] + 1.0 - xb                      # fine wake zone reaches 1D beyond the ROI
xf_, yf_, bodies_, S_ = dns2d.make_grid(S=a.S, h=a.h, Lwake=Lwake, Ld=Lwake + 10.0, H=a.H, Lu=a.Lu)
s = dns2d_ib.SolverIB(xf_, yf_, [(0.5 * (b[0] + b[1]), 0.0) for b in bodies_], a.r, a.Re, a.dt)
class _C: pass
case = _C(); case.solver, case.S, case.bodies = s, S_, bodies_
print(f'grid {s.nx} x {s.ny} = {s.nx * s.ny} cells, pressure cells {s.nf}, dt = {a.dt}, r = {a.r}, H = {a.H}, Poisson factorisation {s.poisson_factor_time:.1f} s, '
      f'partial apertures {int(((s.au > 0) & (s.au < 1)).sum())} u {int(((s.av > 0) & (s.av < 1)).sum())} v', flush=True)
ii = np.nonzero((s.xc >= a.roi[0]) & (s.xc <= a.roi[1]))[0]; jj = np.nonzero((s.yc >= a.roi[2]) & (s.yc <= a.roi[3]))[0]
i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
print(f'ROI cells {i1-i0} x {j1-j0} = {(i1-i0)*(j1-j0)}; dx in ROI {s.dx[i0:i1].min():.4f}..{s.dx[i0:i1].max():.4f}, '
      f'dy {s.dy[j0:j1].min():.4f}..{s.dy[j0:j1].max():.4f}; stride {stride}; Lwake {Lwake}', flush=True)

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
f = h5py.File(a.out, 'w')
f.attrs.update(Re=a.Re, S=-1.0 if a.S is None else case.S, h=a.h, dt=a.dt, snap=a.snap, Ttrans=a.Ttrans, r=a.r, H=a.H, Lu=a.Lu, solver='dns2d_ib',
               roi=np.array(a.roi), bodies=np.array(case.bodies))
f['x'] = s.xc[i0:i1]; f['y'] = s.yc[j0:j1]; f['dx'] = s.dx[i0:i1]; f['dy'] = s.dy[j0:j1]; f['solid'] = s.solid[i0:i1, j0:j1]
for name in ('u', 'v'):
    f.create_dataset(name, shape=(a.nframes, i1 - i0, j1 - j0), chunks=(1, i1 - i0, j1 - j0), dtype='f4', compression='lzf')
f.create_dataset('t', shape=(a.nframes,), dtype='f8')

s.perturb()
ntrans = int(round(a.Ttrans / a.dt)); ntot = ntrans + (a.nframes - 1) * stride + 1
hist = np.zeros((ntot, 1 + 2 * len(case.bodies)))
t0 = time.time(); k = 0
for n in range(ntot):
    s.step()
    F = s.forces()
    hist[n, 0] = s.t; hist[n, 1:] = [c for fb in F for c in fb]
    if not np.isfinite(F[0][0]): raise RuntimeError('diverged')
    if n >= ntrans and (n - ntrans) % stride == 0:
        u, v = s.u, s.v
        f['u'][k] = (0.5 * (u[1:] + u[:-1]))[i0:i1, j0:j1].astype('f4')
        f['v'][k] = (0.5 * (v[:, 1:] + v[:, :-1]))[i0:i1, j0:j1].astype('f4')
        f['t'][k] = s.t; k += 1
    if (n + 1) % 4000 == 0 or n + 1 == ntot:
        el = time.time() - t0
        print(f't={s.t:8.3f} step {n+1}/{ntot} frames {k} Cl={" ".join(f"{fb[1]:+.4f}" for fb in F)} CFL={s.cfl():.3f} '
              f'div={s.max_div():.1e} {(n+1)/el:.1f} steps/s ETA {(ntot-n-1)/((n+1)/el)/60:.1f} min', flush=True)
        f.flush()
assert k == a.nframes
f['hist'] = hist
# stationarity over the recording window: lift amplitude and period in the first vs last third
rec = hist[ntrans:]; t = rec[:, 0]; out = {}
for b in range(len(case.bodies)):
    cl = rec[:, 2 + 2 * b]; cd = rec[:, 1 + 2 * b]; third = len(t) // 3
    st = [dns2d.stats(t[m], cd[m], cl[m], t_start=t[m][0]) for m in (slice(0, third), slice(2 * third, None))]
    full = dns2d.stats(t, cd, cl, t_start=t[0])
    out[f'cyl{b+1}'] = dict(St=float(full['St']), Cd=float(full['Cd_mean']), Cl_rms=float(full['Cl_rms']),
                            Cl_rms_first_third=float(st[0]['Cl_rms']), Cl_rms_last_third=float(st[1]['Cl_rms']),
                            St_first_third=float(st[0]['St']), St_last_third=float(st[1]['St']))
f.attrs['stats'] = json.dumps(out); f.close()
print('STATS', json.dumps(out), flush=True)
print(f'done {a.out} wall {time.time()-t0:.0f} s', flush=True)
