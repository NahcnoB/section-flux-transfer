"""
dns2d.py -- 2D incompressible DNS for square cylinders (single / tandem).

Method
------
* Non-dimensional: D = 1, U_inf = 1, nu = 1/Re.
* Staggered (MAC) finite-volume grid, non-uniform Cartesian, 2nd-order central.
* Square cylinders are aligned with grid lines -> represented exactly by cell masking
  (no immersed-boundary interpolation needed).
* Time integration: 3-stage low-storage RK3 (Wray) for convection + diffusion (explicit),
  incremental pressure projection at every stage. Pressure Poisson solved with a
  pre-factorised sparse LU (the matrix never changes).
* BCs: inlet uniform u=1; outlet convective (du/dt + Uc du/dx = 0) with p=0;
  top/bottom free-slip; cylinders no-slip.

Layout (nx cells in x, ny cells in y):
    p[i,j]   at (xc[i], yc[j])      shape (nx,   ny)
    u[i,j]   at (xf[i], yc[j])      shape (nx+1, ny)
    v[i,j]   at (xc[i], yf[j])      shape (nx,   ny+1)
"""
import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ----------------------------------------------------------------------------
# grid generation
# ----------------------------------------------------------------------------

def _one_sided(L, h0, hmax, ratio):
    """Spacings growing geometrically from h0 (first spacing h0*ratio) capped at hmax,
    covering exactly length L (rescaled)."""
    if L <= 1e-12:
        return np.zeros(0)
    hs, s, h = [], 0.0, h0
    while s < L:
        h = min(h * ratio, hmax)
        hs.append(h)
        s += h
    hs = np.array(hs)
    return hs * (L / hs.sum())


def make_axis(zones, lo, hi, hmax, ratio=1.05):
    """Face coordinates from lo to hi.
    zones: sorted list of (a, b, h): uniform spacing h on [a, b].
    Gaps between zones / to the boundaries are filled with geometric stretching."""
    spac = []
    a0, _, h0 = zones[0]
    spac.append(_one_sided(a0 - lo, h0, hmax, ratio)[::-1])
    for k, (a, b, h) in enumerate(zones):
        n = max(1, int(round((b - a) / h)))
        hh = (b - a) / n
        spac.append(np.full(n, hh))
        if k + 1 < len(zones):
            a2, _, h2 = zones[k + 1]
            if h2 >= hh:
                spac.append(_one_sided(a2 - b, hh, h2, ratio))
            else:
                spac.append(_one_sided(a2 - b, h2, hh, ratio)[::-1])
        else:
            spac.append(_one_sided(hi - b, hh, hmax, ratio))
    s = np.concatenate(spac)
    return lo + np.concatenate([[0.0], np.cumsum(s)])


def make_grid(S=None, h=1/64, Lu=10.0, Ld=20.0, H=20.0,
              hwake=0.05, Lwake=10.0, hmax=0.3, ratio=1.05, Smax=None):
    """Grid for one square cylinder [0,1]x[-0.5,0.5] and, if S is not None, a second
    one at [1+S, 2+S]x[-0.5,0.5] (S = surface-to-surface gap, Sohankar convention).
    Lu : inlet distance from the front face of cylinder 1
    Ld : outlet distance from the rear face of the last cylinder
    H  : domain height (blockage = 1/H)
    Smax : if given, the grid is built for a gap of Smax (fine zone and outlet distance),
           so that every S <= Smax shares one identical grid (useful for parametric ROM
           and for restarting a sweep from the previous gap).
    Returns xf, yf, bodies, S_actual."""
    bodies = [(0.0, 1.0, -0.5, 0.5)]
    if S is not None:
        S = round(S / h) * h          # snap gap to the grid
        bodies.append((1.0 + S, 2.0 + S, -0.5, 0.5))
    xb = bodies[-1][1]
    if Smax is not None:
        xb = 2.0 + round(Smax / h) * h
    xzones = [(-1.0, xb + 1.5, h), (xb + 3.0, xb + Lwake, hwake)]
    xf = make_axis(xzones, -Lu, xb + Ld, hmax, ratio)
    yf = make_axis([(-1.5, 1.5, h)], -H / 2, H / 2, hmax, ratio)
    # snap body faces exactly onto grid faces
    for (x0, x1, y0, y1) in bodies:
        for xx in (x0, x1):
            k = int(np.argmin(abs(xf - xx))); assert abs(xf[k] - xx) < 1e-6, (xx, xf[k]); xf[k] = xx
        for yy in (y0, y1):
            k = int(np.argmin(abs(yf - yy))); assert abs(yf[k] - yy) < 1e-6, (yy, yf[k]); yf[k] = yy
    return xf, yf, bodies, S


# ----------------------------------------------------------------------------
# solver
# ----------------------------------------------------------------------------

class Solver:
    def __init__(self, xf, yf, bodies, Re, dt, Uc=1.0):
        self.Re, self.nu, self.dt, self.Uc = Re, 1.0 / Re, dt, Uc
        self.xf, self.yf = np.asarray(xf, float), np.asarray(yf, float)
        xf, yf = self.xf, self.yf
        nx, ny = len(xf) - 1, len(yf) - 1
        self.nx, self.ny = nx, ny
        xc = 0.5 * (xf[1:] + xf[:-1]); yc = 0.5 * (yf[1:] + yf[:-1])
        dx = np.diff(xf); dy = np.diff(yf)
        self.xc, self.yc, self.dx, self.dy = xc, yc, dx, dy
        # control-volume widths of u nodes (x) and v nodes (y)
        dxu = np.empty(nx + 1); dxu[1:nx] = xc[1:] - xc[:-1]; dxu[0] = dxu[1]; dxu[nx] = dxu[nx - 1]
        dyv = np.empty(ny + 1); dyv[1:ny] = yc[1:] - yc[:-1]; dyv[0] = dyv[1]; dyv[ny] = dyv[ny - 1]
        self.dxu, self.dyv = dxu, dyv

        # ---- bodies -> solid cell mask
        solid = np.zeros((nx, ny), bool)
        self.bodies, self.body_idx = list(bodies), []
        for (x0, x1, y0, y1) in bodies:
            ia = int(np.argmin(abs(xf - x0))); ib = int(np.argmin(abs(xf - x1)))
            ja = int(np.argmin(abs(yf - y0))); jb = int(np.argmin(abs(yf - y1)))
            assert max(abs(xf[ia]-x0), abs(xf[ib]-x1), abs(yf[ja]-y0), abs(yf[jb]-y1)) < 1e-9, "body not on grid"
            solid[ia:ib, ja:jb] = True
            self.body_idx.append((ia, ib, ja, jb))
        self.solid, self.fluid = solid, ~solid
        Sd = solid
        # u-node classification
        uin = np.zeros((nx + 1, ny), bool); uin[1:nx] = Sd[:-1] & Sd[1:]
        uact = np.zeros((nx + 1, ny), bool); uact[1:nx] = ~(Sd[:-1] | Sd[1:])
        vin = np.zeros((nx, ny + 1), bool); vin[:, 1:ny] = Sd[:, :-1] & Sd[:, 1:]
        vact = np.zeros((nx, ny + 1), bool); vact[:, 1:ny] = ~(Sd[:, :-1] | Sd[:, 1:])
        self.uact, self.vact = uact, vact

        # ---- diffusion coefficients, u (interior i = 1..nx-1)
        cE = np.zeros((nx + 1, ny)); cW = np.zeros_like(cE); cN = np.zeros_like(cE); cS = np.zeros_like(cE)
        cE[1:nx] = 1.0 / (dx[1:, None] * dxu[1:nx, None])
        cW[1:nx] = 1.0 / (dx[:-1, None] * dxu[1:nx, None])
        dN = np.tile(dyv[1:ny + 1][None, :], (nx + 1, 1))
        uinN = np.zeros_like(uin); uinN[:, :-1] = uin[:, 1:]
        dN = np.where(uinN, 0.5 * dy[None, :], dN)
        cN[:] = 1.0 / (dN * dy[None, :]); cN[:, ny - 1] = 0.0          # free-slip top
        dS = np.tile(dyv[0:ny][None, :], (nx + 1, 1))
        uinS = np.zeros_like(uin); uinS[:, 1:] = uin[:, :-1]
        dS = np.where(uinS, 0.5 * dy[None, :], dS)
        cS[:] = 1.0 / (dS * dy[None, :]); cS[:, 0] = 0.0               # free-slip bottom
        self.cE, self.cW, self.cN, self.cS = cE, cW, cN, cS

        # ---- diffusion coefficients, v (interior j = 1..ny-1)
        cEv = np.zeros((nx, ny + 1)); cWv = np.zeros_like(cEv); cNv = np.zeros_like(cEv); cSv = np.zeros_like(cEv)
        cNv[:, 1:ny] = 1.0 / (dy[1:][None, :] * dyv[1:ny][None, :])
        cSv[:, 1:ny] = 1.0 / (dy[:-1][None, :] * dyv[1:ny][None, :])
        dE = np.tile(dxu[1:nx + 1][:, None], (1, ny + 1))
        vinE = np.zeros_like(vin); vinE[:-1] = vin[1:]
        dE = np.where(vinE, 0.5 * dx[:, None], dE)
        cEv[:] = 1.0 / (dE * dx[:, None]); cEv[nx - 1] = 0.0           # zero-gradient outlet
        dW = np.tile(dxu[0:nx][:, None], (1, ny + 1))
        vinW = np.zeros_like(vin); vinW[1:] = vin[:-1]
        dW = np.where(vinW, 0.5 * dx[:, None], dW); dW[0] = 0.5 * dx[0]  # inlet v=0 at xf[0]
        cWv[:] = 1.0 / (dW * dx[:, None])
        self.cEv, self.cWv, self.cNv, self.cSv = cEv, cWv, cNv, cSv

        # ---- interpolation weights (non-uniform grid)
        wx = np.zeros(nx + 1); wx[1:nx] = (xf[1:nx] - xc[:-1]) / (xc[1:] - xc[:-1])
        wy = np.zeros(ny); wy[:-1] = (yf[1:ny] - yc[:-1]) / (yc[1:] - yc[:-1])
        wyv = np.zeros(ny + 1); wyv[1:ny] = (yf[1:ny] - yc[:-1]) / (yc[1:] - yc[:-1])
        wxv = np.full(nx, 0.5); wxv[:-1] = (xf[1:nx] - xc[:-1]) / (xc[1:] - xc[:-1])
        wxvW = np.zeros(nx); wxvW[1:] = wxv[:-1]
        self.wx, self.wy, self.wyv, self.wxv, self.wxvW = wx, wy, wyv, wxv, wxvW
        wyS = np.zeros(ny); wyS[1:] = wy[:-1]
        self.wyS = wyS

        # ---- pressure Poisson operator (symmetric, rows scaled by cell area)
        self._build_poisson()

        # ---- fields
        self.u = np.ones((nx + 1, ny))
        self.u[1:nx][~uact[1:nx]] = 0.0          # wall nodes and nodes inside bodies
        self.v = np.zeros((nx, ny + 1))
        self.vgh = np.zeros(ny + 1)
        self.p = np.zeros((nx, ny))
        self.t = 0.0
        self.step_count = 0
        self.area = dx[:, None] * dy[None, :]
        self.dxmin, self.dymin = dx.min(), dy.min()

    # ------------------------------------------------------------------
    def _build_poisson(self):
        nx, ny = self.nx, self.ny
        xc, yc, xf, dx, dy = self.xc, self.yc, self.xf, self.dx, self.dy
        fluid = self.fluid
        idx = -np.ones((nx, ny), int)
        nf = int(fluid.sum()); idx[fluid] = np.arange(nf)
        self.idx, self.nf = idx, nf
        I, J = np.nonzero(fluid); k = idx[I, J]
        rows, cols, vals = [], [], []
        diag = np.zeros(nf)

        def link(m, In, Jn, coef):
            fl = fluid[In, Jn]
            rows.append(k[m][fl]); cols.append(idx[In, Jn][fl]); vals.append(coef[fl])
            np.add.at(diag, k[m][fl], -coef[fl])

        m = I < nx - 1; link(m, I[m] + 1, J[m], dy[J[m]] / (xc[I[m] + 1] - xc[I[m]]))
        m = I > 0;      link(m, I[m] - 1, J[m], dy[J[m]] / (xc[I[m]] - xc[I[m] - 1]))
        m = J < ny - 1; link(m, I[m], J[m] + 1, dx[I[m]] / (yc[J[m] + 1] - yc[J[m]]))
        m = J > 0;      link(m, I[m], J[m] - 1, dx[I[m]] / (yc[J[m]] - yc[J[m] - 1]))
        m = I == nx - 1                                     # outlet: Dirichlet phi = 0
        np.add.at(diag, k[m], -dy[J[m]] / (xf[nx] - xc[nx - 1]))
        A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(nf, nf)).tocsc() + sp.diags(diag).tocsc()
        t0 = time.time()
        self.lu = spla.splu((-A).tocsc(), permc_spec='MMD_AT_PLUS_A')
        self.poisson_factor_time = time.time() - t0

    def poisson(self, rhs_cells):
        """Solve  Lap(phi) = rhs  (rhs given per cell, already multiplied by cell area)."""
        phi = np.zeros((self.nx, self.ny))
        phi[self.fluid] = self.lu.solve(-rhs_cells[self.fluid])
        return phi

    # ------------------------------------------------------------------
    def rhs(self, u, v, vgh):
        nx, ny, nu = self.nx, self.ny, self.nu
        dx, dy, dxu, dyv = self.dx, self.dy, self.dxu, self.dyv
        # ============ u momentum (i = 1..nx-1)
        uc = u[1:nx]; uE = u[2:nx + 1]; uW = u[0:nx - 1]
        up = np.pad(u, ((0, 0), (1, 1)), mode='edge')
        uN = up[1:nx, 2:]; uS = up[1:nx, 0:-2]
        ue = 0.5 * (uc + uE); uw = 0.5 * (uW + uc)
        conv = (ue * ue - uw * uw) / dxu[1:nx, None]
        wx = self.wx[1:nx, None]
        vn = (1 - wx) * v[0:nx - 1, 1:ny + 1] + wx * v[1:nx, 1:ny + 1]
        vs = (1 - wx) * v[0:nx - 1, 0:ny] + wx * v[1:nx, 0:ny]
        wy = self.wy[None, :]; wyS = self.wyS[None, :]
        un = (1 - wy) * uc + wy * uN
        us = (1 - wyS) * uS + wyS * uc
        conv += (un * vn - us * vs) / dy[None, :]
        diff = (self.cE[1:nx] * (uE - uc) + self.cW[1:nx] * (uW - uc)
                + self.cN[1:nx] * (uN - uc) + self.cS[1:nx] * (uS - uc))
        Ru = np.zeros_like(u)
        Ru[1:nx] = np.where(self.uact[1:nx], -conv + nu * diff, 0.0)
        # ============ v momentum (j = 1..ny-1)
        vc = v[:, 1:ny]; vN = v[:, 2:ny + 1]; vS = v[:, 0:ny - 1]
        vp = np.concatenate([np.zeros((1, ny + 1)), v, vgh[None, :]], axis=0)
        vE = vp[2:, 1:ny]; vW = vp[0:nx, 1:ny]
        vn = 0.5 * (vc + vN); vs = 0.5 * (vS + vc)
        conv = (vn * vn - vs * vs) / dyv[None, 1:ny]
        wyv = self.wyv[None, 1:ny]
        ue = (1 - wyv) * u[1:nx + 1, 0:ny - 1] + wyv * u[1:nx + 1, 1:ny]
        uw = (1 - wyv) * u[0:nx, 0:ny - 1] + wyv * u[0:nx, 1:ny]
        wxv = self.wxv[:, None]; wxvW = self.wxvW[:, None]
        ve = (1 - wxv) * vc + wxv * vE
        vw = (1 - wxvW) * vW + wxvW * vc
        conv += (ue * ve - uw * vw) / dx[:, None]
        diff = (self.cEv[:, 1:ny] * (vE - vc) + self.cWv[:, 1:ny] * (vW - vc)
                + self.cNv[:, 1:ny] * (vN - vc) + self.cSv[:, 1:ny] * (vS - vc))
        Rv = np.zeros_like(v)
        Rv[:, 1:ny] = np.where(self.vact[:, 1:ny], -conv + nu * diff, 0.0)
        return Ru, Rv

    # ------------------------------------------------------------------
    def _project(self, us, vs, p, dtk):
        nx, ny = self.nx, self.ny
        xf, xc, dxu, dyv = self.xf, self.xc, self.dxu, self.dyv
        div = (us[1:] - us[:-1]) / self.dx[:, None] + (vs[:, 1:] - vs[:, :-1]) / self.dy[None, :]
        phi = self.poisson(div * self.area / dtk)
        us[1:nx] -= dtk * np.where(self.uact[1:nx], (phi[1:] - phi[:-1]) / dxu[1:nx, None], 0.0)
        us[nx] -= dtk * (0.0 - phi[nx - 1]) / (xf[nx] - xc[nx - 1])
        vs[:, 1:ny] -= dtk * np.where(self.vact[:, 1:ny], (phi[:, 1:] - phi[:, :-1]) / dyv[None, 1:ny], 0.0)
        return us, vs, p + phi

    def step(self):
        a = (8 / 15, 5 / 12, 3 / 4); b = (0.0, -17 / 60, -5 / 12)
        nx, ny, dt = self.nx, self.ny, self.dt
        xf, dx, dxu, dyv = self.xf, self.dx, self.dxu, self.dyv
        u, v, p, vgh = self.u, self.v, self.p, self.vgh
        Rup = Rvp = None
        for k in range(3):
            Ru, Rv = self.rhs(u, v, vgh)
            dtk = (a[k] + b[k]) * dt
            if k == 0:
                us = u + dt * a[k] * Ru; vs = v + dt * a[k] * Rv
            else:
                us = u + dt * (a[k] * Ru + b[k] * Rup); vs = v + dt * (a[k] * Rv + b[k] * Rvp)
            # incremental form: subtract old pressure gradient
            us[1:nx] -= dtk * np.where(self.uact[1:nx], (p[1:] - p[:-1]) / dxu[1:nx, None], 0.0)
            vs[:, 1:ny] -= dtk * np.where(self.vact[:, 1:ny], (p[:, 1:] - p[:, :-1]) / dyv[None, 1:ny], 0.0)
            # outlet convective BC (predictor), then corrected by projection
            us[nx] = u[nx] - dtk * self.Uc * (u[nx] - u[nx - 1]) / (xf[nx] - xf[nx - 1])
            vgh = vgh - dtk * self.Uc * (vgh - v[nx - 1]) / dx[nx - 1]
            us, vs, p = self._project(us, vs, p, dtk)
            u, v = us, vs
            Rup, Rvp = Ru, Rv
        self.u, self.v, self.p, self.vgh = u, v, p, vgh
        self.t += dt
        self.step_count += 1

    # ------------------------------------------------------------------
    def forces(self):
        """Returns list of (Cd, Cl) per body (rho=1, U=1, D=1 -> C = 2F)."""
        u, v, p, nu = self.u, self.v, self.p, self.nu
        xf, yf, xc, yc, dx, dy = self.xf, self.yf, self.xc, self.yc, self.dx, self.dy
        out = []
        for (ia, ib, ja, jb) in self.body_idx:
            js = slice(ja, jb); is_ = slice(ia, ib)
            # pressure, linear extrapolation to the wall from the two adjacent fluid cells
            pf = p[ia - 1, js] + (p[ia - 1, js] - p[ia - 2, js]) * (xf[ia] - xc[ia - 1]) / (xc[ia - 1] - xc[ia - 2])
            pb = p[ib, js] + (p[ib, js] - p[ib + 1, js]) * (xc[ib] - xf[ib]) / (xc[ib + 1] - xc[ib])
            pbot = p[is_, ja - 1] + (p[is_, ja - 1] - p[is_, ja - 2]) * (yf[ja] - yc[ja - 1]) / (yc[ja - 1] - yc[ja - 2])
            ptop = p[is_, jb] + (p[is_, jb] - p[is_, jb + 1]) * (yc[jb] - yf[jb]) / (yc[jb + 1] - yc[jb])
            Fx = np.sum((pf - pb) * dy[js])
            Fy = np.sum((pbot - ptop) * dx[is_])
            # shear on top/bottom faces (u nodes i = ia..ib, clipped control lengths)
            ii = np.arange(ia, ib + 1)
            w = np.minimum(xc[np.minimum(ii, self.nx - 1)], xf[ib]) - np.maximum(xc[np.maximum(ii - 1, 0)], xf[ia])
            w = np.clip(w, 0, None)
            Fx += nu * np.sum(u[ii, jb] / (yc[jb] - yf[jb]) * w)
            Fx += nu * np.sum(u[ii, ja - 1] / (yf[ja] - yc[ja - 1]) * w)
            # shear on front/back faces (v nodes j = ja..jb)
            jj = np.arange(ja, jb + 1)
            wv = np.minimum(yc[np.minimum(jj, self.ny - 1)], yf[jb]) - np.maximum(yc[np.maximum(jj - 1, 0)], yf[ja])
            wv = np.clip(wv, 0, None)
            Fy += nu * np.sum(v[ia - 1, jj] / (xf[ia] - xc[ia - 1]) * wv)
            Fy -= nu * np.sum(v[ib, jj] / (xc[ib] - xf[ib]) * wv)
            out.append((2 * Fx, 2 * Fy))
        return out

    def cfl(self):
        return self.dt * (np.abs(self.u).max() / self.dxmin + np.abs(self.v).max() / self.dymin)

    def max_div(self):
        div = (self.u[1:] - self.u[:-1]) / self.dx[:, None] + (self.v[:, 1:] - self.v[:, :-1]) / self.dy[None, :]
        return np.abs(div[self.fluid]).max()

    # ------------------------------------------------------------------
    def cell_fields(self):
        """Cell-centred u, v, p, vorticity (nx, ny)."""
        u, v = self.u, self.v
        uc = 0.5 * (u[1:] + u[:-1]); vc = 0.5 * (v[:, 1:] + v[:, :-1])
        nx, ny = self.nx, self.ny
        # vorticity at corner nodes (i=1..nx-1, j=1..ny-1)
        om = ((v[1:nx, 1:ny] - v[0:nx - 1, 1:ny]) / self.dxu[1:nx, None]
              - (u[1:nx, 1:ny] - u[1:nx, 0:ny - 1]) / self.dyv[None, 1:ny])
        omp = np.pad(om, 1, mode='edge')                     # (nx+1, ny+1)
        wc = 0.25 * (omp[:-1, :-1] + omp[1:, :-1] + omp[:-1, 1:] + omp[1:, 1:])
        wc[self.solid] = 0.0
        return uc, vc, self.p.copy(), wc

    def perturb(self, amp=0.1):
        """Small transverse perturbation behind cylinder 1 to trigger shedding quickly."""
        X = self.xc[:, None]; Y = self.yf[None, :]
        self.v += amp * np.exp(-((X - 2.0) ** 2 + (Y - 0.5) ** 2) / 0.5) * self.vact

    def state(self):
        return dict(u=self.u.copy(), v=self.v.copy(), p=self.p.copy(), vgh=self.vgh.copy(), t=self.t)

    def load_state(self, st):
        self.u[:] = st['u']; self.v[:] = st['v']; self.p[:] = st['p']; self.vgh[:] = st['vgh']; self.t = float(st['t'])


# ----------------------------------------------------------------------------
# post-processing helpers
# ----------------------------------------------------------------------------

def strouhal(t, cl, t_start=None):
    """St from mean period between upward zero crossings of (Cl - mean) after t_start."""
    t = np.asarray(t); cl = np.asarray(cl)
    if t_start is not None:
        m = t >= t_start; t, cl = t[m], cl[m]
    c = cl - cl.mean()
    s = np.sign(c)
    k = np.nonzero((s[:-1] <= 0) & (s[1:] > 0))[0]
    if len(k) < 3:
        return np.nan
    tz = t[k] - c[k] * (t[k + 1] - t[k]) / (c[k + 1] - c[k])     # linear interp of crossings
    T = np.diff(tz)
    return 1.0 / T.mean()


def stats(t, cd, cl, t_start):
    t = np.asarray(t); m = t >= t_start
    cd = np.asarray(cd)[m]; cl = np.asarray(cl)[m]
    return dict(Cd_mean=cd.mean(), Cd_rms=cd.std(), Cl_mean=cl.mean(), Cl_rms=cl.std(),
                Cl_amp=0.5 * (cl.max() - cl.min()), St=strouhal(t[m], cl))


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------

class Case:
    """Build grid + solver, run, log forces, write HDF5 snapshots."""

    def __init__(self, Re=150.0, S=None, h=1/64, dt=None, cfl_target=0.6, out=None, **grid_kw):
        self.xf, self.yf, self.bodies, self.S = make_grid(S=S, h=h, **grid_kw)
        nx, ny = len(self.xf) - 1, len(self.yf) - 1
        if dt is None:
            # explicit RK3 limits: convective ~1.73, viscous ~2.5 (scaled by cfl_target)
            dxm, dym = np.diff(self.xf).min(), np.diff(self.yf).min()
            dt_c = cfl_target * 1.73 / (2.0 / dxm + 1.5 / dym)
            dt_v = cfl_target * 2.5 * Re / (2 / dxm**2 + 2 / dym**2)
            dt = min(dt_c, dt_v)
            dt = float(f"{dt:.1g}")                      # round to 1 significant digit
        self.solver = Solver(self.xf, self.yf, self.bodies, Re, dt)
        self.Re, self.h, self.dt = Re, h, dt
        self.hist = {'t': [], 'Cd': [], 'Cl': []}
        self.out = out
        self._h5 = None
        print(f"grid {nx} x {ny} = {nx*ny} cells, fluid {self.solver.nf}, dt = {dt}, "
              f"Poisson factorisation {self.solver.poisson_factor_time:.1f} s, S = {self.S}")

    # -- HDF5 snapshots ------------------------------------------------
    def _open_h5(self):
        import h5py
        s = self.solver
        os.makedirs(os.path.dirname(os.path.abspath(self.out)), exist_ok=True)
        f = h5py.File(self.out, 'w')
        f.attrs['Re'] = self.Re; f.attrs['dt'] = self.dt; f.attrs['S'] = -1.0 if self.S is None else self.S
        f.attrs['bodies'] = np.array(self.bodies)
        f['x'] = s.xc; f['y'] = s.yc; f['dx'] = s.dx; f['dy'] = s.dy
        f['xf'] = s.xf; f['yf'] = s.yf; f['solid'] = s.solid
        for name in ('u', 'v', 'p', 'w'):
            f.create_dataset(name, shape=(0, s.nx, s.ny), maxshape=(None, s.nx, s.ny),
                             chunks=(1, s.nx, s.ny), dtype='f4', compression='gzip', compression_opts=1)
        f.create_dataset('t', shape=(0,), maxshape=(None,), dtype='f8')
        self._h5 = f

    def snapshot(self):
        if self._h5 is None:
            self._open_h5()
        f = self._h5; n = f['t'].shape[0]
        uc, vc, p, w = self.solver.cell_fields()
        for name, arr in zip(('u', 'v', 'p', 'w'), (uc, vc, p, w)):
            f[name].resize(n + 1, axis=0); f[name][n] = arr.astype('f4')
        f['t'].resize(n + 1, axis=0); f['t'][n] = self.solver.t
        f.flush()

    def save_hist(self):
        if self._h5 is not None:
            f = self._h5
            for name in ('t', 'Cd', 'Cl'):
                key = 'hist_' + name
                if key in f: del f[key]
                f[key] = np.asarray(self.hist[name])
            f.flush()

    # -- time loop -----------------------------------------------------
    def run(self, T, snap_every=None, log_every=2.0, t_snap_start=0.0, perturb=True, callback=None):
        s = self.solver
        if perturb and s.step_count == 0:
            s.perturb()
        t_end = s.t + T
        next_log = s.t + log_every
        next_snap = max(t_snap_start, s.t) if snap_every else np.inf
        t0 = time.time(); n0 = s.step_count
        while s.t < t_end - 1e-12:
            s.step()
            F = s.forces()
            self.hist['t'].append(s.t); self.hist['Cd'].append([f[0] for f in F]); self.hist['Cl'].append([f[1] for f in F])
            if snap_every and s.t >= next_snap - 1e-9:
                self.snapshot(); next_snap += snap_every
            if s.t >= next_log - 1e-9:
                el = time.time() - t0; sps = (s.step_count - n0) / el
                print(f"t={s.t:8.3f}  Cd={' '.join(f'{f[0]:.4f}' for f in F)}  Cl={' '.join(f'{f[1]:+.4f}' for f in F)}"
                      f"  CFL={s.cfl():.3f}  div={s.max_div():.1e}  {sps:.1f} steps/s  ETA {(t_end-s.t)/self.dt/sps/60:.1f} min",
                      flush=True)
                next_log += log_every
                if callback: callback(self)
            if not np.isfinite(F[0][0]):
                raise RuntimeError("diverged")
        self.save_hist()
        return self

    def hist_arrays(self):
        return (np.asarray(self.hist['t']), np.asarray(self.hist['Cd']), np.asarray(self.hist['Cl']))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--Re', type=float, default=150)
    ap.add_argument('--S', type=float, default=None, help='gap between cylinders (None = single)')
    ap.add_argument('--h', type=float, default=1/64)
    ap.add_argument('--dt', type=float, default=None)
    ap.add_argument('--T', type=float, default=150)
    ap.add_argument('--snap', type=float, default=None, help='snapshot interval')
    ap.add_argument('--tsnap', type=float, default=0.0, help='start snapshots at this time')
    ap.add_argument('--out', type=str, default=None)
    a = ap.parse_args()
    c = Case(Re=a.Re, S=a.S, h=a.h, dt=a.dt, out=a.out)
    c.run(a.T, snap_every=a.snap, t_snap_start=a.tsnap)
    t, cd, cl = c.hist_arrays()
    for b in range(cd.shape[1]):
        print(b, stats(t, cd[:, b], cl[:, b], t_start=t[-1] - 40))
