"""dns2d_ib.py -- curved bodies (rounded squares up to circles) on the staggered Cartesian grid of dns2d.py.

A body is a square of side D = 1 whose corners are rounded with radius r (r = 0: square, r = 0.5: circle), described by a signed
distance function phi (negative inside). The discretisation reduces exactly to dns2d.Solver for r = 0, whose faces lie on grid lines:
  * a velocity node is closed (velocity 0) when it lies inside or on the body (phi <= 0) or when its face aperture is below AMIN;
  * continuity is written with face apertures (open fraction of each cell face), so impermeability holds at the true surface, and the
    pressure Poisson operator is assembled with the same apertures: the projection is exactly discretely divergence free;
  * the viscous flux from an open node towards a closed neighbour uses the true distance to the wall along the grid line
    (not less than DMIN_FRAC * local spacing, for the explicit stability limit);
  * forces come from a momentum balance over a grid-aligned box around each body (valid for any shape).
Convection is unchanged (closed nodes hold zero velocity).
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import dns2d

AMIN, DMIN_FRAC = 0.02, 0.10


def sdf_rounded_square(x, y, cx, cy, r, a=0.5):
    """Signed distance to a square of half side a centred at (cx, cy) with corner radius r (0 <= r <= a)."""
    qx = np.abs(x - cx) - (a - r); qy = np.abs(y - cy) - (a - r)
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r


class SolverIB(dns2d.Solver):
    def __init__(self, xf, yf, centers, r, Re, dt, Uc=1.0, box_margin=0.5):
        super().__init__(xf, yf, [], Re, dt, Uc)                    # plain channel operators (no body); rebuilt below
        self.centers, self.r = [tuple(c) for c in centers], float(r)
        nx, ny = self.nx, self.ny; xf, yf, xc, yc, dx, dy, dxu, dyv = self.xf, self.yf, self.xc, self.yc, self.dx, self.dy, self.dxu, self.dyv
        phi = self.phi
        pu = phi(xf[:, None], yc[None, :]); pv = phi(xc[:, None], yf[None, :])              # at u and v nodes
        # ---- face apertures (open fraction), sampled along each face near the bodies
        au = np.ones((nx + 1, ny)); av = np.ones((nx, ny + 1)); K = 33; s = np.linspace(0.0, 1.0, K)
        iu, ju = np.nonzero(pu < 2.0 * np.maximum(dxu[:, None], dy[None, :]))             # u faces: x = xf[i], y in [yf[j], yf[j+1]]
        if len(iu):
            au[iu, ju] = 1.0 - self._inside_fraction(phi(xf[iu][:, None], yf[ju][:, None] + s[None, :] * dy[ju][:, None]))
        iv, jv = np.nonzero(pv < 2.0 * np.maximum(dx[:, None], dyv[None, :]))              # v faces: y = yf[j], x in [xf[i], xf[i+1]]
        if len(iv):
            av[iv, jv] = 1.0 - self._inside_fraction(phi(xf[iv][:, None] + s[None, :] * dx[iv][:, None], yf[jv][:, None]))
        closed_u = (pu <= 1e-12) | (au < AMIN); closed_v = (pv <= 1e-12) | (av < AMIN)
        au[closed_u] = 0.0; av[closed_v] = 0.0
        self.au, self.av, self.closed_u, self.closed_v = au, av, closed_u, closed_v
        self.uact = self.uact & ~closed_u; self.vact = self.vact & ~closed_v
        self.u[closed_u] = 0.0; self.v[closed_v] = 0.0
        # ---- viscous coefficients next to the wall: true wall distance along the grid line
        self._wall_coefficients(pu, pv)
        # ---- cells: used by the Poisson system if any of their faces is open; "solid" (for output) if the centre is inside
        aper_sum = au[1:] + au[:-1] + av[:, 1:] + av[:, :-1]
        self.fluid = aper_sum > 0.0; self.solid = phi(xc[:, None], yc[None, :]) <= 0.0
        self._build_poisson_ib()
        # ---- force boxes
        self.boxes = []
        for (cx, cy) in self.centers:
            iL = int(np.argmin(abs(xf - (cx - 0.5 - box_margin)))); iR = int(np.argmin(abs(xf - (cx + 0.5 + box_margin))))
            jB = int(np.argmin(abs(yf - (cy - 0.5 - box_margin)))); jT = int(np.argmin(abs(yf - (cy + 0.5 + box_margin))))
            self.boxes.append((iL, iR, jB, jT))
        self.bodies = [(cx - 0.5, cx + 0.5, cy - 0.5, cy + 0.5) for (cx, cy) in self.centers]
        self._F = [(0.0, 0.0) for _ in self.centers]

    # ------------------------------------------------------------------ geometry helpers
    def phi(self, x, y):
        out = None
        for (cx, cy) in self.centers:
            p = sdf_rounded_square(x, y, cx, cy, self.r); out = p if out is None else np.minimum(out, p)
        return out

    @staticmethod
    def _inside_fraction(ph):
        """Fraction of each sampled segment (rows of ph, uniform samples) lying inside the body (phi <= 0), with linear roots."""
        a, b = ph[:, :-1], ph[:, 1:]; ina, inb = a <= 0.0, b <= 0.0
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(ina != inb, a / (a - b), 0.0)                       # crossing position within the sub-interval
        frac = np.where(ina & inb, 1.0, np.where(ina & ~inb, t, np.where(~ina & inb, 1.0 - t, 0.0)))
        return frac.mean(1)

    def _wall_dist(self, x0, y0, ex, ey, L):
        """Distance from open points (x0, y0) along the unit grid direction (ex, ey) to the body surface, for neighbours at distance L
        that are closed (bisection on phi; the start is outside, the end inside or on the surface)."""
        lo = np.zeros_like(L); hi = L.copy()
        for _ in range(40):
            mid = 0.5 * (lo + hi); inside = self.phi(x0 + mid * ex, y0 + mid * ey) <= 0.0
            hi = np.where(inside, mid, hi); lo = np.where(inside, lo, mid)
        return 0.5 * (lo + hi)

    def _wall_coefficients(self, pu, pv):
        nx, ny = self.nx, self.ny; xf, yf, xc, yc, dx, dy, dxu, dyv = self.xf, self.yf, self.xc, self.yc, self.dx, self.dy, self.dxu, self.dyv
        # neighbours strictly inside the body: the wall lies between the two nodes. A neighbour exactly on the surface keeps the regular
        # spacing (the wall is at that node), which is also what dns2d.Solver does at the corner columns of a square.
        body_u = pu < -1e-9; body_v = pv < -1e-9
        # u nodes (i = 1..nx-1): east/west neighbours at distance dx[i], dx[i-1]; north/south at dyv[j+1], dyv[j]
        I, J = np.nonzero(self.uact)
        def upd(coef, m, ex, ey, L, cv):
            if m.any():
                d = self._wall_dist(xf[I[m]], yc[J[m]], ex, ey, L[m]); d = np.maximum(d, DMIN_FRAC * L[m])
                coef[I[m], J[m]] = 1.0 / (d * cv[m])
        m = body_u[np.minimum(I + 1, nx), J] & (I + 1 <= nx);  upd(self.cE, m, 1.0, 0.0, dx[np.minimum(I, nx - 1)], dxu[I])
        m = body_u[np.maximum(I - 1, 0), J] & (I - 1 >= 0);    upd(self.cW, m, -1.0, 0.0, dx[np.maximum(I - 1, 0)], dxu[I])
        m = (J + 1 <= ny - 1) & body_u[I, np.minimum(J + 1, ny - 1)]; upd(self.cN, m, 0.0, 1.0, dyv[np.minimum(J + 1, ny)], dy[J])
        m = (J - 1 >= 0) & body_u[I, np.maximum(J - 1, 0)];           upd(self.cS, m, 0.0, -1.0, dyv[J], dy[J])
        # v nodes (j = 1..ny-1): north/south neighbours at distance dy[j], dy[j-1]; east/west at dxu[i+1], dxu[i]
        I, J = np.nonzero(self.vact)
        def updv(coef, m, ex, ey, L, cv):
            if m.any():
                d = self._wall_dist(xc[I[m]], yf[J[m]], ex, ey, L[m]); d = np.maximum(d, DMIN_FRAC * L[m])
                coef[I[m], J[m]] = 1.0 / (d * cv[m])
        m = body_v[I, np.minimum(J + 1, ny)] & (J + 1 <= ny);  updv(self.cNv, m, 0.0, 1.0, dy[np.minimum(J, ny - 1)], dyv[J])
        m = body_v[I, np.maximum(J - 1, 0)] & (J - 1 >= 0);    updv(self.cSv, m, 0.0, -1.0, dy[np.maximum(J - 1, 0)], dyv[J])
        m = (I + 1 <= nx - 1) & body_v[np.minimum(I + 1, nx - 1), J]; updv(self.cEv, m, 1.0, 0.0, dxu[np.minimum(I + 1, nx)], dx[I])
        m = (I - 1 >= 0) & body_v[np.maximum(I - 1, 0), J];           updv(self.cWv, m, -1.0, 0.0, dxu[I], dx[I])

    # ------------------------------------------------------------------ pressure
    def _build_poisson_ib(self):
        nx, ny = self.nx, self.ny; xc, yc, xf, dx, dy = self.xc, self.yc, self.xf, self.dx, self.dy
        fluid, au, av = self.fluid, self.au, self.av
        idx = -np.ones((nx, ny), int); nf = int(fluid.sum()); idx[fluid] = np.arange(nf); self.idx, self.nf = idx, nf
        I, J = np.nonzero(fluid); k = idx[I, J]; rows, cols, vals = [], [], []; diag = np.zeros(nf)
        def link(m, In, Jn, coef):
            ok = (coef > 0.0) & fluid[In, Jn]
            rows.append(k[m][ok]); cols.append(idx[In, Jn][ok]); vals.append(coef[ok]); np.add.at(diag, k[m][ok], -coef[ok])
        m = I < nx - 1; link(m, I[m] + 1, J[m], au[I[m] + 1, J[m]] * dy[J[m]] / (xc[I[m] + 1] - xc[I[m]]))
        m = I > 0;      link(m, I[m] - 1, J[m], au[I[m], J[m]] * dy[J[m]] / (xc[I[m]] - xc[I[m] - 1]))
        m = J < ny - 1; link(m, I[m], J[m] + 1, av[I[m], J[m] + 1] * dx[I[m]] / (yc[J[m] + 1] - yc[J[m]]))
        m = J > 0;      link(m, I[m], J[m] - 1, av[I[m], J[m]] * dx[I[m]] / (yc[J[m]] - yc[J[m] - 1]))
        m = I == nx - 1; np.add.at(diag, k[m], -dy[J[m]] / (xf[nx] - xc[nx - 1]))
        assert diag.max() < 0.0, 'a cell of the pressure system has no open face'
        A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nf, nf)).tocsc() + sp.diags(diag).tocsc()
        t0 = time.time(); self.lu = spla.splu((-A).tocsc(), permc_spec='MMD_AT_PLUS_A'); self.poisson_factor_time = time.time() - t0

    def _div(self, u, v):
        return (self.au[1:] * u[1:] - self.au[:-1] * u[:-1]) / self.dx[:, None] + (self.av[:, 1:] * v[:, 1:] - self.av[:, :-1] * v[:, :-1]) / self.dy[None, :]

    def _project(self, us, vs, p, dtk):
        nx, ny = self.nx, self.ny; xf, xc, dxu, dyv = self.xf, self.xc, self.dxu, self.dyv
        phi = self.poisson(self._div(us, vs) * self.area / dtk)
        us[1:nx] -= dtk * np.where(self.uact[1:nx], (phi[1:] - phi[:-1]) / dxu[1:nx, None], 0.0)
        us[nx] -= dtk * (0.0 - phi[nx - 1]) / (xf[nx] - xc[nx - 1])
        vs[:, 1:ny] -= dtk * np.where(self.vact[:, 1:ny], (phi[:, 1:] - phi[:, :-1]) / dyv[None, 1:ny], 0.0)
        return us, vs, p + phi

    def max_div(self):
        return np.abs(self._div(self.u, self.v)[self.fluid]).max()

    # ------------------------------------------------------------------ forces by a momentum balance over a box
    def _momentum(self, box):
        iL, iR, jB, jT = box; u, v = self.u, self.v
        Mx = float((u[iL:iR + 1, jB:jT] * self.dxu[iL:iR + 1, None] * self.dy[None, jB:jT]).sum())
        My = float((v[iL:iR, jB:jT + 1] * self.dx[iL:iR, None] * self.dyv[None, jB:jT + 1]).sum())
        return Mx, My

    def _surface_flux(self, box):
        """Net flux of x and y momentum INTO the box through its outer surface (convection, pressure, viscous) at the current state.
        x balance on u nodes iL..iR (region xc[iL-1]..xc[iR], yf[jB]..yf[jT]); y balance on v nodes, columns iL..iR-1, rows jB..jT
        (region xf[iL]..xf[iR], yc[jB-1]..yc[jT])."""
        iL, iR, jB, jT = box; u, v, p, nu = self.u, self.v, self.p, self.nu; dx, dy, dxu, dyv = self.dx, self.dy, self.dxu, self.dyv
        js = slice(jB, jT)
        # ---- x momentum: west face at xc[iL-1], east face at xc[iR]
        uw = 0.5 * (u[iL - 1, js] + u[iL, js]); ue = 0.5 * (u[iR, js] + u[iR + 1, js])
        fx = ((uw * uw + p[iL - 1, js] - nu * (u[iL, js] - u[iL - 1, js]) / dx[iL - 1]) - (ue * ue + p[iR, js] - nu * (u[iR + 1, js] - u[iR, js]) / dx[iR])) @ dy[js]
        ii = np.arange(iL, iR + 1); wx = self.wx[ii]
        for jf, sgn in ((jB, 1.0), (jT, -1.0)):                              # south (flux in) and north (flux out) faces at yf[jf]
            vf = (1 - wx) * v[ii - 1, jf] + wx * v[ii, jf]; wy = self.wyv[jf]
            uf = (1 - wy) * u[ii, jf - 1] + wy * u[ii, jf]; dudy = (u[ii, jf] - u[ii, jf - 1]) / dyv[jf]
            fx += sgn * float(((uf * vf - nu * dudy) * dxu[ii]).sum())
        # ---- y momentum: south face at yc[jB-1], north face at yc[jT]
        ic = slice(iL, iR)
        vs_ = 0.5 * (v[ic, jB - 1] + v[ic, jB]); vn = 0.5 * (v[ic, jT] + v[ic, jT + 1])
        fy = ((vs_ * vs_ + p[ic, jB - 1] - nu * (v[ic, jB] - v[ic, jB - 1]) / dy[jB - 1]) - (vn * vn + p[ic, jT] - nu * (v[ic, jT + 1] - v[ic, jT]) / dy[jT])) @ dx[ic]
        jj = np.arange(jB, jT + 1); wyv = self.wyv[jj]
        for if_, sgn in ((iL, 1.0), (iR, -1.0)):                             # west (in) and east (out) faces at xf[if_]
            uf = (1 - wyv) * u[if_, jj - 1] + wyv * u[if_, jj]; wxf = self.wx[if_]
            vf = (1 - wxf) * v[if_ - 1, jj] + wxf * v[if_, jj]; dvdx = (v[if_, jj] - v[if_ - 1, jj]) / dxu[if_]
            fy += sgn * float(((uf * vf - nu * dvdx) * dyv[jj]).sum())
        return float(fx), fy

    def step(self):
        m0 = [self._momentum(b) for b in self.boxes]; f0 = [self._surface_flux(b) for b in self.boxes]
        super().step()
        out = []
        for b, (mx0, my0), (fx0, fy0) in zip(self.boxes, m0, f0):
            mx1, my1 = self._momentum(b); fx1, fy1 = self._surface_flux(b)
            Fx = 0.5 * (fx0 + fx1) - (mx1 - mx0) / self.dt; Fy = 0.5 * (fy0 + fy1) - (my1 - my0) / self.dt
            out.append((2.0 * Fx, 2.0 * Fy))
        self._F = out

    def forces(self):
        return self._F
