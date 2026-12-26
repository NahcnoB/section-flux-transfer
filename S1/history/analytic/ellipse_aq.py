"""Exact vertical opening, common sections, and an averaged zero extension.

Run after ellipse.py. The rows have the same parity, m, alpha, beta keys.
"""
import numpy as np
from scipy.linalg import solveh_banded
from ellipse import A, B, LEVELS, PHASES, geometry, velocity, mean_field, save


def aperture(x, y, m):
    xf = (x[:-1] + x[1:]) * 0.5
    # Half-height of the blocked segment measured in cells.
    b = B * m * np.sqrt(np.maximum(0, 1-(xf/A)**2))
    blocked = np.minimum(y*m+0.5, b) - np.maximum(y*m-0.5, -b)
    return 1.0 - np.clip(blocked, 0, 1)


def section_orthogonal_rows(wet, opening):
    # A face touches two columns. Project its weights away from the section
    # in each one, dropping the common multiplicative factor h/2.
    # Use the anomaly from a fully open face to avoid cancellation when
    # a face is only slightly blocked. Its projection is unchanged.
    anomaly = opening - 1.0
    left = wet[:-1] * anomaly - mean_field(anomaly, wet[:-1])
    right = wet[1:] * anomaly - mean_field(anomaly, wet[1:])
    norm = np.sqrt((left**2 + right**2).sum(axis=1))
    active = norm > 0
    scale = np.where(active, norm, 1)[:, None]
    return left / scale, right / scale, active


def project(u, wet, opening):
    # After the section step the face Gram matrix is tridiagonal. Row
    # normalization scales each nonzero diagonal to 1. Inactive equations
    # are replaced by a zero multiplier, keeping the original indexing.
    l, r, active = section_orthogonal_rows(wet, opening)
    gram = np.zeros((2,len(l)))
    gram[0] = 1
    gram[1,:-1] = (r[:-1]*l[1:]).sum(axis=1)
    esq = mean_field(u, wet)
    d = u - esq
    rhs = (l*d[:-1] + r*d[1:]).sum(axis=1)
    lam = solveh_banded(gram, rhs, lower=True)
    eaq = esq.copy()
    eaq[:-1] += lam[:,None]*l
    eaq[1:] += lam[:,None]*r
    return eaq, int(active.sum())


def check_direct(u, wet, opening, eaq, nactive):
    # Independent dense projection in the original row space.
    i = np.indices(wet.shape)[0][wet]
    q = np.eye(wet.shape[0])[:, i]
    f = np.zeros((len(q)-1,len(i)))
    pos = np.full(wet.shape,-1,dtype=int)
    pos[wet] = np.arange(len(i))
    for shift in (0,1):
        j, k = np.nonzero(wet[shift:shift+len(f)])
        f[j,pos[j+shift,k]] = 0.5*opening[j,k]
    c = np.vstack((q,f))
    lam, _, rank, _ = np.linalg.lstsq(c.T,u[wet],rcond=1.e-12)
    assert rank == len(q)+nactive
    return np.max(abs(c.T @ lam - eaq[wet]))


def run(m, a, b, parity):
    x, y, s, wet, strip, _, _ = geometry(m,a,b)
    u, v = velocity(x,y,s,parity)
    opening = aperture(x,y,m)
    orphan = (opening > 0) & ~wet[:-1] & ~wet[1:]
    eaq, nactive = project(u, wet, opening)
    dense = check_direct(u,wet,opening,eaq,nactive) if m==LEVELS[0] else None
    if dense is not None:
        assert dense < 1.e-12
    face = lambda d: (opening*(d[:-1]+d[1:])).sum(axis=1)*0.5
    aq = u-eaq
    cmax = max(abs(aq.sum(axis=1)).max(),abs(face(aq)).max())
    assert cmax < 1.e-11
    esq = mean_field(u,wet)
    efq = mean_field(u,strip)+mean_field(u,wet & ~strip)
    norm = np.sqrt((u*u+v*v).sum())
    pct = lambda e: 100*np.sqrt((e*e).sum())/norm
    assert pct(eaq)+1.e-12 >= pct(esq)
    if parity=='odd' and b==0:
        assert pct(eaq) < 1.e-11
    return dict(parity=parity,m=m,h=1.0/m,alpha=a,beta=b,
                independent_faces=nactive, nboundary=int(((opening>0)&(opening<1)).sum()),
                ndrydry=int(orphan.sum()), open_drydry=opening[orphan].sum()/m,
                max_drydry_fraction=opening[orphan].max(initial=0),
                aq_pct=pct(eaq), sq_pct=pct(esq), fq_pct=pct(efq),
                aq_max_flux=abs(face(u)).max()/m,
                fq_max_flux=abs(((wet[:-1]&wet[1:])*(u[:-1]+u[1:])).sum(axis=1)).max()/(2*m),
                constrained_max=cmax, dense_max=dense)


def main():
    data, summary = [], []
    for parity in ('even','odd'):
        for m in LEVELS:
            rows = [run(m,a,b,parity) for a in PHASES for b in PHASES]
            data.extend(rows)
            nbelow = sum(z['aq_pct']+1.e-10<z['fq_pct'] for z in rows)
            nabove = sum(z['aq_pct']>z['fq_pct']+1.e-10 for z in rows)
            row = dict(parity=parity,m=m,h=1.0/m,n=len(rows),below=nbelow,above=nabove,
                       drydry_masks=sum(z['ndrydry']>0 for z in rows))
            row['flux_below'] = sum(z['aq_max_flux']+1.e-12<z['fq_max_flux'] for z in rows)
            for key in ('aq_pct','aq_max_flux','fq_max_flux','ndrydry','nboundary','open_drydry',
                        'max_drydry_fraction','independent_faces'):
                vals = [z[key] for z in rows]
                for name,agg in (('min',np.min),('median',np.median),('max',np.max)):
                    row[key+'_'+name] = float(agg(vals))
                row[key+'_centered'] = vals[0]
            summary.append(row)
            print(parity,m,*(f'{k}={row[k]:.7g}' for k in ('aq_pct_min','aq_pct_median',
                'aq_pct_max','ndrydry_min','ndrydry_median','ndrydry_max','drydry_masks',
                'max_drydry_fraction_max','below','above')))
    save('ellipse_aq.csv',data)
    save('ellipse_aq_summary.csv',summary)
    for key in ('constrained_max','dense_max'):
        vals = [z[key] for z in data if z[key] is not None]
        print(key, len(vals), f'{max(vals):.5g}')


if __name__=='__main__':
    main()
