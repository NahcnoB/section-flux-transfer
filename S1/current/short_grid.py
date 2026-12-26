"""Short-run sensitivity at r=.5, Re=150, g=5. Use only time means on wet centers.
Run from S1 as python -B short_grid.py. The short archive differs in discard and domain.
"""
from pathlib import Path
import csv,hashlib
import numpy as np

def grid(m):
    z=(np.arange(2*m)+.5)/m-1.
    X,Y=np.meshgrid(z,z)
    d=np.hypot(X,Y)-.5
    W=d>0.
    c=(np.maximum(abs(X[W]),abs(Y[W]))<.5)
    return X,Y,d,W,c

def weights():
    x,y,d,W,c=grid(32)
    X,Y,D,V,_=grid(40)
    # q := fine-grid fractional index of a coarse wet center.
    qx,qy=[a[W]*40+39.5 for a in (x,y)]
    a=qx.astype(int); b=qy.astype(int)
    ix=np.stack([a,a+1,a,a+1])
    iy=np.stack([b,b,b+1,b+1])
    assert min(ix.min(),iy.min())>=0 and max(ix.max(),iy.max())<80
    st=V[iy,ix]
    fract=(1.-abs(ix-qx))*(1.-abs(iy-qy))
    assert np.all(st.any(axis=0)) and np.min(fract)>0
    assert max(abs(np.sum(fract,axis=0)-1))<1e-13
    for v,u in ((X,x),(Y,y)):
        assert np.max(abs(np.sum(fract*v[iy,ix],axis=0)-u[W]))<1e-13
    # Dry nodes give zero. A zero-weight dummy index keeps the gather in bounds.
    idx=np.zeros(V.shape,dtype=np.int64);idx[V]=np.arange(V.sum())
    ids=idx[iy,ix]
    zero=fract*st
    wall=zero.copy()
    mixed=~st.all(axis=0)
    dist=D[iy,ix]
    # Interpolate u/d on wet neighbors of mixed stencils and multiply by target d.
    # This is not a wet-weight normalization of the velocity itself.
    wall[:,mixed]*=d[W][mixed]/dist[:,mixed]/zero[:,mixed].sum(axis=0)
    assert np.min(wall)>=0 and np.all(wall[~st]==0.)
    assert max(abs(np.sum(wall*dist,axis=0)[mixed]-d[W][mixed]))<1e-13
    assert np.array_equal(zero[:,~mixed],wall[:,~mixed])
    return ids,{'zero':zero,'wall':wall},mixed,c

def short_shifts(source='data/short_means.npz'):
    ids,Q,mixed,c=weights()
    with np.load(source,allow_pickle=False) as z:
        assert all(z[k]==v for k,v in [('r',.5),('S',5),('Re',150),('start',91),('stop',991),('discard',600)])
        for k,m,dt in [('base',32,.00625),('half',32,.003125),('fine',40,.005)]:
            wet=grid(m)[3]
            assert hashlib.sha256(wet.tobytes()).hexdigest()==str(z[k+'_mask'])
            assert z[k].shape==z[k+'_aligned'].shape==(2,2,wet.sum())
            assert z[k+'_h']==1/m and z[k+'_dt']==dt
            assert np.max(abs(z[k+'_times']-np.array([609.1,699.])+0.-dt))<1e-7
        assert np.max(abs(z['common_times']-[609.10625,699.003125]))<1e-10
        out={}
        for suffix in ('','_aligned'):
            base,half,fine=[z[k+suffix]for k in ('base','half','fine')]
            out['base'+suffix]=base
            out['half'+suffix]=half-base
            for k,w in Q.items():
                out[k+suffix]=np.sum(fine[...,ids]*w,axis=-2)-base
            assert np.array_equal(out['zero'+suffix][...,~mixed],out['wall'+suffix][...,~mixed])
            assert all(np.isfinite(v).all()for v in out.values())
    return out

def compare(fields):
    ids,Q,mixed,c=weights()
    rows=[]
    for s in ('','_aligned'):
        for j,site in enumerate(('front','rear')):
            base=fields['base'+s][j][:,c]
            den=np.linalg.norm(base)
            for k in ('half','zero','wall'):
                d=fields[k+s][j][:,c]
                rows.append(dict(frames='native' if not s else 'common',site=site,shift=k,
                    cells=int(c.sum()),mixed_cells=int(mixed[c].sum()),
                    base_rms=float(den/np.sqrt(c.sum())),delta_rms=float(np.linalg.norm(d)/np.sqrt(c.sum())),
                    delta_pct_mean=float(100*np.linalg.norm(d)/den),
                    mixed_pct_sq=float(100*np.sum(d[:,mixed[c]]**2)/np.sum(d**2)),
                    max_vector=float(np.linalg.norm(d,axis=0).max()),
                    shift_change_at_common_pct=float(100*np.linalg.norm((fields[k+'_aligned']-fields[k])[j][:,c])/den)))
    return rows

if __name__=='__main__':
    out=short_shifts()
    rows=compare(out)
    root=Path('result');root.mkdir(exist_ok=True)
    np.savez_compressed(root/'short_delta.npz',**out)
    with (root/'short_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('PASS short-run mean transfer on two patches',len(rows),'sensitivity rows')
