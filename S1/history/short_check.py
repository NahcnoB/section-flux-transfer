"""Check the map using independent direct scalar interpolants, no assembled weights."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path
from short_grid import short_shifts

def run():
    z=short_shifts()
    g=(np.arange(64)-31.5)/32
    h=(np.arange(80)-39.5)/40
    X,Y=np.meshgrid(h,h)
    d=np.sqrt(X**2+Y**2)-.5
    wet=d>0.
    T=np.array([(y,x)for y in g for x in g if x*x+y*y>.25])
    corner=np.max(abs(T),axis=1)<.5
    q=np.sqrt(np.sum(T*T,axis=1))-.5
    def interp(z):
        A=np.zeros((80,80))
        A[wet]=z
        return RegularGridInterpolator((h,h),A)(T)
    frac=interp(1.)
    mixed=frac<1.-1e-12
    assert len(T)==3284 and sum(corner)==212 and sum(mixed&corner)==44 and min(frac)>0
    stats={}
    def check(label,a,b):
        err=float(np.max(abs(a-b)))
        stats[label]=max(err,stats.get(label,0.))
        assert err<1e-12
    with np.load('data/short_means.npz',allow_pickle=False) as bank:
        for suffix in ('','_aligned'):
            for j in range(2):
                for v in range(2):
                    u=bank['fine'+suffix][j,v]
                    b=bank['base'+suffix][j,v]
                    check('base',b,z['base'+suffix][j,v])
                    check('half',bank['half'+suffix][j,v]-b,z['half'+suffix][j,v])
                    zero=interp(u)
                    check('zero',zero-b,z['zero'+suffix][j,v])
                    wall=np.where(mixed,interp(u/d[wet])*q/frac,zero)
                    check('wall',wall-b,z['wall'+suffix][j,v])
    peak=max(np.linalg.norm((z[k+'_aligned']-z[k])[j][:,corner])/np.linalg.norm(z['base'][j][:,corner])*100. for k in ('half','zero','wall')for j in range(2))
    print('PASS independent bilinear maps',stats)
    print('Clock shift sensitivity peak, % of short h32 mean norm',peak)
    print('Minimum of all wet weights summed on a stencil',frac.min())
    print('Minimum of all wet distances on h40',d[wet].min())
if __name__=='__main__':run()
