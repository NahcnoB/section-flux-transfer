"""Cross-check independently assembled programs and aggregate conditions."""
import pandas as pd,numpy as np
from pathlib import Path
out=Path('result')
def read(k):return pd.read_csv(out/(k+'.csv'),float_precision='round_trip')
x,p,z,d,f,l=[read('v6_'+k)for k in ['cases','path','scale','reduced','full','limits']]
key=['i','site','variant'];idx=key+['delta']
def test(a,b):
    diff=max(abs(a-b));print('max. difference',diff);assert diff<1.e-8
a=d.set_index(idx).sort_index()
b=f.set_index(idx).sort_index()
assert len(a)==64 and a.index.equals(b.index)
for k in ['t','fixed_delta']:test(a[k],b[k])
base=x.set_index(key).sort_index()
u=z.set_index(key).sort_index()
assert base.index.is_unique and base.index.equals(u.index)
assert (u.t<=base.t+1e-8).all() and (u.held_t<=base.t+1e-8).all()
for tol,t in [('delta','t'),('held_delta','held_t')]:
    assert (u[t][base.fixed_delta<=u[tol]+1e-10]<1e-8).all()
    assert (u[t][base.fixed_delta>u[tol]+1e-8]>1e-8).all()
for _,r in p.groupby(key):
    assert len(r)==30
    slopes=np.diff(r.t)/np.diff(r.delta)
    assert slopes.max()<1.e-7 and np.diff(slopes).min()>-1.e-6
for k in ['all','dns']:
    orig=read('report_edge').query('scope==@k').set_index(['i','site']).sort_index()
    name='base' if k=='all' else k
    new=x.query('variant==@name and r>=.25').set_index(['i','site']).sort_index()
    assert orig.index.equals(new.index)
    test(new.t,orig.min_peak)
m=read('v6_internal');assert len(m)==385
assert read('v6_full_inside').error.max()<1e-8
a=read('v6_columns').groupby(['i','site']).output.sum().sort_index()
b=x.query("variant=='base'").set_index(['i','site']).sort_index()
test(a,b.t)
test(x.query("variant=='base' and r>=.25").set_index(['i','site']).Qerror.sort_index(),
     read('flux').query("method=='base' and r>=.25").set_index(['i','site']).Q.sort_index())
for k in ['base','dns']:
    old=x.query('variant==@k').set_index(['i','site']).sort_index()
    check=l.query('variant==@k').set_index(['i','site']).sort_index()
    test(old.t,check.t);test(old.fixed_delta,check.fixed_delta)
print('Cross-checks passed. Repeated sites share the same simulation.')
