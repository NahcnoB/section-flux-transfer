"""A posteriori lower limits and a reference-free tolerance sweep."""
from analysis import *
from scipy.optimize import minimize, LinearConstraint
from scipy.linalg import qr
def groups(s):
 d={}
 for j in range(63):
  left,right=s.W[:,j],s.W[:,j+1]
  if np.array_equal(left,right):continue
  k=j if left.sum()>right.sum() else j+1
  idx=np.full((64,64),-1);idx[s.W]=np.arange(len(s.ix))
  a=idx[left^right,k];a=a[s.ix[a]]
  if not len(a):continue
  assert k not in d
  z=(s.labs==k)&s.ix;z[a]=False
  assert z.any()
  d[k]=(a,z.nonzero()[0])
 return d
def cliprule(u,d,eps):
 out=u.copy()
 for a,z in d.values():
  total=u[a].sum()
  drop=total-np.clip(total,-2*eps/h,2*eps/h)
  out[a]-=drop/len(a);out[z]+=drop/len(z)
 return out
def run():
 x=pd.read_csv(results/'cases.csv')
 meta=pd.read_csv(data/'design.csv',float_precision='round_trip')
 bundle=np.load(data/'means.npz');info={r:Grid(r)for r in x.r.unique()}
 groups0={r:groups(s) for r,s in info.items()};rows=[]
 checked=set();delta=0.;kkt=0.
 for rec in meta.itertuples(index=False):
  i=rec.i;s=info[rec.r];j=int(rec.region=='rear_corner');c=s.c
  b=np.split(bundle['a%d'%i][j],2,axis=0)[0]
  t=900 if i<210 else 1
  B=bundle['d%d'%i][j]
  d=s.apply(B);sq=d['SQ']
  for eps in [0.,.00025,.0005,.001,.002,.004,.008,.016,.032,.064]:
   u=cliprule(sq[0],groups0[rec.r],eps)
   qmax=abs(s.obs['Q']@u).max();fmax=abs(s.obs['F']@u).max()
   assert fmax<eps+1e-12 and qmax<1e-12
   if eps==0:
    delta=max(delta,abs(u-d['FQ'][0]).max())
    assert delta<1e-10
   if eps==.064:assert np.max(abs(u-sq[0]))<1e-10
   if rec.r not in checked and eps==.002:
    # Independent SLSQP on the small nontrivial column blocks (one face per group).
    for a,z in groups0[rec.r].values():
     cells=np.r_[a,z];ref=d['B'][0,cells]
     C=np.stack([np.ones(len(cells)),np.arange(len(cells))<len(a)])
     fun=lambda y:.5*np.sum((y-ref)**2)
     opt=minimize(fun,ref*0,jac=lambda y:y-ref,method='SLSQP',constraints=[LinearConstraint(C[:1],0.,0.),LinearConstraint(C[1:],-2*eps/h,2*eps/h)],options=dict(ftol=1e-13))
     assert opt.success
     kkt=max(kkt,max(abs(opt.x-u[cells])))
    checked.add(rec.r)
   vec=np.array([u,sq[1]])[:,c]
   E=np.sqrt(1e4/rec.N*(rec.ss+h*h*t*np.sum(vec*(vec-2*b[:,c]))))
   L=np.sqrt(1e4*h*h*t/rec.N*sum(max(0,abs(b[0,p].sum())-2*eps/h)**2/len(p)for p in s.strips.values()))
   H=np.sqrt(max(0,1e4/rec.N*(rec.ss-h*h*t*np.sum(b[:,c]**2)))+L*L)
   assert E>=H-1e-10
   rows.append(dict(i=i,site=['front','rear'][j],r=rec.r,eps=eps,error=E,L=L,H=H,Qmax=qmax,Fmax=fmax,**{k:rms(op@(u-b[0]))for k,op in s.obs.items()}))
 assert kkt<1e-10
 print('SLSQP',kkt,'FQ',delta)
 df=pd.DataFrame(rows)
 df.to_csv(results/'relaxation.csv',index=False)
 p=df[df.r>=.25];print(p.groupby(['site','eps'])[['error','L','H','Fmax','F','A','I']].median().round(6).to_string())
 for site,a in p.groupby('site'):
  y=a[a.eps==0].set_index('i')
  for eps,b in a.groupby('eps'):
   b=b.set_index('i');good=b.error<y.error-1e-8
   print(site,eps,good.sum(),(b.error>y.error+1e-8).sum(),[(k,int((good&(b[k]<y[k]-1e-12)).sum()))for k in ['F','A','I']])
if __name__=='__main__':run()
