"""Portable projection experiments. Run with Python 3.10+, NumPy, pandas and SciPy."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from scipy import sparse
from scipy.linalg import svd
h=1/32
data=Path('data')
results=Path('result')
results.mkdir(exist_ok=True)
def sdf(x,y,r):
 a=np.abs(x)-.5+r;b=np.abs(y)-.5+r
 return np.hypot(np.maximum(a,0),np.maximum(b,0))+np.minimum(np.maximum(a,b),0)-r
def basis(C):
 _,s,v=svd(C,full_matrices=False)
 assert not np.any((s>1e-11)&(s<1e-9))
 return v[s>1e-10]
def rms(v):return np.sqrt(np.mean(v*v))
class Grid:
 def __init__(self,r):
  X,Y=np.meshgrid(np.arange(64),np.arange(64))
  x=(X-31.5)*h;y=(Y-31.5)*h
  W=sdf(x,y,r)>0;self.W=W
  corner=(np.maximum(abs(x),abs(y))<.5)&W
  self.c=c=corner[W]
  self.ix=ix=distance_transform_edt(~corner)[W]<8
  n=W.sum();id=np.zeros_like(X)-1;id[W]=np.arange(n)
  Q=(np.arange(64)[:,None]==X[W][None,:])*1.
  F=np.zeros((63,n));A=F.copy();I=F.copy();U=F.copy()
  strips={};drydry=0;missing=0;alpha=[]
  for j in range(63):
   xf=(j-31)*h
   wall=0 if abs(xf)>.5 else .5-r+np.sqrt(max(0,r*r-max(0,abs(xf)-.5+r)**2))
   ab=np.abs(y[:,j])
   frac=np.clip((ab+.5*h-wall)/h,0,1)
   yc=np.sign(y[:,j])*(ab+.5*h*(1-frac))
   count=W[:,j].astype(int)+W[:,j+1]
   drydry+=sum((frac>0)&(count==0));missing+=frac[count==0].sum()
   alpha.append(frac)
   for k in [j,j+1]:
    b=W[:,k];idx=id[b,k]
    F[j,idx]=(count[b]==2)*.5
    A[j,idx]=frac[b]*.5
    U[j,idx]=frac[b]/count[b]
    I[j,idx]=U[j,idx]*np.maximum(0,sdf(xf,yc[b],r))/sdf(x[b,k],y[b,k],r)
   d=W[:,j]^W[:,j+1]
   if d.any():
    k=j if W[d,j].all() else j+1
    assert W[d,k].all()
    z=id[d,k]
    assert np.max(abs(Q[j]+Q[j+1]-2*F[j]-np.isin(np.arange(n),z)))<1e-12
    if c[z].any():
     assert c[z].all() and k not in strips
     strips[k]=z
  self.strips=strips
  self.obs={k:sparse.csr_matrix(h*v) for k,v in dict(Q=Q,F=F,A=A,I=I,U=U).items()}
  self.row={};self.forced={}
  # Orthogonal row spaces and induced restrictions in the scored region alone.
  for k,op in [('SQ',Q),('FQ',np.vstack([Q,F])),('AQ',np.vstack([Q,A])),('UQ',np.vstack([Q,U]))]:
   R=basis(op[:,ix]);self.row[k]=R
   T=R[:,c[ix]]
   a=basis(R[:,~c[ix]].T)
   self.forced[k]=basis(T-a.T@(a@T))
   assert abs(R-R@R.T@R).max()<1e-11
  assert len(self.forced['FQ'])==len(strips) and len(self.forced['SQ'])==0
  assert all((ix&~c&(X[W]==j)).any() for j in np.unique(X[corner]))
  self.labs=X[W]
  self.info=dict(r=r,cells=int(c.sum()),support=int(ix.sum()),nstrip=len(strips),strip_cells=sum(map(len,strips.values())),drydry=int(drydry),missing_length=missing*h,**{'rank_'+k:len(v) for k,v in self.row.items()},**{'locked_'+k:len(v) for k,v in self.forced.items()})
  center=id[1:-1,1:-1];b=center>=0;t=center[b]
  D=sparse.csr_matrix((len(t),2*n));E=sparse.eye(2*n,format='csr')
  for comp,di in enumerate([1,0]):
   for sign in (-1,1):
    s=np.roll(id,-sign,axis=di)[1:-1,1:-1][b]
    D+=sign*.5/h*sparse.diags((s>=0).astype(float))@(E[comp*n+t]+E[comp*n+s])
  self.div=D
 def apply(self,B):
  ix=self.ix;u=B[0]
  base=np.zeros((2,len(ix)));base[:,ix]=B
  out={'base':base*0,'B':base}
  for name,R in self.row.items():
   d=base.copy();d[0,ix]-=R.T@(R@u)
   out[name]=d
  # Transfer interior strip sums of B, while keeping the section fixed.
  d=out['FQ'].copy()
  for j,p in self.strips.items():
   q=ix&(self.labs==j);q[p]=False
   a=base[0,p].sum();d[0,p]+=a/len(p);d[0,q]-=a/q.sum()
  out['TQ']=d
  for name,d in out.items():
   if name not in ('base','B'):assert np.max(abs(self.obs['Q']@d[0]))<1e-11
   if name in ('FQ','AQ','UQ'):assert np.max(abs(self.obs[name[0]]@d[0]))<1e-11
   if name=='TQ':
    assert all(abs(d[0,p].sum()-base[0,p].sum())<1e-10 for p in self.strips.values())
  return out
 def attainable(self,b):
  z=np.zeros_like(b);z[:,self.c]=b[:,self.c]
  for j,p in self.strips.items():z[0,p]-=z[0,p].mean()
  for j in np.unique(self.labs[self.c]):
   a=self.labs==j;q=a&self.ix&~self.c;z[0,q]-=z[0,a].sum()/q.sum()
  assert max(abs(self.obs[k]@z[0]).max() for k in ['F','Q'])<1e-11
  return z
def analyze():
 meta=pd.read_csv(data/'design.csv',float_precision='round_trip')
 old=pd.read_csv(data/'corner.csv').set_index(['i','region'])
 g={r:Grid(r) for r in sorted(meta.r.unique())}
 info=pd.DataFrame([s.info for s in g.values()])
 print(info.to_string(index=False));info.to_csv(results/'geometry.csv',index=False)
 a=np.load(data/'means.npz')
 tr=pd.read_csv(data/'strip_moments.csv',float_precision='round_trip').to_dict('series')
 tr={k:v.to_numpy()for k,v in tr.items()}
 rows=[];ops=[];curve=[]
 for rec in meta.itertuples(index=False):
  i=rec.i;s=g[rec.r];j=0 if rec.region.startswith('front') else 1
  b,dns=np.split(a['a%d'%i][j],2,axis=0);B=a['d%d'%i][j]
  T=900 if i<210 else 1
  scale=1e4*h*h*T/rec.N
  c=s.c
  assert c.sum()==rec.cells
  def score(d):
   v=d[:,c]
   return np.sqrt(1e4*rec.ss/rec.N+scale*np.sum(v*(v-2*b[:,c])))
  L=np.sqrt(scale*sum(b[0,p].sum()**2/len(p) for p in s.strips.values()))
  M2=1e4*rec.ss/rec.N-scale*np.sum(b[:,c]**2)
  assert M2>=-1e-9
  H=np.sqrt(max(0,M2)+L**2)
  assert abs(score(s.attainable(b))-H)<1e-8
  J=np.nan; tau=np.nan
  if i<210:
   z=tr['i']==i
   assert np.array_equal(tr['col'][z],list(s.strips.keys()))
   assert np.array_equal(tr['n'][z],list(map(len,s.strips.values())))
   side=['front','rear'][j]; v1=tr[side+'_mean'][z];v2=tr[side+'_mean_square'][z]
   assert np.all(v2>=v1*v1-1e-13)
   assert abs(v1-np.array([b[0,p].sum()for p in s.strips.values()])).max()<1e-9
   J=np.sqrt(scale*(v2/tr['n'][z]).sum())
   assert L-1e-8<=J<=H+1e-8
  d=s.apply(B);v={k:score(u) for k,u in d.items()}
  if i<210:
   r=old.loc[(i,rec.region)]
   assert max(abs(v['SQ']-r.SQ),abs(v['FQ']-r.FQ),abs(L-r.dynamic))<1e-9
  Z={k:np.linalg.norm(P@b[0,c])*np.sqrt(scale) for k,P in s.forced.items()}
  assert abs(Z['FQ']-L)<1e-9
  tag=dict(i=i,r=rec.r,g=rec.S,Re=rec.Re,site=['front','rear'][j])
  if i<210:
   # Exact threshold on each *time-mean* common-face change.
   amp=np.abs(v1);nstrip=tr['n'][z]
   def bound(eps):return np.sqrt(scale*np.sum(np.maximum(amp-2*eps/h,0.)**2/nstrip))
   assert abs(bound(0)-L)<1e-8
   lo=0.;hi=amp.max()*h/2
   for _ in range(60):
    mid=.5*(lo+hi)
    if bound(mid)>v['SQ']:lo=mid
    else:hi=mid
   tau=hi if L>v['SQ'] else 0.
   if tau>0:assert abs(bound(tau)-v['SQ'])<1e-9
   for eps in np.arange(101)*.0002:curve.append(dict(**tag,eps=eps,L=bound(eps),ratio=bound(eps)/v['SQ']))
  rows.append(dict(**tag,**v,threshold=tau,mean=L,step=J,static=H,fluct=np.sqrt(max(0,M2)),Amin=Z['AQ'],Umin=Z['UQ'],frac_corner=np.sum((d['FQ'][:,c]-d['SQ'][:,c])**2)/np.sum((d['FQ']-d['SQ'])**2),bias_density=100*np.linalg.norm(b[:,c])/np.sqrt(c.sum())))
  for name,inc in d.items():
   row=dict(**tag,method=name,error=v[name],div=rms(s.div@(inc-b).ravel()))
   for k,A in s.obs.items():
    row[k]=rms(A@(inc[0]-b[0]))
    row['delta'+k]=rms(A@inc[0])
   row['truth_FA']=rms((s.obs['F']-s.obs['A'])@dns[0])
   row['truth_FI']=rms((s.obs['F']-s.obs['I'])@dns[0])
   row['truth_AI']=rms((s.obs['A']-s.obs['I'])@dns[0])
   ops.append(row)
 pd.DataFrame(curve).to_csv(results/'tolerance.csv',index=False)
 x=pd.DataFrame(rows);o=pd.DataFrame(ops)
 x.to_csv(results/'cases.csv',index=False);o.to_csv(results/'flux.csv',index=False)
 for site in ['front','rear']:
  for rad in [0,.25,.375,.5,.1875]:
   w=x[(x.site==site)&((x.r>=.25)if rad==0 else(x.r==rad))]
   print(site,rad,len(w), w.loc[:,'base':'Umin'].median().round(4).to_dict(), 'SQ below',[(k,int((w.SQ+1e-8<w[k]).sum()))for k in ['FQ','AQ','mean','step','static','Amin']])
   if rad in (0,.1875):
    d=o[(o.site==site)&o.i.isin(w.i)]
    t=d.groupby('method')[['error','Q','F','A','I','U','div','deltaF','deltaA']].median()
    print(t.round(6).to_string())
    b=d[d.method=='FQ'].set_index('i')
    for name in ['B','SQ','AQ','UQ','TQ']:
     p=d[d.method==name].set_index('i')
     print(name,'joint vs FQ',[(k,int(((p.error<b.error-1e-8)&(p[k]<b[k]-1e-12)).sum()))for k in ['A','I','U','div']])
if __name__=='__main__':analyze()
