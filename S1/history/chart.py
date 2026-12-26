"""Cell and wall-arclength maps. All masks come from target/source geometry alone."""
import numpy as np
from functools import lru_cache
from scipy import sparse
X,Y=np.meshgrid((np.arange(64)-31.5)/32,(np.arange(64)-31.5)/32)
x,y=X.ravel(),Y.ravel()
def sdf(x,y,r):
 a=np.abs(x)-.5+r;b=np.abs(y)-.5+r
 return np.hypot(a.clip(min=0),b.clip(min=0))+np.maximum(a,b).clip(max=0)-r
@lru_cache(8)
def wet(r):return sdf(x,y,r)>0
def wall_map(x,y,r,s):
 # each octant from flat-face centre to diagonal
 a,b=np.maximum(abs(x),abs(y)),np.minimum(abs(x),abs(y))
 h=.5-r;m=b/a
 phi=np.arctan(m)
 face=m*.5<=h
 t=np.where(face,0.,phi+np.arcsin(np.clip((h/max(r,1/16))*(np.sin(phi)-np.cos(phi)),-1.,1.)))
 bx=np.where(face,.5,h+r*np.cos(t))
 arc=np.where(face,.5*m,h+r*t)/(h+r*np.pi/4)
 g=.5-s;L=arc*(g+s*np.pi/4)
 if s==0:cx,cy=np.full_like(L,.5),L
 else:
  angle=(L-g).clip(min=0)/s
  cx=g+s*np.cos(angle);cy=np.minimum(L,g)+s*np.sin(angle)
 d=(a-bx)/(1-bx)
 assert d.min()>=-1e-12 and d.max()<=1+1e-12 and arc.min()>=0 and arc.max()<=1+1e-12
 A=cx+d*(1-cx);B=cy+d*(m-cy)
 return np.sign(x)*np.where(abs(x)>=abs(y),A,B),np.sign(y)*np.where(abs(x)>=abs(y),B,A)
@lru_cache(80)
def transport(r,s,arm):
 it=np.flatnonzero(wet(r));js=np.flatnonzero(wet(s))
 if arm=='C':
  j=np.intersect1d(it,js,assume_unique=True)
  return sparse.csr_matrix((np.ones(len(j)),(np.searchsorted(it,j),np.searchsorted(js,j))),shape=(len(it),len(js)))
 assert arm=='W'
 u,v=wall_map(x[it],y[it],r,s)
 ds=sdf(u,v,s);assert ds.min()>0
 uu,vv=[(z*32+31.5).clip(0,63)for z in (u,v)]
 p=uu.astype(int).clip(max=62);q=vv.astype(int).clip(max=62)
 T=sparse.csr_matrix((len(it),4096))
 for dx in (0,1):
  for dy in (0,1):
   a=(1-abs(p+dx-uu))*(1-abs(q+dy-vv))
   T+=sparse.csr_matrix((a,(np.arange(len(it)),(q+dy)*64+p+dx)),shape=T.shape)
 T=T[:,js].tocsr()
 den=T@sdf(x[js],y[js],s);assert den.min()>0
 T=sparse.diags(ds/den)@T
 T.eliminate_zeros()
 assert T.data.min()>0 and np.max(abs(T@sdf(x[js],y[js],s)-ds))<1.e-12
 return T.tocsr()
def target_weights(S,r,outside):
 return np.r_[np.tile(outside.clip(min=0).ravel(),2),np.full(4*wet(r).sum(),1/1024)]
def overlap(a,b):
 return (np.minimum(a[1:,None],b[None,1:])-np.maximum(a[:-1,None],b[None,:-1])).clip(min=0)
def mix(S,r,outside):
 k=np.linspace(-1,1,65)
 ex=np.linspace(-1.5,20.5,257);ex=ex+np.clip((ex-1)/5,0.,1.)*(S-5.)
 ey=np.linspace(-3,3,65);Y=overlap(ey,k)
 G=sparse.diags(outside.clip(min=0).ravel())
 p=[]
 for c in (.5,1.5+S):
  M=sparse.kron(Y,overlap(ex,c+k),format='csr')[:,wet(r)]
  assert np.max(abs(M.sum(axis=0)-1/1024))<1e-12
  p.append(M)
 H=sparse.hstack([sparse.kron(sparse.eye(2),m,format='csr')for m in (G,*p)],format='csr')
 return H,np.asarray(H.sum(axis=1)).ravel()
def stitch(B,H,area):
 out=(H@B.T).T
 return np.divide(out,area,where=area>0,out=np.zeros_like(out))
