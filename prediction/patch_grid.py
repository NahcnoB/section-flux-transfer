import numpy as np
from scipy import sparse
na,nr=192,21
nb=na*nr
ridge=1.e-6
def grid():
    t=(np.arange(64)-31.5)/32
    return np.tile(t,64),np.repeat(t,64)
def radii(theta,r):
    a=np.maximum(abs(np.cos(theta)),abs(np.sin(theta)))
    b=np.minimum(abs(np.cos(theta)),abs(np.sin(theta)))
    h=.5-r
    rb=np.where(.5*b<=h*a,.5/a,h*(a+b)+np.sqrt(np.maximum(0,r*r-(h*(a-b))**2)))
    return rb,1/a
def weights(theta,t):
    u=np.mod(theta/(2*np.pi)*na,na)
    v=t*(nr-1)
    assert t.min()>=-1e-11 and t.max()<=1+1e-11
    v=np.clip(v,0,nr-1)
    iu=np.floor(u).astype(int);iv=np.minimum(np.floor(v).astype(int),nr-2)
    a=u-iu;b=v-iv
    idx=[];V=[]
    for j,row in enumerate((1-b,b)):
        for i,col in enumerate((1-a,a)):
            idx.append((iv+j)*na+(iu+i)%na);V.append(row*col)
    B=sparse.csr_matrix((np.ravel(V), (np.tile(np.arange(len(t)),4),np.ravel(idx))),shape=(len(t),nb))
    B.eliminate_zeros()
    assert B.data.min()>=0 and abs(np.array(B.sum(1)).flatten()-1).max()<1e-12
    return B
def mesh(r,arm,mask):
    assert arm in ('W','A')
    x,y=grid()
    th=np.arctan2(y,x);rho=np.hypot(x,y)
    rb,ro=radii(th,r)
    assert np.array_equal(mask.reshape(-1),rho>rb)
    ix=np.flatnonzero(mask)
    t=(rho-rb)/(ro-rb) if arm=='W' else (rho/ro-1/np.sqrt(8))/(1-1/np.sqrt(8))
    return ix,weights(th[ix],t[ix])
