"""Independent flux-balance and scalar residual checks on selected S1 inputs.

Source fields: data/design.csv and data/means.npz, as documented in S1.
Transport routines under test: Mesh.raw, Mesh.repair, Mesh.split, Mesh.solve.
The reference calculation builds its own positive-axis face arrays from the
wet mask. No face-incidence matrix or scalar coefficients are taken from Mesh.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import splu
from analysis import Grid,h
from divcontrol import Control
from transport import Mesh


def maximum(z):
    return float(np.max(np.abs(z)))


def divergence(f):
    return np.diff(f[0],axis=1)+np.diff(f[1],axis=0)


class Audit:
    def __init__(self,w,H,coarse):
        self.w=w
        self.h=H
        self.iy,self.ix=np.nonzero(w)
        self.shape=[(len(w),len(w)+1),(len(w)+1,len(w))]
        n=int(w.sum())
        ids=np.full(w.shape,-1)
        ids[w]=np.arange(n)
        self.inside=[]
        self.walls=[]
        ends=[]
        for axis in [1,0]:
            pad=[(0,0),(0,0)]
            pad[axis]=(1,1)
            ip=np.pad(ids,pad,constant_values=-2)
            left=np.take(ip,np.arange(w.shape[axis]+1),axis=axis)
            right=np.take(ip,np.arange(1,w.shape[axis]+2),axis=axis)
            both=(left>=0)&(right>=0)
            ends.append((left[both],right[both]))
            self.inside.append(both)
            self.walls.append(((left>=0)&(right==-1), (right>=0)&(left==-1)))
        if coarse:
            l,r=np.hstack(ends)
            m=len(l)
            rows=np.arange(m)
            # G is the end-minus-start difference on each interior face.
            G=sparse.csr_matrix((np.r_[-np.ones(m),np.ones(m)],
                              (np.tile(rows,2),np.r_[l,r])),shape=(m,n))
            one=sparse.csr_matrix(np.ones((n,1)))
            K=sparse.bmat([[sparse.eye(m),-G,None],[-G.T,None,one],
                           [None,one.T,None]],format='csc')
            self.lu=splu(K)
            self.m=m

    def repair(self,z,m):
        v=np.zeros((2,)+self.w.shape)
        v[:,self.w]=z
        f=[np.zeros(shape) for shape in self.shape]
        u,t=f
        u[:,1:-1]=(v[0,:,:-1]+v[0,:,1:])*self.h/2
        t[1:-1]=(v[1,:-1]+v[1,1:])*self.h/2
        raw=np.concatenate([a[b] for a,b in zip(f,self.inside)])
        for a in f:a.fill(0)
        e=self.h*np.r_[-v[0,:,0],v[0,:,-1],-v[1,0],v[1,-1]]
        a,b,c,d=np.split(e,4)
        u[:,0],u[:,-1],t[0],t[-1]=-a,b,-c,d
        rawface=[side.copy() for side in f]
        for side,active in zip(rawface,self.inside):
            n=int(active.sum())
            side[active]=raw[:n]
            raw=raw[n:]
        raw=np.concatenate([side[active] for side,active in zip(rawface,self.inside)])
        q0,e0=m.raw(z)
        direct=divergence(rawface)[self.w]
        primal=m.H@q0+np.bincount(m.b,weights=e0,minlength=m.n)
        rawerr=max(maximum(direct-primal),maximum(self.gather(rawface,m.a,m.l,1)-q0),
                   maximum(m.bs*self.gather(rawface,m.b,m.bl,m.bs)-e0))
        assert rawerr<1.e-11
        e-=e.sum()/len(e)
        a,b,c,d=np.split(e,4)
        u[:,0],u[:,-1],t[0],t[-1]=-a,b,-c,d
        rhs=np.r_[raw,-divergence(f)[self.w],0.]
        sol=self.lu.solve(rhs)
        assert abs(sol[-1])<1.e-10
        pos=0
        for a,b in zip(f,self.inside):
            count=int(b.sum())
            a[b]=sol[pos:pos+count]
            pos+=count
        assert maximum(divergence(f))<1.e-10
        return f,rawerr

    def refine(self,f):
        # Aligned subfaces split flux in half. Interior subfaces average
        # their two bounding normal coarse fluxes before division.
        out=[]
        for a in [f[0],f[1].T]:
            b=np.zeros((len(a),2*len(a)+1))
            b[:,::2]=a/2
            b[:,1::2]=(a[:,:-1]+a[:,1:])/4
            out.append(b.repeat(2,axis=0))
        return [out[0],out[1].T]

    def gather(self,face,i,axis,sign):
        y=self.iy[i]+((axis==1)&(sign==1))
        x=self.ix[i]+((axis==0)&(sign==1))
        val=np.empty(len(i))
        for j in [0,1]:
            mask=axis==j
            val[mask]=face[j][y[mask],x[mask]]
        return val

    def validate(self,m,f,flux,outer,k,scheme):
        w=self.w
        n=len(w)
        assert m.n==w.sum()
        assert len(flux)==sum(b.sum()for b in self.inside)
        assert len(outer)==4*n
        assert len(m.w)==sum(p.sum()+q.sum()for p,q in self.walls)
        fin=self.gather(f,m.a,m.l,1)
        fout=self.gather(f,m.b,m.bl,m.bs)*m.bs
        repair=max(maximum(fin-flux),maximum(fout-outer))
        assert repair<1.e-10
        release,leave,u,_,_=m.solve(flux,outer,k,scheme)
        c=np.zeros_like(w,float)
        c[w]=u
        j=[np.zeros(shape) for shape in self.shape]
        for axis in [0,1]:
            left,right=(c[:,:-1],c[:,1:]) if axis==0 else (c[:-1],c[1:])
            a=f[axis][:,1:-1] if axis==0 else f[axis][1:-1]
            if scheme=='fit':
                # Exact one-dimensional advection-diffusion flux,
                # centered part plus half-flow times coth(Pe/2).
                x=a/(2*k)
                mu=k*np.divide(x,np.tanh(x),out=np.ones_like(x),where=x!=0)
            else:
                mu=k+np.abs(a)/2
            b=j[axis][:,1:-1] if axis==0 else j[axis][1:-1]
            b[:]=a*(left+right)/2+mu*(left-right)
            # Replace scalar flux on every wet-solid or solid-wet pair.
            p,q=self.walls[axis]
            p=p[:,1:-1] if axis==0 else p[1:-1]
            q=q[:,1:-1] if axis==0 else q[1:-1]
            b[p]=2*k*(left[p]-1.)
            b[q]=2*k*(1.-right[q])
        for law,flow,v in [(j[0],f[0],c),(j[1].T,f[1].T,c.T)]:
            law[:,0]=np.minimum(flow[:,0],0)*v[:,0]
            law[:,-1]=np.maximum(flow[:,-1],0)*v[:,-1]
        resid=maximum(divergence(j)[w])
        wall=-m.ws*self.gather(j,m.w,m.wl,m.ws)
        exitflow=m.bs*self.gather(j,m.b,m.bl,m.bs)
        err=max(maximum(wall-release),maximum(exitflow-leave))
        closure=abs(wall.sum()-exitflow.sum())
        flow=maximum(divergence(f))
        assert max(resid,err,closure,flow)<1.e-10
        return dict(face=repair,balance=flow,scalar=resid,wall_and_open=err,
                    closure=closure,release=wall.sum())


def run():
    cases=pd.read_csv('data/design.csv')
    data=np.load('data/means.npz')
    rows=[]
    for r,group in cases.groupby('r'):
        s=Grid(r)
        ctl=Control(s)
        a=Audit(s.W,h,True)
        m=Mesh(s.W,h)
        fine=s.W.repeat(2,0).repeat(2,1)
        g=Mesh(fine,h/2,False)
        af=Audit(fine,h/2,False)
        i=group.i.iloc[0]
        for rec in group[group.i==i].itertuples():
            k=1./rec.Re
            side=rec.region.split('_')[0]
            site=int(side=='rear')
            b,dns=np.split(data['a%d'%i][site],2)
            B=data['d%d'%i][site]
            increments={**s.apply(B),**ctl.apply(B)}
            for name in ['ref','base','SQ','FQ','D','DQ']:
                z=dns if name=='ref' else dns-b+increments[name]
                faces,rawerr=a.repair(z,m)
                f,e,_,_=m.repair(z)
                for split,scheme in [(1,'fit'),(1,'up'),(2,'fit')]:
                    if split==2:
                        vals=af.validate(g,a.refine(faces),*m.split(f,e,g),k,scheme)
                    else:
                        vals=a.validate(m,faces,f,e,k,scheme)
                    rows.append(dict(r=r,i=i,site=side,method=name,raw_error=rawerr,
                                     split=split,scheme=scheme,**vals))
    out=pd.DataFrame(rows)
    assert len(out)==144
    out.to_csv(Path('result')/'transport_check.csv',index=False)
    print('Independent checks',len(out),out[['raw_error','face','balance','scalar','wall_and_open','closure']].max().to_dict())


if __name__=='__main__':
    run()
