"""Conservative face repair and a scalar-release benchmark on the archived wet masks.
Each scalar solve is steady. The flow is read from S1 and never re-simulated.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu,spsolve
from analysis import Grid,h,rms
from divcontrol import Control
from budget import groups,cliprule

def transmissibility(f,k,scheme):
    if scheme=='up':return np.full_like(f,k)
    assert scheme=='fit'
    a=np.abs(f)
    return np.divide(a,np.expm1(a/k),out=np.full_like(f,k),where=(a>0))

class Mesh:
    def __init__(self,W,H,repair=True):
        self.W=W
        self.h=H
        self.n=n=W.sum()
        iy,ix=np.nonzero(W)
        ids=-np.ones(W.shape,int)
        ids[W]=np.arange(n)
        rr=[];ll=[];comp=[];walls=[];ext=[]
        for m,(x,y) in enumerate([(1,0),(0,1)]):
            for sign in [1,-1]:
                xx=ix+sign*x; yy=iy+sign*y
                out=(xx<0)|(xx>=W.shape[1])|(yy<0)|(yy>=W.shape[0])
                j=np.full(n,-2)
                j[~out]=ids[yy[~out],xx[~out]]
                for lst,cond in [(ext,out),(walls,j==-1)]:
                    ind=np.where(cond)[0]
                    lst.append(np.array([ind,np.full_like(ind,m),np.full_like(ind,sign)]))
                if sign>0:
                    ll.append(np.flatnonzero(j>=0));rr.append(j[j>=0]);comp.append(np.full(len(ll[-1]),m))
        self.a,self.d,self.l=map(np.concatenate,(ll,rr,comp))
        self.w,self.wl,self.ws=np.hstack(walls)
        self.b,self.bl,self.bs=np.hstack(ext)
        r=np.arange(len(self.a))
        self.H=sparse.csr_matrix((np.r_[np.ones(len(r)),-np.ones(len(r))],(np.r_[self.a,self.d],np.r_[r,r])),shape=(n,len(r)))
        self.ij=(np.r_[self.a,self.d,self.a,self.d,np.arange(n)],np.r_[self.a,self.d,self.d,self.a,np.arange(n)])
        if repair:self.lu=splu((self.H@self.H.T).tocsc()[1:,1:])
    def count(self,i,v):return np.bincount(i,weights=v,minlength=self.n)
    def raw(self,z):
        return (z[self.l,self.a]+z[self.l,self.d])*.5*self.h, self.h*self.bs*z[self.bl,self.b]
    def repair(self,z):
        q,e=self.raw(z)
        out=e-e.mean()
        res=self.H@q+self.count(self.b,out)
        v=np.r_[0.,self.lu.solve(res[1:])]
        delta=self.H.T@v
        f=q-delta
        assert abs(self.H@f+self.count(self.b,out)).max()<1.e-11
        return f,out,rms(delta)/self.h,abs(e.mean())/self.h
    def solve(self,f,e,k,scheme='fit',wall=1.,inlet=0.):
        # f positive from a to d. Flux = p*c_a - m*c_d.
        beta=transmissibility(f,k,scheme)
        p=beta+np.maximum(f,0.);m=beta+np.maximum(-f,0.)
        ow=self.count(self.w,np.ones(len(self.w))*2*k)
        diag=ow+self.count(self.b,np.maximum(e,0.))
        rhs=self.count(self.w,2*k*np.broadcast_to(wall,self.w.shape))+self.count(self.b,np.maximum(-e,0.)*inlet)
        mat=sparse.csc_matrix((np.r_[p,m,-m,-p,diag],self.ij),shape=(self.n,self.n))
        u=spsolve(mat,rhs)
        release=2*k*(wall-u[self.w])
        leave=np.maximum(e,0.)*u[self.b]+np.minimum(e,0.)*inlet
        balance=abs(release.sum()-leave.sum())
        err=np.max(abs(mat@u-rhs))
        assert balance<1.e-10 and err<1.e-10 and u.min()>-1.e-9 and u.max()<1.+1.e-9,(balance,err,u.min(),u.max())
        return release,leave,u,balance,err
    def split(self,f,e,fine):
        # Each coarse normal face speed is constant along that face.
        # Between opposite coarse faces interpolate linearly in the normal direction.
        n=fine.W.shape[0]//self.W.shape[0]
        assert np.array_equal(self.W.repeat(n,0).repeat(n,1),fine.W)
        sides=np.zeros((2,2,self.n))
        sides[self.l,1,self.a]=f;sides[self.l,0,self.d]=f
        sides[self.bl,(self.bs+1)//2,self.b]=e*self.bs
        ids=np.full(self.W.shape,-1,int);ids[self.W]=np.arange(self.n)
        yy,xx=np.nonzero(fine.W)
        cell=ids[yy//n,xx//n]
        comp=fine.l;i=cell[fine.a]
        t=(np.where(comp==0,xx[fine.a],yy[fine.a])%n+1.)/n
        ff=((1-t)*sides[comp,0,i]+t*sides[comp,1,i])/n
        ee=sides[fine.bl,(fine.bs+1)//2,cell[fine.b]]*fine.bs/n
        assert abs(fine.H@ff+fine.count(fine.b,ee)).max()<1.e-11
        return ff,ee

def checks():
    # Couette-like channel with a transverse linear scalar exact for every streamwise speed.
    W=np.ones((11,19),bool); g=Mesh(W,1./11)
    y=(np.nonzero(W)[0]+.5)/11
    g.w,g.wl,g.ws=[v[g.bl==1] for v in (g.b,g.bl,g.bs)]
    g.b,g.bl,g.bs=[v[g.bl==0] for v in (g.b,g.bl,g.bs)]
    worst=0.
    for speed in (0.,1.,-1.):
        z=np.stack([speed*(.3+y),y*0])
        f,e,_,_=g.repair(z)
        for scheme in ['up','fit']:
            w,q,u,_,_=g.solve(f,e,.03,scheme,(g.ws+1)/2,y[g.b])
            worst=max(worst,abs(u-y).max(),abs(w-.03*g.h*g.ws).max())
    x=np.linspace(-8,8,41)
    p=transmissibility(x,1.,'fit')
    exact=(p+np.maximum(x,0))-(p+np.maximum(-x,0))*np.exp(x)
    assert max(abs(exact))<1.e-11 and worst<1.e-11
    print('Transverse affine field and exponential flux checks',worst,max(abs(exact)),flush=True)

def response(rec,s,ctl,grids,mesh,b,dns,B,mode):
    base=dns-b
    inc=s.apply(B);z=inc['SQ'].copy()
    z[0]=cliprule(z[0],groups(s),.004)
    inc['C4']=z
    inc.update(ctl.apply(B))
    if mode!='main':
        inc={k:inc[k] for k in ['base','B','SQ','FQ','D','DQ','C4']}
    tag=dict(i=rec.i,r=rec.r,g=rec.S,Re=rec.Re,site=rec.region.split('_')[0])
    fields={'ref':dns,**{k:base+v for k,v in inc.items()}}
    flux={k:mesh.repair(z) for k,z in fields.items()}
    raw0=mesh.raw(base)[0]
    f0,e0,_,_=flux['base']
    a0=mesh.l==0
    columns=s.labs[mesh.a[a0]]
    def sections(df):return np.bincount(columns,weights=df[a0],minlength=63)
    runs={'main':[(1,1.,'fit')],'robust':[(1,.5,'fit'),(1,2.,'fit'),(1,1.,'up')],'fine':[(2,1.,'fit')]}[mode]
    for n,Sc,scheme in runs:
        g=grids[n]
        for name,(f,e,repair,bdd) in flux.items():
            if n>1:ff,ee=mesh.split(f,e,g)
            else:ff,ee=f,e
            w,leave,u,closure,res=g.solve(ff,ee,1./(rec.Re*Sc),scheme)
            if name=='ref':
                wt,lt,ut=w,leave,u
                ref=wt.sum()
                assert ref>1.e-8
                c0=closure;r0=res
                continue
            d=inc[name]
            fresh=mesh.raw(d)[0]
            dd=mesh.H@fresh/(mesh.h**2)
            assert abs(e-e0).max()<1.e-12 and abs(mesh.raw(fields[name])[0]-raw0-fresh).max()<1.e-12
            assert abs(sections(f-f0)).max()<1.e-11
            assert abs(sections(fresh)-s.obs['F']@d[0]).max()<1.e-11
            refdev=np.max(abs(f-f0-fresh))
            if name in ['D','DQ']:assert max(refdev,abs(dd).max())<1.e-10
            diff=lambda a,b:100*np.linalg.norm(a-b)/np.linalg.norm(b)
            c=s.c; T=900 if rec.i<210 else 1
            score=np.sqrt(1.e4/rec.N*(rec.ss+h*h*T*np.sum(d[:,c]*(d[:,c]-2*b[:,c]))))
            yield dict(**tag,method=name,split=n,Sc=Sc,scheme=scheme,corner=score,release=w.sum(),reference=ref,
                signed=100*(w.sum()-ref)/ref,total=100*abs(w.sum()-ref)/ref,profile=diff(w,wt),out=diff(leave,lt),field=diff(u,ut),
                div_rms=rms(dd),div_max=abs(dd).max(),Qmax=abs(s.obs['Q']@d[0]).max(),Fmax=abs(sections(fresh)).max(),
                repair_rms=repair,normal_fix=bdd,added_repair=rms(f-f0-fresh)/h,post_F=abs(sections(f-f0)).max(),
                inc_rms=rms(fresh)/h,kept_rms=rms(f-f0)/h,closure=max(closure,c0),residual=max(res,r0),lo=u.min(),hi=u.max())

def run(mode='main',job=0,jobs=1):
    meta=pd.read_csv('data/design.csv',float_precision='round_trip')
    a=np.load('data/means.npz')
    rows=[]
    for r,frame in meta.groupby('r'):
        if mode!='main' and r<.25:continue
        use=frame[frame.i%jobs==job]
        if not len(use):continue
        s=Grid(r);ctl=Control(s);g=Mesh(s.W,h)
        meshes={1:g}
        if mode=='fine':meshes[2]=Mesh(s.W.repeat(2,0).repeat(2,1),h/2,False)
        for rec in use.itertuples(index=False):
            j=int(rec.region.startswith('rear'))
            b,dns=np.split(a['a%d'%rec.i][j],2,axis=0)
            B=a['d%d'%rec.i][j]
            rows.extend(response(rec,s,ctl,meshes,g,b,dns,B,mode))
        print(mode,r,len(rows),flush=True)
    return pd.DataFrame(rows)

def finalize(df):
    df=df.sort_values(['i','site','method','split','Sc','scheme']).reset_index(drop=True)
    assert len(df)==280*10+210*7*4,len(df)
    df.to_csv('result/transport.csv',index=False)
    print('Transport checks',len(df),df[['closure','residual','post_F']].max().to_dict(),flush=True)

if __name__=='__main__':
    checks()
    finalize(pd.concat([run(k) for k in ('main','robust','fine')]))
