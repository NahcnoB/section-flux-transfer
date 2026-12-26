"""Reduced, exact-on-the-checked-graphs boundary program. From S1:
python -B sections6.py. All inputs are derived means. Dimensionless D=U=1."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.optimize import linprog
from check_start import n,h,nc,low,high,comp,internal,phi,maxabs
from check_stencils import operators
from analysis import Grid
from short_grid import short_shifts
out=Path('result');out.mkdir(exist_ok=True)
delta_grid=[0,.00001,.00002,.00003,.00004,.00005,.00006,.00008,.0001,.00015,.0002,.00025,.0005,.00075,.001,.0015,.002,.003,.004,.005,.006,.008,.01,.012,.015,.02,.03,.04,.06,.08]
design=pd.read_csv('data/design.csv',float_precision='round_trip')
def table(rows,name):
    x=pd.DataFrame(rows); x.to_csv(out/('v6_'+name+'.csv'),index=False)
    print('v6_'+name,len(x),flush=True);return x
def runlp(c,mat,rhs,E=None,b=None):
    t=linprog(c,A_ub=mat,b_ub=rhs,A_eq=E,b_eq=b,bounds=(None,None),method='highs-ds',
               options={'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})
    assert t.success,t.message
    m=t.ineqlin.marginals
    dual=rhs@m
    stat=c-mat.T@m
    if E is not None:
        assert maxabs(E@t.x-b)<1e-8
        dual+=b@t.eqlin.marginals
        stat-=E.T@t.eqlin.marginals
    err=max((mat@t.x-rhs).max(),m.max(),maxabs(stat),abs(dual-t.fun))
    assert err<1e-8,err
    return t,err
class Model:
    def __init__(self,r):
        self.r=r; s=self.s=Grid(r)
        wet,alpha,Q,R,A,G,W,L,D,U,V=operators(r)
        assert np.array_equal(wet,s.W.ravel())
        self.A=A
        C=D[D.getnnz(axis=1)>0].tocsr()
        ext=~internal[alpha>0]
        assert np.all(alpha[alpha>0][ext]==1.) and ext.sum()==4*n
        assert connected_components(C[:,~ext]@C[:,~ext].T,directed=False,return_labels=False)==1
        dead=C[np.diff(C.indptr)==1].indices
        assert not ext[dead].any()
        # Sufficient test of the range condition by explicit signed cycles.
        def span(M):
            u,v,_=np.linalg.svd(M[:,np.any(abs(M)>1.e-12,axis=0)],full_matrices=False)
            assert not ((v>1e-10)&(v<1e-7)).any()
            return u[:,v>1.e-8],v[v>1e-8][-1]
        orig,_=span(R)
        self.R=R.copy();self.R[:,dead]=0.
        B,sb=span(self.R);self.B=B
        a,b=np.indices((n-1,n-1)).reshape(2,-1)
        edges=np.array([U[a,b+1],V[a+1,b+1],U[a+1,b+1],V[a+1,b]])
        e=edges[:,(edges>=0).all(axis=0)]
        Z=csc_matrix((np.repeat([1.,1.,-1.,-1.],e.shape[1])/alpha[alpha>0][e.ravel()],
                      (e.ravel(),np.tile(np.arange(e.shape[1]),4))),shape=(len(ext),e.shape[1]))
        assert maxabs((C@Z).data)<1.e-12 and Z[ext].nnz==0
        T=self.R@Z;cycles,sc=span(T)
        assert maxabs(2*G@Z-T)<1.e-12
        assert maxabs(B@B.T-cycles@cycles.T)<1.e-9
        self.geometry=dict(r=r,open_faces=len(ext),active=C.shape[0],dead=len(dead),cycles=e.shape[1],
                 raw_rank=orig.shape[1],rank=B.shape[1],cycle_rank=cycles.shape[1],smallest=sb,cycle_sv=sc,
                 strip_cells=s.info['strip_cells'],corners=s.c.sum())
        # P reconstructs provisional faces by linear interpolation, repeating
        # the boundary sample. K maps raw vectors directly to report defects.
        m=wet.sum()
        l,t=low[alpha>0],high[alpha>0]
        end=np.stack([l,t]); end=np.where(end<0,end[::-1],end)
        assert (end>=0).all()
        index=np.zeros(nc,int);index[wet]=np.arange(m)
        keep=wet[end]
        P=csr_matrix((.5*np.ones(keep.sum()),(np.tile(np.arange(len(ext)),(2,1))[keep],
          (index[end]+m*comp[alpha>0])[keep])),shape=(len(ext),2*m))
        solve=splu((C@C.T).tocsc()).solve
        self.K=np.c_[Q,np.zeros_like(Q)]-(G-solve(C@G.T).T@C)@P
        self.Q=Q
        self.C=C; self.solve=solve; self.P=P;self.G=G
        self.edges=np.r_[U[:,0],U[:,-1],V[0],V[-1]]
        self.sign=np.repeat([1.,-1.,1.,-1.],n)
        self.Rold=orig
        assert np.all(ext[self.edges])
        self.coord=np.argwhere(s.W)
        y,x=(self.coord.T-31.5)*h
        d=phi(x,y,r)
        self.dist=d
        self.wall=d<=h+1e-14
        self.strip=np.isin(np.arange(m),np.concatenate(list(s.strips.values())))
        assert self.wall[self.strip].all()
        self.geometry.update(wall_cells=self.wall.sum())
        print(self.geometry,flush=True)
        # Unknowns are left flux sum, 64 vertical differences, free coordinates
        # in im(Rtrim) and t. The factor 1/2 on Rtrim leaves its range intact.
        self.F=np.c_[np.ones(n),A,B]
        rhs=np.zeros((n+2,self.F.shape[1]))
        rhs[0,0]=1; rhs[1,:n+1]=1;rhs[2:,1:1+n]=np.eye(n)
        self.limit=np.c_[np.vstack([rhs,-rhs]),-np.tile(np.r_[n,n,2*np.ones(n)],2)]
        self.E=np.c_[self.F,np.zeros(n)]
        self.c=np.eye(1,self.E.shape[1],k=self.F.shape[1]).ravel()
        self.wallprog=np.vstack([self.limit,self.E,-self.E])
        self.zero=np.zeros(len(self.limit))
        self.fixed_mat=np.c_[np.vstack([B,-B]),-np.ones(2*n)]
    def fixed(self,q):
        # Uniform tolerance required to keep the four edges unchanged.
        t,err=runlp(np.r_[np.zeros(self.B.shape[1]),1.],self.fixed_mat,np.r_[q,-q])
        y=t.ineqlin.marginals[:n]-t.ineqlin.marginals[n:]
        assert maxabs(self.B.T@y)<1e-8 and np.linalg.norm(y,1)<=1+1e-8
        assert abs(q@y-t.fun)<1e-8
        return max(0.,t.fun)*h,err
    def peak(self,q,delta=0.,cols=None):
        if delta==0:
            which=np.arange(n) if cols is None else np.array(cols,dtype=int)
            z,err=runlp(self.c,self.limit,self.zero,self.E[which],q[which])
            y=np.zeros(n);y[which]=z.eqlin.marginals
        else:
            assert cols is None
            z,err=runlp(self.c,self.wallprog,np.r_[self.zero,delta/h+q,delta/h-q])
            m=z.ineqlin.marginals[-2*n:];y=m[:n]-m[n:]
        # Dual witness. The two side multipliers share the constant mode.
        m=z.ineqlin.marginals[:len(self.limit)]
        coeff=m[n+2:]-m[:n+2]
        a,b=coeff[:2]
        val=q@y-delta/h*np.linalg.norm(y,1)
        err=max(err,maxabs(self.B.T@y),abs(y.sum()-a-b),abs(val-z.fun),
                n*(abs(a)+abs(b))+2*np.linalg.norm(self.A.T@y-b,1)-1)
        assert err<1e-8,(err,val,z.fun)
        return max(z.fun,0.),y,err
    def alternative(self,z,q):
        # Nearest globally balanced exterior to the provisional interpolation.
        p=self.P@z.ravel()
        f=p-self.C.T@self.solve(self.C@p)
        assert maxabs(q-(self.Q@z[0]-self.G@f))<1e-9
        e=p[self.edges]
        e=e-self.sign*(self.sign@e)/len(e)
        left,right,below,above=np.split(e-f[self.edges],4)
        assert abs(left.sum()-right.sum()+below.sum()-above.sum())<1e-10
        return self.peak(q-left.sum()-self.A@(below-above))[0]
def samples(r):
    df=design.loc[design.r==r].sort_values(['region','Re','S'])
    with np.load('data/means.npz') as a:
        for t in df.itertuples(index=False):
            k=int(t.region.startswith('rear'))
            residual,dns=np.split(a['a%d'%t.i][k],2)
            yield dict(i=t.i,r=r,g=t.S,Re=t.Re,site=['front','rear'][k]),dns-residual,dns,a['d%d'%t.i][k]
def variants(m,tag,base,dns,B,lookup):
    s=m.s
    yield 'base',base
    yield 'dns',dns
    add=base.copy();add[:,s.ix]+=B
    yield 'plus_B',add
    for name,mask in [('strip',m.strip),('corner',s.c),('wall',m.wall),
                      ('other',~m.wall),('non_strip',~m.strip)]:
        z=base.copy();z[:,mask]=dns[:,mask]
        yield name,z
    if 100<tag['Re']<150:
        yield 'adjacent',.5*sum(lookup[tag['site'],tag['g'],tag['Re']+d] for d in [-12.5,12.5])
    if tag['r']==.5 and tag['g']==5 and tag['Re']==150:
        d=short_shifts();side=int(tag['site']=='rear')
        yield 'short_base',d['base'][side]
        for key in ['half','zero','wall']:
            yield 'short_'+key,(d['base']+d[key])[side]
def process():
    cases=[];details=[];geo=[];path=[];cache={};contrib=[];attrib=[]
    for r in sorted(design.r.unique()):
        m=Model(r);geo.append(m.geometry)
        bank=list(samples(r))
        ref={(tag['site'],tag['g'],tag['Re']):dns for tag,_,dns,_ in bank}
        for tag,base,dns,B in bank:
            for name,z in variants(m,tag,base,dns,B,ref):
                q=m.K@z.ravel()
                t,y,e=m.peak(q);fixed,ef=m.fixed(q)
                qerr=h*np.linalg.norm(m.Q@(z-dns)[0])/np.sqrt(n)
                note={**tag,'variant':name}
                cases.append(dict(**note,delta=0.,t=t,fixed_delta=fixed,Qerror=qerr,error=max(e,ef)))
                cache[tag['i'],tag['site'],name]=(note,q,t,fixed)
                if name!='base':continue
                al=m.alternative(z,q)
                details.append(dict(**tag,alt=al,body=m.peak(q,cols=range(16,48))[0],
                   outside=m.peak(q,cols=np.r_[0:16,48:64])[0],single=m.peak(q,cols=[32])[0]))
                # At a fixed optimal y the shares sum to the original optimum.
                v=(y@m.K).reshape(2,-1)*(base-dns)
                c=v.sum(0)
                ctrl=y@(m.K@dns.ravel())
                assert abs(c.sum()+ctrl-t)<1e-8
                k=np.argmax(abs(c));row,col=m.coord[k]
                attrib.append(dict(**tag,reference=ctrl,strip=c[m.strip].sum(),wall=c[m.wall].sum(),
                        other=c[~m.wall].sum(),largest=c[k],row=row,col=col,dist=m.dist[k]/h,
                        in_strip=int(m.strip[k]),in_wall=int(m.wall[k]),u=v[0].sum(),v=v[1].sum()))
                for j in range(n):
                    a=m.coord[:,1]==j
                    contrib.append(dict(**tag,j=j,q=q[j],weight=y[j],output=q[j]*y[j],input=c[a].sum(),
                        u=v[0,a].sum(),v=v[1,a].sum(),strip=c[a&m.strip].sum(),wall=c[a&m.wall].sum()))
    x=table(cases,'cases');table(geo,'geometry');table(attrib,'attribution')
    table(contrib,'columns');table(details,'sets')
    tol=x.query('r>=.25 and variant=="dns"').fixed_delta.max()
    calibrated=[]
    for r in sorted(design.r.unique()):
        m=Model(r);loo=x.query('r>=.25 and r!=@r and variant=="dns"').fixed_delta.max()
        for note,q,t,lim in cache.values():
            if note['r']!=r:continue
            z,_,err=m.peak(q,tol)
            zz,_,err2=m.peak(q,loo)
            calibrated.append(dict(**note,delta=tol,t=z,held_delta=loo,held_t=zz,error=max(err,err2)))
            if note['variant'] not in ('base','dns'):continue
            prev=t
            for d in delta_grid:
                if d==0:val,err=t,0.
                elif d>=lim+1e-12:val,err=0.,0.
                else:val,_,err=m.peak(q,d)
                assert val<prev+1.e-8 and (d>=lim-1e-9 or val>1.e-9)
                prev=val
                path.append(dict(**note,delta=d,t=val,error=err))
            assert prev==0.
    table(calibrated,'scale');table(path,'path')
if __name__=='__main__':process()
