"""Spatial and amplitude controls for the section program. Run from S1."""
from sections6 import *
from check_start import masks,matrices
def solve():
    rows=[];audit=[];checks=[]
    for r in sorted(design.r.unique()):
        m=Model(r)
        # Direct LP comparison includes all four report tolerances at one site per mask.
        bank=list(samples(r))
        for tag,base,dns,B in bank:
            if (tag['site'],tag['g'],tag['Re'])!=('front',4.,100.):continue
            for name,z in variants(m,tag,base,dns,B,{}):
                if name not in ['base','dns','strip','plus_B']:continue
                q=m.K@z.ravel()
                fixed,e=m.fixed(q)
                for delta in (0,.0001,.001,.005):
                    t,y,err=m.peak(q,delta)
                    checks.append(dict(**tag,variant=name,delta=delta,t=t,fixed_delta=fixed,residual=max(err,e)))
        idx=np.full((n,n),-1,int);idx[m.s.W]=np.arange(m.s.W.sum())
        wet,_,_,alpha,_=masks(r)
        _,H,_=matrices(alpha,alpha>0)
        chosen=np.flatnonzero(m.strip)
        k=chosen[np.argmin(m.dist[chosen])]
        row,col=m.coord[k]
        def spike(a,b):
            z=np.zeros((2,wet.sum()))
            assert idx[a,b]>=0
            z[0,idx[a,b]]=1
            return z
        # Counterclockwise circulation on the four shared, fully open faces.
        uu=np.zeros((n,n+1));vv=np.zeros((n+1,n))
        uu[5,6]=vv[6,6]=2.
        uu[6,6]=vv[6,5]=-2.
        raw=np.r_[uu.ravel(),vv.ravel()]
        assert np.all(alpha[raw!=0]==1.)
        cycle=raw[alpha>0]
        assert maxabs(m.C@cycle)==0 and maxabs(cycle[m.edges])==0
        z=(H@cycle).reshape(2,nc)[:,wet]
        assert maxabs(z)==1 and maxabs(m.Q@z[0])==0
        patterns=[('strip_cell',spike(row,col),row,col),
                  ('same_column',spike(5,col),5,col),('open_cell',spike(5,5),5,5),('cycle',z,5,5)]
        for kind,pattern,row,col in patterns:
            # The norm is the peak center component, not the L2 norm.
            d=m.K@pattern.ravel()
            unit,y,er=m.peak(d);width,_=m.fixed(d)
            audit.append(dict(r=r,kind=kind,row=row,col=col,t=unit,fixed_delta=width,
                         qmax=maxabs(d),distance=m.dist[idx[row,col]]/h))
            for tag,base,dns,B in bank:
                origin=m.K@dns.ravel()
                t0=m.peak(origin)[0]
                for amp in (-.5,-.1,-.01,.01,.1,.5):
                    q=origin+amp*d
                    assert maxabs(q-m.K@(dns+amp*pattern).ravel())<1e-10
                    t,y,e=m.peak(q)
                    # Subadditivity also gives a reverse-triangle bound.
                    assert abs(t-abs(amp)*unit)<=t0+1e-8
                    rows.append(dict(**tag,kind=kind,amplitude=amp,t=t,dns=t0,err=e))
        print('Perturbations complete at',r,flush=True)
    table(checks,'reduced');table(rows,'perturb');table(audit,'unit')
if __name__=='__main__':solve()
