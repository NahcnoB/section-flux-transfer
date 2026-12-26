"""Exploratory checks after the main grid. Percent allowance, wall taper,
adjacent control and constructive feasibility with no interior change."""
from sections6 import *
def run():
    rows=[]
    for r in sorted(design.r.unique()):
        m=Model(r); bank=list(samples(r))
        ref={(tag['site'],tag['g'],tag['Re']):dns for tag,_,dns,_ in bank}
        for tag,z,dns,B in bank:
            fac=.5+.5*np.cos(np.pi*np.clip((m.dist/h-1)/2,0.,1.))
            taper=z+(dns-z)*fac
            adjacent=ref[tag['site'],tag['g'],tag['Re']+(12.5 if tag['Re']<150 else -12.5)]
            for kind,w in [('base',z),('dns',dns),('taper',taper),('neighbor',adjacent)]:
                q=m.K@w.ravel()
                req=np.abs(m.Q@w[0])
                assert min(req)>0
                Z=m.fixed_mat.copy()
                Z[:,-1]=-np.tile(req,2)
                opt,er=runlp(np.r_[np.zeros(m.B.shape[1]),1.],Z,np.r_[q,-q])
                t=m.peak(q)[0]; width,err=m.fixed(q)
                assert width<=maxabs(q)*h+1e-8
                assert opt.fun<=maxabs(q/req)+1e-8
                # Fit only those columns with nonzero defect outside im(Rtrim).
                # Rows with no active correction alone give a rigorous lower bound.
                locked=maxabs(q[maxabsrows(m.B)<1e-11])*h
                assert locked<=width+1.e-8
                rows.append(dict(**tag,variant=kind,t=t,fixed_delta=width,relative=opt.fun,
                    minimum_report=h*min(req),unchanged=h*maxabs(q),unchanged_rel=maxabs(q/req),
                    locked=locked,error=max(er,err)))
    table(rows,'limits')
def maxabsrows(x):return np.max(abs(x),axis=1)
if __name__=='__main__':run()
