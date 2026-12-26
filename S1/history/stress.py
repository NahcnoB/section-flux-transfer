"""Exploratory matched-amplitude and redrawn-wall sensitivity checks."""
from transport import Grid,Control,Mesh,h,np,pd
from analysis import sdf
from scipy.ndimage import map_coordinates
def run(job=0,jobs=1):
    meta=pd.read_csv('data/design.csv',float_precision='round_trip')
    a=np.load('data/means.npz')
    rows=[]
    for r,frame in meta.groupby('r'):
        if r<.25:continue
        s=Grid(r);ctl=Control(s)
        y,x=np.indices((128,128))
        fine=sdf((x-63.5)*h/2,(y-63.5)*h/2,r)>0.
        coords=np.array([y[fine],x[fine]])*.5-.25
        def interp(z):
            v=np.zeros((2,64,64));v[:,s.W]=z
            return np.array([map_coordinates(u,coords,order=1,mode='nearest') for u in v])
        for mult,m in [(1,Mesh(s.W,h)),(2,Mesh(fine,h/2))]:
            for t in frame[frame.i%jobs==job].itertuples(index=False):
                j=int(t.region.startswith('rear'))
                b,dns=np.split(a['a%d'%t.i][j],2,axis=0)
                B=a['d%d'%t.i][j]
                inc=s.apply(B);inc.update(ctl.apply(B))
                flux={}
                for name in ('ref','base','SQ','FQ','D','DQ'):
                    z=dns if name=='ref' else dns-b+inc[name]
                    flux[name]=m.repair(z if mult==1 else interp(z))[:2]
                f0,e0=flux['base']
                rhs=m.H@flux['ref'][0]+m.count(m.b,e0)
                feq=flux['ref'][0]-m.H.T@np.r_[0.,m.lu.solve(rhs[1:])]
                assert abs(m.H@feq+m.count(m.b,e0)).max()<1.e-11
                we,le,ue,ce,re=m.solve(feq,e0,1./t.Re)
                norm=np.linalg.norm
                alpha=norm(flux['FQ'][0]-f0)/norm(flux['SQ'][0]-f0)
                flux['matched']=(f0+alpha*(flux['SQ'][0]-f0),e0)
                assert abs(norm(flux['matched'][0]-f0)-norm(flux['FQ'][0]-f0))<1e-12
                for name,(f,e) in flux.items():
                    assert abs(m.H@f+m.count(m.b,e)).max()<1e-11
                    w,l,u,cl,res=m.solve(f,e,1./t.Re)
                    if name=='ref':
                        wt,lt,ut=w,l,u;cl0,r0=cl,res
                        continue
                    assert np.max(abs(e-e0))<1e-12
                    diff=lambda a,b:100*norm(a-b)/norm(b)
                    rows.append(dict(i=t.i,r=r,g=t.S,Re=t.Re,site=t.region.split('_')[0],mult=mult,method=name,alpha=alpha,
                        reference=wt.sum(),release=w.sum(),total=100*abs(w.sum()-wt.sum())/wt.sum(),profile=diff(w,wt),
                        out=diff(l,lt),field=diff(u,ut),shape=diff(w/w.sum(),wt/wt.sum()),
                        total_eq=100*abs(w.sum()-we.sum())/we.sum(),profile_eq=diff(w,we),out_eq=diff(l,le),
                        closure=max(cl,cl0,ce),residual=max(res,r0,re),lo=u.min(),hi=u.max()))
            print('Matched and remasked',r,mult,len(rows),flush=True)
    return pd.DataFrame(rows)
def finalize(df):
    df=df.sort_values(['i','site','mult','method']).reset_index(drop=True)
    assert len(df)==210*6*2
    orig=pd.read_csv('result/transport.csv').query("r>=0.25 and Sc==1 and scheme=='fit' and split==1")
    check=df.query("mult==1 and method!='matched'").merge(orig,on=['i','site','method'],validate='1:1')
    assert len(check)==1050
    for col in ['profile','out','total','field']:
        np.testing.assert_allclose(check[col+'_x'],check[col+'_y'],rtol=1.e-10,atol=1.e-10)
    df.to_csv('result/stress.csv',index=False)
if __name__=='__main__': finalize(run())
