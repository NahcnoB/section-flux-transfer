"""Compare two affine targets with identical row spaces. Reassemble defects from observations."""
import pandas as pd,numpy as np
from analysis import Grid,h,data,results
def main():
    a=np.load(data/'means.npz'); rows=[]
    for r,f in pd.read_csv(data/'design.csv',float_precision='round_trip').groupby('r'):
        s=Grid(r);c=s.c;R=s.forced['FQ']
        for t in f.itertuples():
            j=int(t.region.startswith('rear'))
            b=a['a%d'%t.i][j][:2];B=a['d%d'%t.i][j]
            d=s.apply(B);scale=1e4*h*h*(900 if t.i<210 else 1)/t.N
            var=max(0,1e4*t.ss/t.N-scale*np.sum(b[:,c]**2))
            q=s.obs['Q']@b[0];u=s.obs['F']@b[0]
            row=dict(i=t.i,r=r,site=['front','rear'][j],g=t.S,Re=t.Re)
            for k in ['FQ','TQ']:
                delta=q[:-1]+q[1:]-2*(u-s.obs['F']@d[k][0])
                loss=0
                for col,p in s.strips.items():
                    l=col-int(col>31)
                    assert (s.W[:,l]^s.W[:,l+1]).sum()==len(p)
                    target=0 if k=='FQ' else d['B'][0,p].sum()
                    assert abs(delta[l]/h-b[0,p].sum()+target)<1.e-11
                    loss+=delta[l]**2/(h*h*len(p))
                L=np.sqrt(scale*loss)
                assert abs(L-np.linalg.norm(R@(b[0,c]-d[k][0,c]))*np.sqrt(scale))<1e-9
                e=np.sqrt(var+scale*np.linalg.norm((b-d[k])[:,c])**2)
                row.update({k+'_L':L,k+'_H':np.sqrt(var+L**2),k+'_error':e,k+'_excess2':max(0,e**2-var-L**2)})
                assert e+1e-8>=row[k+'_H']
            rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(results/'targets.csv',index=False)
    print(df[df.r>=.25].groupby('site').median().T)
if __name__=='__main__':main()
