"""Parse the corner response to each unit orthonormal cosine of the total error."""
from noise8 import *
def run():
    basis0=dct(np.eye(n),type=2,norm='ortho',axis=0).T
    rows=[]
    for r in sorted(design.r.unique()):
        m=Model(r);wet,_,_,alpha,_=masks(r);_,H,_=matrices(alpha,alpha>0)
        H=H[np.tile(wet,2)][np.tile(m.s.c,2)]
        A=h*m.G;N=A.T-m.C.T@m.solve(m.C@A.T)
        for key,B in [('all',np.eye(n)),('blocks',np.kron(np.eye(16),np.ones((1,4))/4))]:
            F=(N@B.T)@np.linalg.inv(B@A@N@B.T)@B
            L=H@F
            sq=np.sum((L@basis0)**2,axis=0)
            assert abs(np.sum(sq)/np.sum(L**2)-1)<1.e-10
            for k,a in enumerate(sq):rows.append(dict(r=r,mode=key,k=k,squared_norm=a,fraction=a/np.sum(sq)))
    df=pd.DataFrame(rows);df.to_csv(out/'v8_modes.csv',index=False)
    print(df.query('k>=60').groupby(['mode','r']).fraction.sum())
if __name__=='__main__':run()
