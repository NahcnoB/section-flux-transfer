"""New mask and full LP check. No archived flow or previous weights are used."""
from geometry7 import mask,inspect,discrepancy,norm,direct,exterior,np,pd,Path
def example():
    n=80;rho=.3;angle=21.
    wet,u,v=mask(n,rho,angle,.031,-.049)
    assert (u[:,[0,-1]]==1).all() and (v[[0,-1],:]==1).all()
    row,(C,G,P,inner,B,W)=inspect(wet,u,v)
    q=discrepancy(W)
    full=direct(C,G,inner,q)
    if row['components']!=1 or not row['range_ok']:
        print('Use the full problem',full);return
    threshold=2/n*norm(W@q)
    chain=np.flatnonzero(W[np.argmax(abs(W@q))])
    peak,_=exterior(B,q)
    assert max(abs(full['t_full']-peak),abs(full['delta_full']-threshold))<1e-8
    result=dict(n=n,r=rho,angle=angle,first=chain.min(),last=chain.max(),threshold=threshold,t=peak,**full)
    print(result); Path('result').mkdir(exist_ok=True)
    pd.DataFrame([result]).to_csv('result/v8_example.csv',index=False)
if __name__=='__main__':example()
