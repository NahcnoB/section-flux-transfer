"""Reproduce the transfer proposals from archived mean fields and harmonic intercepts."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.ndimage import distance_transform_edt
import chart
def replay():
    root=Path('data')
    field=np.load(root/'means.npz')
    weights=np.load(root/'transfer.npz')
    p=np.stack([weights[f'param{i}'] for i in range(210)])
    design=pd.read_csv(root/'design.csv')
    assert len(np.unique(p,axis=0))==210
    worst=0.
    for t in design[design.region=='front_corner'].itertuples():
        i=t.i
        wet=chart.wet(t.r)
        corner=wet&(np.maximum(abs(chart.x),abs(chart.y))<.5)
        dist=distance_transform_edt(~corner.reshape(64,64)).ravel()[wet]
        ix=dist<8
        eligible=np.where((p[:,0]==t.S)&(p[:,2]==t.Re)&(p[:,1]!=t.r))[0]
        order=eligible[np.argsort(p[eligible,1])]
        a=np.clip(np.searchsorted(p[order,1],t.r)-1,0,len(order)-2)
        js=order[a:a+2]
        low,high=p[js,1]
        assert i not in js
        w=np.array([high-t.r,t.r-low])/(high-low)
        assert np.isclose(w@p[js,1],t.r)
        transferred=0.
        cart=np.zeros((2,2,4096))
        for j,wt in zip(js,w):
            rj=p[j,1]
            kind='intercept' if i<210 else 'mean'
            src=weights[kind+str(j)]
            cart[...,chart.wet(rj)]+=wt*src
            value=chart.transport(t.r,rj,'W')@src.reshape(4,-1).T
            transferred+=wt*value.T.reshape(2,2,-1)
        if i<210:
            base=weights[f'base{i}']
        else:
            b,truth=np.split(field[f'a{i}'],2,axis=1)
            assert np.max(abs(truth-cart[...,wet]-b))<1.e-12
            base=cart[...,wet][...,ix]
        proposed=(transferred[...,ix]-base)*(.5+.5*np.cos(np.pi*dist[ix]/8))
        worst=max(worst,abs(proposed-field[f'd{i}']).max())
    assert worst<1.e-11
    print('Rebuilt 140 proposals (two sites each); max absolute difference',worst)
if __name__=='__main__':replay()
