"""Vector drawings of exact square cells. No interpolation across solid samples."""
from analysis import Grid
from pathlib import Path
import numpy as np,subprocess
hdr=r"""\documentclass[border=2bp]{standalone}
\usepackage{amsmath,newtxtext,newtxmath,tikz}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{RGB}{28,37,48}
\definecolor{water}{RGB}{208,232,244}
\definecolor{ocean}{RGB}{24,87,155}
\definecolor{stripcolor}{RGB}{194,68,17}
\definecolor{stone}{RGB}{200,204,208}
\begin{document}
\fontsize{8.6}{10}\selectfont
\begin{tikzpicture}[x=1bp,y=1bp,draw=ink,text=ink,line width=.55bp,inner sep=0pt,>=Stealth]"""
def save(name,z):
 Path('fig').mkdir(exist_ok=True);f=Path('fig')/(name+'.tex')
 f.write_text(hdr+'\n'+'\n'.join(z)+r'\end{tikzpicture}\end{document}')
 subprocess.run(['pdflatex','-halt-on-error',f.name],cwd='fig',stdout=subprocess.DEVNULL,check=True)
s=Grid(.375);w=s.W
def ids(Z):
 a=np.full((64,64),np.nan);a[w]=Z;return a
idx=np.zeros(w.sum(),int)
for j,p in s.strips.items():idx[p]=1
mark=ids(idx)
def draw(z,org,j0,k0,count,step,kind,field=None):
 X,Y=org
 z.append(r'\begin{scope}[shift={(%g,%g)},x=%gbp,y=%gbp]'%(X,Y,step,step))
 for j in range(j0,j0+count):
  for k in range(k0,k0+count):
   x=j-j0;y=k-k0
   color='stone'
   if w[k,j]:
    color='water'
    if field is not None:
     v=field[k,j];assert abs(v)<.55
     color='c%d'%int(np.rint((v+.55)/1.1*220))
    elif mark[k,j]:color='stripcolor'
   z.append(r'\fill[%s] (%d,%d) rectangle ++(1,1);'%(color,x,y))
   if kind=='close':
    if w[k,j]:z.append(r'\fill[%s] (%.1f,%.1f) circle (.85bp);'%('white'if mark[k,j] else 'ocean',x+.5,y+.5))
    else:z.append(r'\draw[black!50,line width=.38bp] (%.2f,%.2f) -- ++(.24,.24) (%.2f,%.2f) -- ++(-.24,.24);'%(x+.38,y+.38,x+.62,y+.38))
 z.append(r'\draw[white,line width=.21bp] (0,0) grid[step=%gbp] (%d,%d);'%(step,count,count))
 z.append(r'\draw (0,0) rectangle (%d,%d);'%(count,count))
 if count==12:z.append(r'\draw[ink,line width=.8bp] (0,0) arc[start angle=180,end angle=90,radius=12];')
 if count==32:z.append(r'\draw[ink,line width=.7bp,rounded corners=%.1fbp] (0,0) rectangle (32,32);'%(step*12))
 z.append(r'\end{scope}')
z=[];draw(z,(1,21),16,16,32,3.2,'full')
z+=[r'\node at (52,135) {$(a)$\quad Scored region};',r'\draw[ocean,line width=1bp] (1,85) rectangle (39.4,123.4);',r'\draw[->] (4,7) -- node[above=2bp] {$U_\infty$} (39,7);',r'\node at (76,12) {$r/D=0.375$};']
draw(z,(131,21),16,36,12,8.53333,'close')
z+=[r'\node at (182,135) {$(b)$\quad Upper left};',r'\node at (182,11) {Columns 16--27};',r'\draw[ink,line width=1.1bp] (139.533,21) -- (139.533,123.4);']
z+=[r'\node at (315,135) {$(c)$\quad Adjacent columns};']
for t,(k,label) in enumerate([(45,'Both wet'),(40,'Left only'),(37,'Both dry')]):
 y=99-35*t
 for j in range(2):
  cl='stripcolor'if mark[k,16+j]==1 else ('water' if w[k,16+j] else 'stone')
  x=257+j*22
  z.append(r'\filldraw[fill=%s] (%d,%d) rectangle ++(22,22);'%(cl,x,y))
  if w[k,16+j]:z.append(r'\fill[ink] (%d,%d) circle (1.5bp);'%(x+11,y+11))
  else:z.append(r'\draw[black!60] (%d,%d) -- ++(6,6) (%d,%d) -- ++(-6,6);'%(x+8,y+8,x+14,y+8))
 z.append(r'\node[anchor=west] at (310,%d) {%s};'%(y+11,label))
z.extend([r'\draw[ocean,line width=2.1bp] (279,99) -- (279,121);',r'\node at (268,17) {$j$};\node at (290,17) {$j{+}1$};',r'\node at (329,11) {$j=16$};'])
save('Mask',z)
a=np.load('data/means.npz');b=a['a144'][0,0];d=s.apply(a['d144'][0])
z=[]
for i in range(221):
 base=np.array([248,249,246]);end=np.array([18,70,134] if i<=110 else [166,39,32])
 rgb=np.rint(base+(end-base)*abs(i-110)/110).astype(int)
 z.append(r'\definecolor{c%d}{RGB}{%d,%d,%d}'%(i,*rgb))
for j,(name,tag) in enumerate(zip(['base','SQ','FQ','AQ'],['Baseline','SQ','FQ','AQ'])):
 draw(z,(1+98*j,35),16,36,12,7.25,'color',ids(b-d[name][0]))
 z.append(r'\node at (%.1f,132) {$(%s)$\quad %s};'%(44.5+98*j,'abcd'[j],tag))
for i in range(220):z.append(r'\fill[c%d] (%g,17) rectangle ++(.9,6);'%(i,86+i*.9))
z.append(r'\draw[line width=.3bp] (86,17) rectangle (284,23);')
for t in [-.55,-.275,0,.275,.55]:
 z.append(r'\draw (%g,17) -- ++(0,-2);\node[anchor=north] at (%g,13) {$%g$};'%(185+180*t,185+180*t,t))
z.append(r'\node[anchor=west] at (296,20) {$\overline{e}_{u}/U_\infty$};')
save('Residual',z)
