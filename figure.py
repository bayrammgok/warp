from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import json
root=Path(__file__).parent
def read(tag):
    return json.loads((root/(tag+'.json')).read_text())
b=read('main-base')[2]
f=read('main-fixed')[2]
navy='#132f42'
rust='#b54822'
teal='#006d71'
grey='#526674'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,'axes.labelcolor':navy,'xtick.color':grey,'ytick.color':grey,'axes.edgecolor':'#c7d1d5','axes.spines.top':False,'axes.spines.right':False})
fig,(a,c)=plt.subplots(1,2,figsize=(11.8,5.45),gridspec_kw={'width_ratios':[1,1.24]})
fig.subplots_adjust(left=.073,right=.96,top=.69,bottom=.225,wspace=.35)
fig.text(.048,.9,'A flat surface, a missing height gradient',size=22,weight='bold')
fig.text(.05,.817,'Vertical rays on a triangulated plane    /    CUDA, GeForce RTX 5060    /    Warp 1.21.0.dev0',size=12,color=grey)
for ax,title in [(a,'A   Distance derivative'),(c,'B   Height fit on the seam')]:
    ax.set_title(title,loc='left',pad=13,weight='bold',size=13)
    ax.grid(axis='y',color='#dfe6ea',lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
a.set_ylim(0,.68)
a.yaxis.set_major_formatter(PercentFormatter(1,0))
a.set_ylabel('Fraction outside tolerance')
a.set_xticks([0,1,2],['Main\nseam','Patched\nseam','Main\noff seam'])
for i,(count,n,color) in enumerate([(b['bad_seam'],b['seam'],rust),(f['bad_seam'],f['seam'],teal),(b['bad_control'],b['controls'],grey)]):
    a.bar(i,count/n,color=color,width=.57)
    a.plot([i-.285,i+.285],[count/n]*2,lw=3,color=color,clip_on=False)
    a.text(i,count/n+.035,f'{count:,} / {n:,}',ha='center',color=color,weight='bold',fontsize=10)
c.set_xlim(-.25,10.3)
c.set_ylim(72.5,103.5)
c.set_yticks([75,80,85,90,95,100])
c.set_ylabel('Estimated height (cm)')
c.set_xlabel('Gradient descent step',labelpad=7)
c.axhline(75,ls='--',lw=1.4,color=grey)
for tag,label,color,m in [('base','Main',rust,'s'),('fixed','Patched',teal,'o')]:
    row=next(r for r in read('height-'+tag) if r['device']=='cuda:0' and r['x']==0)
    ys=100*np.array([1]+row['heights'])
    c.plot(range(11),ys,color=color,lw=2.4,marker=m,ms=5)
    c.text(9.9,ys[-1]+(3.3 if tag=='fixed' else -4.8),f'{label}   {ys[-1]:.3f} cm',color=color,weight='bold',ha='right')
c.text(.15,76.4,'Target 75 cm',color=grey,fontsize=10)
fig.text(.05,.039,'A   Absolute error > 0.001 vs. central differences.     B   Single ray, synthetic range target, step size 0.5.',color=grey,fontsize=11)
for file,dpi in [('ray-gradient.png',200),('preview.png',72)]:
    fig.savefig(root/file,dpi=dpi,facecolor='white')
