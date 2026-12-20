"""Render Figure 4 from the supplementary CSVs using matplotlib."""
from pathlib import Path
import argparse
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

blue,teal,orange,ink,muted,grid='#115395','#007F76','#C75D13','#192F40','#526A7B','#DCE5EC'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':7.6,'axes.titlesize':8.4,'axes.labelsize':7.5,'axes.labelcolor':ink,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':muted,
    'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.major.width':.6,'ytick.major.width':.6,
    'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.2})
esp='NielsenESP_to_HMP2_full'
full='NielsenHB_2014_to_HMP2_full'
prism='PRISM_to_HMP2_full'
l2='logistic_l2'
mlp='shallow_mlp_es_off'

def point(ax,row,y,col,marker='o'):
    v=row.point_pp
    ax.errorbar(v,y,xerr=[[v-row.lo_pp],[row.hi_pp-v]],fmt=marker,color=col,lw=1.05,
                markersize=4,capsize=2,capthick=.85)

def title(f,letter,label,x,y):
    f.text(x,y,letter,weight='bold',size=11,va='baseline')
    f.text(x+.031,y,label,weight='bold',size=9,va='baseline')

def clean(ax):
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',lw=.5,color=grid,zorder=-10)
    ax.axvline(0,color=muted,ls=(0,(3,2)),lw=.7,zorder=0)
    ax.set_axisbelow(True)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tables',type=Path,default=Path('supplementary_tables'))
    a.add_argument('--output',type=Path,default=Path('Figure4.png'))
    args=a.parse_args()
    def read(num):
        return pd.read_csv(next(args.tables.glob(f'Supplementary_Table_S12{num}_*.csv')))
    m=read('m').set_index(['direction','model','term'])
    n=read('n').set_index(['direction','model','term','comparison'])
    o=read('o').query('direction==@esp and model==@l2')
    v=m.sort_index().loc[esp,l2]
    f=plt.figure(figsize=(7.15,6.97),facecolor='white')
    title(f,'a','From first scores to personal means',.008,.965)
    ax=f.add_axes([.086,.753,.366,.159])
    for name,lab,col,mark,off in [('both','Both groups',ink,'s',.005),
                                  ('control','Controls only',teal,'o',.0045),('case','Cases only',orange,'^',-.009)]:
        y=np.r_[v.loc['first','point_pp'],v.loc[name+'_specimens','point_pp'],v.loc[name+'_mean','point_pp']]/100
        ax.plot([0,1,2],y,color=col,marker=mark,ms=4)
        ax.text(2.10,y[-1],f'{y[-1]:.3f}',va='center',color=col,weight='bold',fontsize=7.2)
    for ix,(label,col,mk) in enumerate([('Both',ink,'s'),('Controls',teal,'o'),('Cases',orange,'^')]):
        ax.plot(.018+ix*.345,1.125,mk,color=col,ms=3.6,transform=ax.transAxes,clip_on=False)
        ax.text(.055+ix*.345,1.125,label,va='center',transform=ax.transAxes,fontsize=7.0)
    ax.text(.04,.609,f"{v.loc['first','point_pp']/100:.3f}",ha='left',va='top',fontsize=7)
    ax.set_xticks([0,1,2],['First','All, weighted','Means'])
    ax.set(ylim=(.596,.721),xlim=(-.1,2.55),ylabel='AUROC',yticks=[.6,.63,.66,.69,.72])
    ax.grid(axis='y',color=grid,lw=.5);ax.set_axisbelow(True)
    title(f,'b','Window and averaging components',.503,.965)
    ax=f.add_axes([.622,.753,.349,.159])
    clean(ax)
    for i,(name,col,mark) in enumerate([('',ink,'s'),('control_',teal,'o'),('case_',orange,'^')]):
        for j,term in enumerate(['window','averaging']):
            y=6-i*2.4-j
            row=v.loc[name+term]
            point(ax,row,y,col,mark if j==0 else 'D')
            ax.text(16.8,y,f'{row.point_pp:+.2f}',ha='right',va='center',color=col,fontsize=7.2)
    ax.set_yticks([6,5,3.6,2.6,1.2,.2],['Both: window','Average','Ctrl: window','Average','Case: window','Average'])
    for t,col in zip(ax.get_yticklabels(),[ink,ink,teal,teal,orange,orange]):t.set_color(col)
    ax.set(xlim=(-2,17),ylim=(-.42,6.7),xticks=[0,4,8,12],xlabel='AUROC difference (pp)')
    title(f,'c','Change in ordering for each control',.008,.642)
    ax=f.add_axes([.086,.444,.366,.154])
    ax.bar(o['rank'],o.net_pairs,color=[teal if q>0 else orange for q in o.net_pairs],width=.8)
    ax.set(xlim=(.1,27.9),ylim=(-13,38),xticks=[1,5,10,15,20,25,27],yticks=[-10,0,10,20,30],
           xlabel='Control, ordered by net change',ylabel='Net concordant pairs')
    ax.grid(axis='y',color=grid,lw=.5);ax.set_axisbelow(True);ax.axhline(0,color=ink,lw=.65)
    ax.text(1,34,'204 gained, 46 lost',size=7.5,weight='bold',va='top')
    ax.text(1,26,'158 net / 2,781 pairs',size=7.3,va='top')
    title(f,'d','Repeat sampling in 111 participants',.503,.642)
    ax=f.add_axes([.628,.444,.344,.154]);clean(ax)
    for i,src in enumerate([esp,prism,full]):
        for jj,(comp,col,mark) in enumerate([('two_vs_first',blue,'s'),('all_vs_first',teal,'o')]):
            row=n.loc[src,l2,'control',comp]
            point(ax,row,2-i+.14-jj*.28,col,mark)
    ax.set(yticks=[2,1,0],yticklabels=['Nielsen-ESP','PRISM','Nielsen-full'],xlim=(-3.8,14.3),
           ylim=(-.44,2.76),xticks=[-3,0,3,6,9,12],xlabel='AUROC difference from first (pp)')
    for x,lab,col,mark in [(-2.9,'First two',blue,'s'),(5,'All visits',teal,'o')]:
        ax.plot(x,2.58,mark,ms=4,c=col);ax.text(x+.7,2.58,lab,va='center',fontsize=7.3)
    title(f,'e','Who contributes follow-up? Paired changes from the same first scores',.008,.341)
    terms=['joint','case','control','control_window','control_averaging','interaction']
    labels=['Both groups','Cases only','Controls only','Window','Averaging','Interaction']
    for i,(src,model,lab) in enumerate([(esp,l2,'Nielsen-ESP  /  L2'),(full,l2,'Nielsen-full  /  L2'),(full,mlp,'Nielsen-full  /  MLP')]):
        ax=f.add_axes([.157+i*.28,.069,.262,.222])
        clean(ax)
        ax.axhspan(1.5,4.47,facecolor='#E8F4F2',zorder=-4)
        ax.set_title(lab,weight='bold',color=ink,pad=5)
        ax.set(ylim=(.45,6.6),xlim=(-16,30),yticks=range(6,0,-1),xticks=[-10,0,10,20])
        ax.set_yticklabels(labels if i==0 else ['']*6)
        if not i:
            for j,txt in enumerate(ax.get_yticklabels()):
                if j in [3,4]:txt.set_color(teal)
                if j==2:txt.set_weight('bold')
        for j,term in enumerate(terms):
            k=m.loc[src,model,term]
            col=[ink,orange,teal,teal,teal,muted][j]
            point(ax,k,6-j,col,['s','^','o','D','D','s'][j])
            ax.text(29.7,6-j,f'{k.point_pp:+.2f}'.replace('-','−'),fontsize=7.5,ha='right',
                    va='center',color=col,weight='bold' if j==2 else 'normal')
    f.text(.57,.014,'AUROC difference (percentage points) with paired 95% intervals',ha='center',size=8)
    f.savefig(args.output,dpi=600)
if __name__=='__main__':
    main()

