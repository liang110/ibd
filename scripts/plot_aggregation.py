"""Render Supplementary Figure S7 from S12 and S19f."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from plot_group_decomposition import plt, ink, teal, orange, blue, muted, grid, title, l2, mlp

def draw(tables,output):
    def read(code):
        return pd.read_csv(next(tables.glob('*_'+code+'_*')))
    def nielsen(code):
        a=read(code)
        return a[a.source=='Nielsen-full']
    f=plt.figure(figsize=(7.35,7.05))
    def axes(x,y):
        a=f.add_axes([x,y,.373,.197])
        a.grid(axis='y',color=grid,lw=.6)
        a.set_axisbelow(True)
        a.axhline(0,color=muted,lw=.65,zorder=0)
        a.tick_params(labelsize=7.5)
        return a
    def error(ax,x,r,c,s):
        ax.errorbar(x,r.point_pp,yerr=np.array([r.point_pp-r.lo_pp,r.hi_pp-r.point_pp]).reshape(2,-1),fmt=s,color=c,
                    markersize=4,capsize=2,linewidth=1)
    sources=['Nielsen-ESP','PRISM','Nielsen-full']
    title(f,'a','MLP averaging step by group',.008,.966)
    ax=axes(.091,.735)
    a=read('S12m').query('model==@mlp')
    for j,d in enumerate(['NielsenESP','PRISM','NielsenHB_2014']):
        for k,(g,c,s) in enumerate([('control',teal,'o'),('case',orange,'^')]):
            row=a[(a.direction==d+'_to_HMP2_full')&(a.term==g+'_averaging')].iloc[0]
            error(ax,j+(k-.5)*.25,row,c,s)
    ax.set(xticks=range(3),xticklabels=sources,xlim=(-.42,2.42),ylim=(-16,14),ylabel='AUROC change (pp)')
    ax.text(-.32,11.3,'●  Controls',color=teal,fontsize=7)
    ax.text(.56,11.3,'▲  Cases',color=orange,fontsize=7)
    title(f,'b','Aggregation against first case scores',.505,.966)
    ax=axes(.595,.735)
    w=nielsen('S12w').set_index(['model','term'])
    models=[l2,mlp,'L2_minus_MLP']
    for j,name in enumerate(models):
        for k,(term,c,s) in enumerate([('mean_total',blue,'s'),('median_total',orange,'D')]):
            error(ax,j+(k-.5)*.25,w.loc[name,term],c,s)
    ax.set(xticks=range(3),xticklabels=['L2','MLP','L2 − MLP'],xlim=(-.42,2.42),ylim=(-16,21),ylabel='Change from first (pp)')
    ax.plot(-.24,-9,'s',color=blue,ms=4)
    ax.text(-.14,-9,'Mean',color=blue,fontsize=7,va='center')
    ax.plot(-.24,-13,'D',color=orange,ms=4)
    ax.text(-.14,-13,'Median',color=orange,fontsize=7,va='center')
    title(f,'c','Number of control specimens',.008,.637)
    ax=axes(.091,.406)
    z=nielsen('S12y').query("model=='L2_minus_MLP' and term=='mean_total'").set_index('visits').loc[['1','2','3','4','5','all']]
    error(ax,np.arange(6),z,teal,'o')
    ax.set(xticks=range(6),xticklabels=['1','2','3','4','5','All'],ylim=(-1,19),xlabel='Specimens per control',ylabel='L2 − MLP change (pp)')
    title(f,'d','MLP control means after transformation',.505,.637)
    ax=axes(.595,.406)
    x=nielsen('S12x').query("model==@mlp and term=='mean_total'")
    for slope,s,c in [(.5,'o',teal),(1,'s',blue),(2,'^',orange)]:
        z=x[x.slope==slope].sort_values('intercept')
        ax.plot(z.intercept,z.point_pp,s+'-',color=c,label='b = '+format(slope,'g'),markersize=4)
    ax.set(xticks=[-2,-1,0,1,2],ylim=(-14,9),xlabel='Logit intercept a',ylabel='Change from first (pp)')
    ax.legend(loc='upper center',ncol=3,fontsize=6.8,frameon=False,handlelength=1.2,columnspacing=1)
    a=read('S19f')
    for j,(name,field,label) in enumerate([('e','control_step_pp','Averaging in controls'),('f','case_step_pp','Averaging in cases')]):
        title(f,name,label,.008+.497*j,.303)
        ax=axes(.091+.504*j,.07)
        for src,s,c in zip(sources,['o','^','s'],[blue,teal,orange]):
            z=a[a.source==src]
            ax.scatter(z.participant_mean_probability,z[field],color=c,s=18,marker=s,label=src)
        ax.set(xlabel='Mean predicted probability per participant',ylabel='AUROC change (pp)',ylim=(-12,11))
        rho=a[['participant_mean_probability',field]].corr(method='spearman').iloc[0,1]
        ax.text(.04,.89,f'ρ = {rho:+.3f}'.replace('-','−'),transform=ax.transAxes,weight='bold')
        if not j:
            ax.legend(fontsize=6.5,loc='lower right',frameon=False,handletextpad=.3,borderpad=.25)
    f.savefig(output,dpi=600)
    plt.close(f)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tables',type=Path,default=Path('supplementary_tables'))
    cli.add_argument('--output',type=Path,default=Path('FigureS7.png'))
    args=cli.parse_args()
    draw(args.tables,args.output)
