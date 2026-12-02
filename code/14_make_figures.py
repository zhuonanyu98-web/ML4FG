import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from pathlib import Path
P=Path(__file__).resolve().parents[1]; T=P/'tables'; N=P/'retrain_nowd'; F=P/'figures'
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(n):
    plt.savefig(F/f'{n}.pdf',bbox_inches='tight'); plt.savefig(F/f'{n}.png',dpi=300,bbox_inches='tight'); plt.close()
BLUE,ORANGE,GREY,GREEN='#2c6fbb','#e07b24','#8a8a8a','#3a9a5b'
# 1 cartoon
fig,ax=plt.subplots(figsize=(7.4,3.8)); ax.set_xlim(0,104); ax.set_ylim(0,52); ax.axis('off')
def box(x,y,w,h,t,fc,fs=6.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec='#444',lw=.8))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.35)
def arrow(a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1,color='#444'))
for x,t in ((11,'1. Task'),(49,'2. Models'),(89,'3. Evaluation')): ax.text(x,50,t,ha='center',fontweight='bold',fontsize=9)
ax.add_patch(Circle((11,40),6.5,fc='#eaf2fb',ec='#444')); ax.text(11,40,'K562\ncell',ha='center',va='center',fontsize=8)
for x,l,c in ((5.5,'gene a',BLUE),(16.5,'gene b',ORANGE)):
    box(x-4,24,8,4.5,l,'white'); arrow((x,29.3),(11+(x-11)*.55,33.8)); ax.plot([x-3,x+3],[22.5,22.5],color=c,lw=3)
ax.text(11,14,'CRISPRa activates\nboth genes.\n\nWhen does the effect\ndiffer from\neffect a + effect b?',ha='center',va='center',fontsize=7.5)
arrow((21.5,26),(26.5,26))
box(28,21,42,9,'GEARS encoder\ngene co-expression graph and Gene Ontology graph','#f7f7f7')
box(28,36,19,9,'GEARS\nsum the two\nperturbation vectors','#eeeeee')
box(51,36,19,9,'+A\nSet Transformer\nattention pooling','#dcebfa')
arrow((37.5,30.6),(37.5,35.4)); arrow((60.5,30.6),(60.5,35.4))
box(28,3,42,11,'+B (can be combined with +A)\ncontrol + single effect a + single effect b\n+ learned residual','#fdebd8')
arrow((49,20.4),(49,14.7))
arrow((70.8,40.5),(76.5,36)); arrow((70.8,8.5),(76.5,30))
box(78,27,23,13,'Predicted mean\nexpression of\n5,045 genes for a\nheld-out pair','#e8f5ec')
arrow((89.5,26.4),(89.5,21.2))
box(78,3,23,17,'Measured mean\nand 6 baselines\n\nexpression error\nresidual agreement\ninteraction ranking','white')
save('fig1_overview')
# 2 EDA
p=pd.read_csv(T/'EDA_pair_nonadditivity.csv'); q=pd.read_csv(T/'QC_per_condition.csv')
fig,ax=plt.subplots(2,2,figsize=(7.2,5.2))
q=q[q.cond!='ctrl']; dbl=~q.cond.str.contains('ctrl')
bins=np.linspace(0,q.n.max()+1,30)
ax[0,0].hist([q.n[~dbl],q.n[dbl]],bins=bins,label=['single (stored label)','double'],color=[BLUE,ORANGE],histtype='stepfilled',alpha=.6); ax[0,0].legend(frameon=False,fontsize=7); ax[0,0].set(xlabel='cells per stored condition',ylabel='conditions',title='a. Cells per condition')
ax[0,1].hist(p.ratio,bins=28,color=GREEN); ax[0,1].axvline(2,ls='--',c='k',lw=.8); ax[0,1].set(xlabel='non-additive residual / noise estimate',ylabel='pairs',title=f'b. Non-additivity ({(p.ratio>=2).sum()} of {len(p)} pairs ≥ 2)')
ax[1,0].scatter(p.c1,p.c2,c=np.where(p.ratio>=2,ORANGE,GREY),s=12); ax[1,0].axvline(1,c='gray',lw=.6); ax[1,0].axhline(1,c='gray',lw=.6); ax[1,0].set(xlabel='coefficient of gene a',ylabel='coefficient of gene b',title='c. double ≈ c1·Δa + c2·Δb')
lab={'additive-like (within noise)':'additive-like','other non-additive':'other','buffering':'buffering','dominant (epistatic)':'dominant','synergistic':'synergistic'}
vc=p.type.value_counts()[list(lab)]; ax[1,1].barh([lab[k] for k in vc.index][::-1],vc.values[::-1],color=BLUE)
for i,v in enumerate(vc.values[::-1]): ax[1,1].text(v+1,i,str(v),va='center',fontsize=7)
ax[1,1].set(xlabel='pairs',title='d. Heuristic categories',xlim=(0,82))
plt.tight_layout(); save('fig2_eda')
# 3 forest of main metrics
s=pd.concat([pd.read_csv(T/'model_summary_with_95CI.csv'),pd.read_csv(N/'summary/summary_ci_nowd.csv')])
names={'no_change':'No change','mean_effect':'Mean effect','additive_train_zero':'Train-only additive (zero)','additive_train_mean':'Train-only additive (mean)','additive':'Oracle additive','scaled_additive':'Scaled oracle additive','gears':'GEARS','B':'GEARS+B','A':'GEARS+A, original','AB':'GEARS+A+B, original','A_nowd':'GEARS+A, retrained','AB_nowd':'GEARS+A+B, retrained'}
order=list(names); y=np.arange(len(order))[::-1]; col=[GREEN if m.endswith('_nowd') else BLUE if m in ('gears','A','B','AB') else GREY for m in order]
fig,ax=plt.subplots(2,2,figsize=(7.2,5.6),sharey=True)
for a,(met,ttl) in zip(ax.flat,[('mse_de20','a. DE20 MSE (lower is better)'),('mse_nonadd20','b. Nonadd20 MSE (lower is better)'),('resid2_pearson','c. Scaled-residual Pearson r'),('rank_partial_spearman_mag2','d. Partial Spearman of magnitude')]):
    t=s[s.metric==met].set_index('model').loc[order]
    for yi,(m,r),c in zip(y,t.iterrows(),col): a.errorbar(r['mean'],yi,xerr=[[r['mean']-r.ci_lo],[r.ci_hi-r['mean']]],fmt='o',ms=4,color=c,capsize=2)
    a.set_title(ttl,fontsize=9)
    if not met.startswith('mse'): a.axvline(0,c='gray',lw=.6)
for a in ax[:,0]: a.set_yticks(y); a.set_yticklabels([names[m] for m in order])
plt.tight_layout(); save('fig3_metrics')
# 4 paired differences
d=pd.concat([pd.read_csv(T/'paired_differences_with_95CI.csv'),pd.read_csv(N/'summary/paired_diffs_nowd.csv')])
comp=[('B','gears','B − GEARS'),('B','additive_train_mean','B − train-only mean'),('gears','additive_train_mean','GEARS − train-only mean'),('A','gears','A orig. − GEARS'),('AB','B','A+B orig. − B'),
      ('A_nowd','gears','A retr. − GEARS'),('AB_nowd','B','A+B retr. − B'),('A_nowd','A','A retr. − A orig.'),('AB_nowd','AB','A+B retr. − A+B orig.')]
fig,ax=plt.subplots(1,3,figsize=(7.2,3.2),sharey=True); y=np.arange(len(comp))[::-1]
for a,(met,ttl) in zip(ax,[('mse_de20','a. Δ DE20 MSE'),('mse_nonadd20','b. Δ Nonadd20 MSE'),('resid2_pearson','c. Δ scaled-residual r')]):
    for yi,(m,ref,_) in zip(y,comp):
        r=d[(d.model==m)&(d.ref==ref)&(d.metric==met)].iloc[0]; a.errorbar(r.mean_diff,yi,xerr=[[r.mean_diff-r.ci_lo],[r.ci_hi-r.mean_diff]],fmt='o',ms=4,color=GREEN if m.endswith('_nowd') else BLUE,capsize=2)
    a.axvline(0,c='k',lw=.7,ls='--'); a.set_title(ttl,fontsize=9)
ax[0].set_yticks(y); ax[0].set_yticklabels([c[2] for c in comp]); plt.tight_layout(); save('fig4_paired')
# 5 validation curves
fig,axs=plt.subplots(2,3,figsize=(7.2,4.0),sharey=True,sharex=True); ax=axs.flat
for a,m in zip(ax,['gears','A','A_nowd','B','AB','AB_nowd']):
    for sd in range(1,6):
        l=pd.read_csv((N/'results' if m.endswith('_nowd') else P/'per_run_results')/f'{m}_seed{sd}_trainlog.csv'); a.plot(l.epoch,l.val_mse_de,lw=1,color=f'C{sd-1}',label=f'seed {sd}')
        i=l.val_mse_de.idxmin(); a.plot(l.epoch[i],l.val_mse_de[i],'o',ms=4,color=f'C{sd-1}',mec='k',mew=.5)
    a.set_title(names[m],fontsize=9)
for a in axs[1]: a.set_xlabel('epoch')
for a in axs[:,0]: a.set_ylabel('validation mse_de')
axs[0,2].legend(fontsize=6,frameon=False); plt.tight_layout(); save('fig5_curves')
# 6 interaction classification
r=pd.read_csv(N/'summary/interaction_classification.csv'); r=r[(r.score=='pred_mag')&(r.thr==2)].set_index('model').loc[order]; y=np.arange(len(order))[::-1]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for a,k,ttl,base in ((ax[0],'auroc','a. AUROC',.5),(ax[1],'auprc','b. auPR',r.prevalence.iloc[0])):
    for yi,(m,row),c in zip(y,r.iterrows(),col): a.errorbar(row[k],yi,xerr=[[max(row[k]-row[k+'_lo'],0)],[max(row[k+'_hi']-row[k],0)]],fmt='o',ms=4,color=c,capsize=2)
    a.axvline(base,c='gray',ls='--',lw=.7); a.axvline(r.loc['no_change',k],c=ORANGE,ls=':',lw=1); a.set_title(ttl,fontsize=9)
ax[0].set_yticks(y); ax[0].set_yticklabels([names[m] for m in order]); plt.tight_layout(); save('fig6_classification')
# 7 attention collapse
z=pd.read_csv(F/'attention_smoke_qnorms.csv').sort_values('step')
fig,ax=plt.subplots(1,2,figsize=(7.2,2.4),sharey=True)
for a,k,ttl in ((ax[0],'sab','a. Set Attention Block'),(ax[1],'pma','b. Pooling attention (PMA)')):
    a.semilogy(z.step,z[f'{k}_q_nowd'],color=BLUE,label='no weight decay on module')
    w=z[f'{k}_q_wd'].replace(0,np.nan); a.semilogy(z.step,w,color=ORANGE,label='weight decay 5e-4 (original)')
    a.set_title(ttl,fontsize=9); a.set_xlabel('training step (first epoch)')
ax[0].set_ylabel('norm of query projection'); ax[0].legend(fontsize=7,frameon=False,loc='lower left')
ax[0].text(.98,.55,'exactly 0 from\nstep 1,400',transform=ax[0].transAxes,ha='right',fontsize=7,color=ORANGE)
plt.tight_layout(); save('fig7_attention')
