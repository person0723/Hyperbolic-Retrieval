from bench import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

z=pd.concat([pd.read_csv(x+'.csv') for x in ['main','matched']])
g=pd.read_csv('dilation.csv')
assert len(z)==45*15 and not z.duplicated(['name','seed','method']).any()
assert len(g)==45*3*4 and not g.duplicated(['name','seed','model','rule']).any()
assert np.max(abs(z.log_rms**2-z['shape']**2-z.bias**2))<1.e-10
for tag in ['Gaussian','Trace','RatioRank']:
    a=z[z.method==tag].set_index(['name','seed']).sort_index()
    b=g[(g.model==tag)&(g.rule=='Identity')].set_index(['name','seed']).sort_index()
    assert np.max(abs(a.rec10-b.rec10))<1.e-8
cols=['mrd','local10','rec5','rec10','inv10','J','defect','mass','shape','bias','cond_med','train_rec10','train_defect','train_shape','fit_ms']
s=z.groupby('method')[cols].mean()
s.to_csv('macro.csv')
z.groupby(['name','method'])[cols].agg(['mean','std']).to_csv('by_dataset.csv')
g.groupby(['model','rule'])[['b','calib_J','rec10','mrd','local10','J','min_factor']].mean().to_csv('dilation_summary.csv')
print(s.round(5).to_string())
print(z[z.method.isin(['RatioRank','Full','Matched','AbsoluteRank','Balanced','Rank','Metric'])].pivot_table(index='name',columns='method',values='rec10').round(4).to_string())
print(z.groupby(['method','status']).size())
for key in ['J','rec10','mrd','shape','defect']:
    v=z.pivot(index=['name','seed'],columns='method',values=key)
    for model,ref in [('RatioRank','AbsoluteRank'),('RatioRank','Full'),('RatioRank','Matched'),('RatioRank','Rank'),
                      ('Balanced','Full'),('Balanced','Matched'),('Balanced','BalancedFixed'),
                      ('Metric','Trace'),('Metric','IsoMetric')]:
        delta=(v[model]-v[ref])*(1 if key=='rec10' else -1)
        print(key,model,ref,'signed gain',round(delta.mean(),6),'W/T/L',sum(delta>1.e-9),sum(abs(delta)<=1.e-9),sum(delta< -1.e-9))
print(pd.read_csv('pilot.csv').pivot_table(index='method',columns='name',values='rec10'))
print('medians in milliseconds',z.groupby('method').fit_ms.median())
fig,axes=plt.subplots(1,2,figsize=(11.3,4.8),gridspec_kw={'width_ratios':[1.03,1]})
b=np.linspace(0,.5,501)
def f(r):return 2*np.arctanh(np.sqrt((1-b)/(1+b))*np.tanh(.5*r))
ax=axes[0]
blue='#235988';red='#B14722';green='#148071'
ax.plot(b,f(2)-f(1.1),color=blue,label='Inward document, r = 1.1',lw=2.5)
ax.plot(b,f(3)-f(2),color=red,label='Outward document, r = 3.0',lw=2.5)
ax.axvline(.0318452178,color='#595959',ls='--',lw=1.1)
ax.annotate('Order flips at 0.03185',(.031845,.83),xytext=(.13,.91),arrowprops={'arrowstyle':'->','lw':1},fontsize=10)
ax.set(xlabel='Contraction parameter b',ylabel='Distance from query at r = 2',xlim=(0,.5),ylim=(.15,1.05))
ax.set_title('Exact conformality, reversed ranking',fontsize=12,weight='bold',loc='left')
ax.legend(frameon=False,fontsize=9,loc='upper right',bbox_to_anchor=(1,.815))
ax=axes[1]
pos={'Metric':(4,-12),'Ratio':(4,-12),'RatioRank':(8,-13),'Balanced':(-55,6),'Rank':(4,4),'Matched':(5,-13),'Trace':(-22,-15),'PCA':(-22,-15)}
for key,offset in pos.items():
    row=s.loc[key]
    x,y=row.defect,row.rec10*100
    ax.scatter([x],[y],s=46,color=green if key in ['Balanced','RatioRank'] else blue)
    ax.annotate(key,(x,y),xytext=offset,textcoords='offset points',fontsize=9)
ax.set(xlabel='Tangent conformal defect (lower is better)',ylabel='Held-out Recall@10 (%)',ylim=(57.8,65.3),xlim=(.082,.207))
ax.set_title('Shape and retrieval on nine datasets',fontsize=12,weight='bold',loc='left')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(color='#e0e5e9',linewidth=.6)
    ax.set_axisbelow(True)
fig.tight_layout(pad=1.3,w_pad=2.5)
fig.savefig('results.png',dpi=155)
