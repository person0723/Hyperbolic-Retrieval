from joint import *
from tangent import tangent_flip
from study import pd,NAMES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

scores=['mrd','local10','rec5','rec10','inv10','outer','loss','J']
z=pd.concat([pd.read_csv('main.csv'),pd.read_csv('tangent.csv')],ignore_index=True)
assert not z.duplicated(['name','seed','method','draw']).any()
assert np.allclose(z.loss,.5*(z.inv10+z.outer))
raw=z.groupby(['name','seed','method'])[scores].mean()
assert len(raw)==9*5*15
macro=raw.groupby('method').mean()
macro.to_csv('macro.csv')
raw.groupby(['name','method']).agg(['mean','std']).to_csv('by_dataset.csv')
print(macro.round(6).to_string())
C=pd.read_csv('main_calibration.csv')
cols=['joint_mse','ind_mse','noise','joint','ind','observed']
cal=C.groupby(['name','seed'])[cols].mean().groupby('name').mean()
cal.to_csv('calibration.csv')
print('calibration',cal.mean(),len(C)*192)
print('RMSE and reduction',np.sqrt(cal.mean().loc[cols[:3]]),1-cal.joint_mse.mean()/cal.ind_mse.mean())
print('mean loss difference and paired wins, ties, losses')
for key in ['rec10','loss']:
    v=raw[key].unstack()
    for tag in ['K_ind','Spectral','Gaussian','Trace','Unbiased','TangentRisk']:
        d=(v.K_joint-v[tag])*(1 if key=='rec10' else -1)
        print(key,tag,d.mean(),sum(d>1.e-8),sum(abs(d)<=1.e-8),sum(d< -1.e-8))
s=pd.read_csv('sensitivity.csv').groupby(['name','seed']).mean(numeric_only=True)
assert len(s)==45
print('sensitivity',s.mean())
main=z[z.method.isin(['K_ind','K_joint'])].groupby(['name','seed','method']).h.mean().unstack()
print('consistent picks',(s.joint==main.K_joint).sum(),(s.ind==main.K_ind).sum())
print('repeat different',(s.joint!=s.ind).sum())
for metric in ['rec10','loss']:
    d=s[metric]*(1 if metric=='rec10' else -1)
    print(metric,(d>1.e-8).sum(),(abs(d)<1.e-8).sum(),(d< -1.e-8).sum())

fig,axes=plt.subplots(1,2,figsize=(11,4.7))
colors=['#225795','#be5527','#018675']
ax=axes[0]
x=np.linspace(0,.9999,300)
for j,(a,b,c,label) in enumerate([(0,1,1.5,'Angular only'),(.81,1,.6,'Farther point has radial motion'),(-.49,.8,1.5,'Nearer point has radial motion')]):
    p=tangent_flip(a,b,c,x*np.sqrt(b*c),8,160)
    ax.plot(x,p*100,label=label,color=colors[j],lw=2.4)
ax.set(xlabel='Absolute cosine between tangent directions',ylabel='Limiting inversion probability (%)',ylim=(-1,52),xlim=(0,1))
ax.set_title('Local comparisons with 8 random dimensions',loc='left',fontsize=11,weight='bold')
ax.legend(frameon=False,fontsize=8.5,loc='lower left')
ax=axes[1]
for j,(tag,label) in enumerate([('ind_mse','Independent errors'),('joint_mse','Shared projection'),('noise','Monte Carlo noise estimate')]):
    y=np.sqrt(cal[tag].loc[NAMES])*100
    ax.scatter(y,np.arange(9)[::-1]+.19*(1-j),s=26,label=label,color=colors[[1,0,2][j]])
ax.set_yticks(np.arange(9)[::-1],NAMES)
ax.set(xlabel='RMSE against 256 redraws (percentage points)',xlim=(0,8),ylim=(-.55,8.5))
ax.set_title('Held-out prediction of inversion probabilities',loc='left',fontsize=11,weight='bold')
ax.legend(frameon=False,fontsize=8,loc='upper right')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(color='#e0e4e9',lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
fig.subplots_adjust(left=.07,right=.98,bottom=.15,top=.89,wspace=.39)
fig.savefig('comparison.png',dpi=170)
