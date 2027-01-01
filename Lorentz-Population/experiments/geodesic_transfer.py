"""Off-model check. Use the fixed-radius expansion at each row's own radius."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from src.geometry import gram,project,angular_map
from src.chords import neighbors,recall
from src.geodesic import predict
from .isotropic import haar
from .chords import split,CASES_NEW


def trial(case,seed,cache='../data'):
    x,_,q,k=split(case,seed,cache)
    src=gram(q,x)
    real=np.arccosh(np.maximum(1,src))
    truth=neighbors(src,10)
    for name,P in [('Haar',haar(x.shape[1]-1,k,seed+21000)[0]),('PCA',angular_map(x,k))]:
        for label,f in [('hard',lambda u:project(u,P)),
                        ('scale',lambda u:predict(u,P,False)),
                        ('profile',lambda u:predict(u,P,True))]:
            low=gram(f(q),f(x))
            err=np.arccosh(np.maximum(low,1))/real-1
            yield dict(case=case,seed=seed,frame=name,method=label,
                       risk=np.mean(err**2),mre=np.mean(abs(err)),
                       overlap=recall(truth,neighbors(low,10)).mean())


if __name__=='__main__':
    path=Path('results/geodesic')
    path.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(row for case in CASES_NEW for seed in range(12000,12020)
                    for row in trial(case,seed))
    df.to_csv(path/'transfer.csv',index=False,float_format='%.14g')
    rows=[]
    for (name,case),z in df.groupby(['frame','case']):
        for label in ['hard','scale','profile']:
            row=dict(case=case,frame=name,method=label)
            for metric in ['risk','mre','overlap']:
                tab=z.pivot(index='seed',columns='method',values=metric)
                delta=tab[label]-tab.hard
                row[metric]=tab[label].mean()
                row[metric+'_delta']=delta.mean()
                row[metric+'_half']=delta.sem()*t.ppf(.975,len(delta)-1)
            rows.append(row)
    z=pd.DataFrame(rows)
    z.to_csv(path/'transfer_summary.csv',index=False,float_format='%.14g')
    for names in (CASES_NEW[:4],CASES_NEW[4:]):
        print(z[z.case.isin(names)].groupby(['frame','method'])[['risk','mre','overlap']].mean())
    print(z.query("method=='profile'").pivot(index="case",columns="frame",values="risk_delta"))
