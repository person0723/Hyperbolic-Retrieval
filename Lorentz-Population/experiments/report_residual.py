"""Summary of exploratory and fresh-seed comparisons."""
from pathlib import Path
import pandas as pd
from scipy.stats import t
from .chords import CASES_NEW

if __name__=='__main__':
    path=Path('results/isotropic')
    df=pd.read_csv(path/'residual.csv')
    assert len(df)==3640
    df['batch']=(df.seed//1000)*1000
    rows=[]
    for (case,batch),part in df.groupby(['case','batch']):
        for method,x in part.groupby('method'):
            row=dict(case=case,batch=batch,method=method,p=x.p.mean())
            for metric in ['mre','r10','strain']:
                table=part.pivot(index='seed',columns='method',values=metric)
                assert table.shape==(20,7) and table.notna().all().all()
                row[metric]=table[method].mean()
                for ref in ['PCA','Haar','Spectral']:
                    delta=table[method]-table[ref]
                    row[metric+'_vs_'+ref]=delta.mean()
                    row[metric+'_half_'+ref]=delta.sem()*t.ppf(.975,19)
            rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(path/'residual_summary.csv',index=False,float_format='%.12g')
    z=result[result.batch==5000]
    for cases in (CASES_NEW[:4],CASES_NEW[4:]):
        print(z[z.case.isin(cases)].groupby('method')[['strain','mre','r10']].mean().round(7))
    print(z.pivot(index='case',columns='method',values='r10').round(5).to_string())
