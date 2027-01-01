"""Freeze the loss weights, change compression."""
from bench import *


def transfer():
    rows=[]
    for name in NAMES[:5]:
        for seed in [170,171,172]:
            for z in case(name,seed,None,n=1024,d=64,k=8,methods=['Trace','Rank','Balanced','BalancedFixed','Full']):
                rows.append(z)
            print(name,seed,flush=True)
        pd.DataFrame(rows).to_csv('transfer.csv',index=False)


if __name__=='__main__':transfer()
