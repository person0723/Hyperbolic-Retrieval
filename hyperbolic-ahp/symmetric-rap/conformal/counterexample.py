"""High-precision ranking collapse on a ray and explicit uniform distance control."""
import csv
import mpmath as mp
mp.mp.dps=80


def case(K,h,b):
    r=mp.mpf(2)
    f=lambda x: 2*mp.atanh(mp.sqrt((1-b)/(1+b))*mp.tanh(x/2))
    left=f(r)-f(r-h)
    right=f(r+h)-f(r)
    delta=(left-right)/6
    assert delta>0 and delta<h/6
    inward=[r-h+delta*j/K for j in range(K)]
    outward=[r+h+delta+delta*j/K for j in range(K)]
    raw=[r]+inward+outward
    new=list(map(f,raw))
    def top(x):
        return set(sorted(range(1,len(x)),key=lambda i:abs(x[0]-x[i]))[:K])
    assert not top(raw)&top(new)
    worst=max(abs(abs((new[i]-new[j])/(raw[i]-raw[j]))-1) for i in range(len(new)) for j in range(i))
    bound=1-mp.sqrt(1-b*b)/(1+b*mp.cosh(max(raw)))
    assert worst<bound
    relgap=(min(outward)-r)/h-1
    return dict(k=K,h=float(h),b=float(b),relative_gap=float(relgap),recall=0.,
                worst_relative_error=float(worst),upper=float(bound),delta=float(delta))


if __name__=='__main__':
    rows=[case(K,mp.mpf(h),mp.mpf(b)) for K in [5,10,50] for h in ['.5','.1','.001'] for b in ['.1','.001','1.e-6','1.e-10']]
    with open('counterexample.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(rows[23])
