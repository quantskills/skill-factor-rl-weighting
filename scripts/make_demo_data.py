from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output",default="data/demo.csv"); p.add_argument("--days",type=int,default=800); p.add_argument("--symbols",type=int,default=60); p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    rng=np.random.default_rng(a.seed); dates=pd.bdate_range("2021-01-01",periods=a.days); names=["momentum","quality","value"] ; rows=[]
    for t,date in enumerate(dates):
        regime=(t//160)%3; raw=rng.normal(size=(a.symbols,3)); alpha=np.array([.0018,.0006,.0003]) if regime==0 else np.array([.0003,.0018,.0006]) if regime==1 else np.array([.0006,.0003,.0018]); ret=raw@alpha+rng.normal(0,.01,a.symbols)
        for i in range(a.symbols):
            for j,name in enumerate(names): rows.append((date,f"S{i:04d}",name,raw[i,j],ret[i]))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows,columns=["date","symbol","factor","value","next_return"]).to_csv(out,index=False); print(out)
if __name__=="__main__": main()
