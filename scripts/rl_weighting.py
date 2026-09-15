from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Normal


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def load_panel(path: str | Path, returns_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = Path(path)
    if p.is_dir():
        frames=[]
        for file in sorted([*p.glob("*.parquet"), *p.glob("*.csv")]):
            part=_read(file)
            if {"date","symbol","factor_value"} <= set(part): part=part.rename(columns={"factor_value":"value"})
            if {"date","symbol","value"} <= set(part):
                part=part[["date","symbol","value"]].copy(); part["factor"]=file.stem; frames.append(part)
        if not frames: raise ValueError("因子目录中没有兼容的 CSV/Parquet")
        if returns_path is None: raise ValueError("读取因子目录时必须提供 --returns")
        ret=_read(Path(returns_path)); df=pd.concat(frames,ignore_index=True).merge(ret[["date","symbol","next_return"]],on=["date","symbol"],how="inner")
    else:
        df = _read(p)
        if "factor" not in df and {"date","symbol","next_return"} <= set(df):
            value_cols=[c for c in df if c not in {"date","symbol","next_return"}]
            df=df.melt(id_vars=["date","symbol","next_return"],value_vars=value_cols,var_name="factor",value_name="value")
    needed = {"date", "symbol", "factor", "value", "next_return"}
    if not needed <= set(df): raise ValueError(f"缺少字段: {sorted(needed-set(df))}")
    df["date"] = pd.to_datetime(df.date); df["value"] = pd.to_numeric(df.value, errors="coerce"); df["next_return"] = pd.to_numeric(df.next_return, errors="coerce")
    daily_ret, daily_ic = {}, {}
    for (date, factor), g in df.dropna(subset=["value", "next_return"]).groupby(["date", "factor"]):
        if g.symbol.nunique() < 5: continue
        z = (g.value - g.value.mean()) / (g.value.std(ddof=0) or 1)
        daily_ret.setdefault(date, {})[factor] = float((z * g.next_return).mean())
        daily_ic.setdefault(date, {})[factor] = float(g.value.corr(g.next_return, method="spearman"))
    returns = pd.DataFrame.from_dict(daily_ret, orient="index").sort_index()
    ics = pd.DataFrame.from_dict(daily_ic, orient="index").sort_index().reindex(returns.index)
    common = [c for c in returns if returns[c].notna().mean() >= .8 and ics[c].notna().mean() >= .8]
    if len(common) < 2: raise ValueError("至少需要两个覆盖率达到 80% 的因子")
    return returns[common].fillna(0), ics[common].fillna(0)


def features(returns: pd.DataFrame, ics: pd.DataFrame, window: int = 20) -> np.ndarray:
    rows=[]; n=len(returns.columns)
    for i in range(len(returns)):
        a=max(0,i-window); ric=ics.iloc[a:i]; rr=returns.iloc[a:i]
        if len(rr)==0:
            rows.append(np.zeros(2*n+n*n+2,dtype=np.float32)); continue
        ic_mean=ric.mean().to_numpy(); ic_std=ric.std(ddof=0).fillna(0).to_numpy()
        corr=rr.corr().fillna(0).to_numpy()
        market=np.array([rr.mean(axis=1).mean(), rr.mean(axis=1).std(ddof=0)])
        rows.append(np.concatenate([ic_mean,ic_std,corr.reshape(n*n),market]))
    return np.nan_to_num(np.asarray(rows,dtype=np.float32))


def next_feature(returns:pd.DataFrame,ics:pd.DataFrame,window:int=20)->np.ndarray:
    n=len(returns.columns); ric=ics.iloc[-window:]; rr=returns.iloc[-window:]
    ic_mean=ric.mean().to_numpy(); ic_std=ric.std(ddof=0).fillna(0).to_numpy(); corr=rr.corr().fillna(0).to_numpy(); market=np.array([rr.mean(axis=1).mean(),rr.mean(axis=1).std(ddof=0)])
    return np.nan_to_num(np.concatenate([ic_mean,ic_std,corr.reshape(n*n),market]).astype(np.float32))[None,:]


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, n_factors: int, hidden: int = 64):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(state_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
        self.actor=nn.Linear(hidden,n_factors); self.critic=nn.Linear(hidden,1); self.log_std=nn.Parameter(torch.full((n_factors,),-1.5))
    def forward(self,x):
        h=self.body(x); return self.actor(h),self.critic(h).squeeze(-1)
    def sample(self,x,deterministic=False):
        mean,value=self(x); dist=Normal(mean,self.log_std.exp())
        logits=mean if deterministic else dist.sample(); weights=torch.softmax(logits,dim=-1)
        return weights,dist.log_prob(logits).sum(-1),value,logits


@dataclass
class Config:
    epochs:int=80; gamma:float=.98; clip:float=.2; lr:float=3e-4; turnover_penalty:float=.002; ic_reward:float=.05; seed:int=42


def rewards(weights: np.ndarray, factor_returns: np.ndarray, factor_ics: np.ndarray, turnover_penalty: float, ic_reward: float) -> np.ndarray:
    prev=np.vstack([np.full(weights.shape[1],1/weights.shape[1]),weights[:-1]])
    turnover=np.abs(weights-prev).sum(axis=1)
    port=(weights*factor_returns).sum(axis=1); ic=(weights*factor_ics).sum(axis=1)
    return port + ic_reward*ic - turnover_penalty*turnover


def discounted(x: np.ndarray,gamma:float)->np.ndarray:
    out=np.zeros_like(x,dtype=np.float32); acc=0.0
    for i in range(len(x)-1,-1,-1): acc=float(x[i])+gamma*acc; out[i]=acc
    return out


def train(states: np.ndarray, rets: np.ndarray, ics: np.ndarray, config: Config) -> tuple[ActorCritic,list[dict]]:
    seed_all(config.seed); model=ActorCritic(states.shape[1],rets.shape[1]); opt=torch.optim.Adam(model.parameters(),lr=config.lr); x=torch.tensor(states)
    logs=[]
    for epoch in range(config.epochs):
        with torch.no_grad(): w,old_logp,_,action_logits=model.sample(x)
        r=rewards(w.numpy(),rets,ics,config.turnover_penalty,config.ic_reward); target=torch.tensor(discounted(r,config.gamma)); adv=(target-target.mean())/(target.std()+1e-8)
        for _ in range(4):
            mean,value=model(x); dist=Normal(mean,model.log_std.exp()); logp=dist.log_prob(action_logits).sum(-1)
            ratio=(logp-old_logp).exp(); policy=-torch.min(ratio*adv,torch.clamp(ratio,1-config.clip,1+config.clip)*adv).mean()
            loss=policy+.5*((value-target)**2).mean()-.001*dist.entropy().sum(-1).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
        logs.append({"epoch":epoch+1,"reward":float(r.mean()),"loss":float(loss.detach())})
    return model,logs


def infer(model:ActorCritic,states:np.ndarray)->np.ndarray:
    with torch.no_grad(): return model.sample(torch.tensor(states),deterministic=True)[0].numpy()


def metrics(ret:np.ndarray)->dict:
    ret=np.asarray(ret); vol=ret.std(ddof=1)
    sharpe=float(ret.mean()/vol*np.sqrt(252)) if len(ret)>1 and vol>0 else 0.0
    nav=np.cumprod(1+ret); peak=np.maximum.accumulate(nav); mdd=float(np.min(nav/peak-1)) if len(nav) else 0
    return {"annual_return":float((nav[-1]**(252/len(ret))-1) if len(ret) and nav[-1]>0 else -1),"sharpe":sharpe,"max_drawdown":mdd}


def static_weights(train_ret:pd.DataFrame,train_ic:pd.DataFrame)->dict[str,np.ndarray]:
    n=train_ret.shape[1]; equal=np.full(n,1/n)
    icir=(train_ic.mean()/train_ic.std(ddof=1).replace(0,np.nan)).clip(lower=0).fillna(0).to_numpy(); icir=icir/icir.sum() if icir.sum() else equal
    score=(train_ret.mean()/train_ret.std(ddof=1).replace(0,np.nan)).clip(lower=0).fillna(0).to_numpy(); score=score/score.sum() if score.sum() else equal
    return {"equal":equal,"icir":icir,"score":score}


def save_checkpoint(model:ActorCritic,path:Path,columns:list[str],state_dim:int,config:Config,label:str)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"factors":columns,"state_dim":state_dim,"config":asdict(config),"label":label},path)


def load_checkpoint(path: str | Path) -> tuple[ActorCritic, dict]:
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    model=ActorCritic(int(checkpoint["state_dim"]),len(checkpoint["factors"])); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model,checkpoint


def online(panel:str,checkpoint_path:str,output:str,returns_path:str|None=None,update_model:bool=False)->dict:
    factor_ret,ics=load_panel(panel,returns_path); model,meta=load_checkpoint(checkpoint_path)
    if list(factor_ret.columns)!=list(meta["factors"]): raise ValueError("增量数据的因子名称或顺序与模型不一致")
    x=features(factor_ret,ics); state=torch.tensor(next_feature(factor_ret,ics)); model.train()
    if update_model:
        optimizer=torch.optim.Adam(model.parameters(),lr=float(meta["config"]["lr"])); w,logp,value,_=model.sample(state)
        realized=float((w.detach().numpy()[0]*factor_ret.iloc[-1].to_numpy()).sum()); target=torch.tensor([realized],dtype=torch.float32)
        loss=-(logp*target.detach()).mean()+.5*((value-target)**2).mean(); optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval(); weight=infer(model,next_feature(factor_ret,ics))[0]; out=Path(output); out.mkdir(parents=True,exist_ok=True)
    result={"as_of":str(factor_ret.index[-1].date()),"for_next_period":True,"weights":dict(zip(factor_ret.columns,map(float,weight))),"model_updated":update_model,"source_label":meta.get("label")}
    (out/"latest_weights.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    if update_model: save_checkpoint(model,out/"model_updated.pt",list(factor_ret.columns),x.shape[1],Config(**meta["config"]),"online_updated_user_model")
    return result


def run(panel:str,output:str,config:Config,returns_path:str|None=None)->dict:
    factor_ret,ics=load_panel(panel,returns_path); x=features(factor_ret,ics); n=len(x); a,b=int(n*.6),int(n*.8)
    if a<60 or n-b<20: raise ValueError("样本太短；至少需要约 134 个有效交易日，正式验收应覆盖三年以上")
    model,logs=train(x[:a],factor_ret.iloc[:a].to_numpy(np.float32),ics.iloc[:a].to_numpy(np.float32),config)
    w=infer(model,x[b:]); test=factor_ret.iloc[b:].to_numpy(); rl=(w*test).sum(1)
    baselines=static_weights(factor_ret.iloc[:a],ics.iloc[:a]); all_metrics={"rl":metrics(rl)}
    for name,weight in baselines.items(): all_metrics[name]=metrics(test@weight)
    best=max(v["sharpe"] for k,v in all_metrics.items() if k!="rl"); improvement=(all_metrics["rl"]["sharpe"]-best)/max(abs(best),1e-8)
    out=Path(output); out.mkdir(parents=True,exist_ok=True); save_checkpoint(model,out/"model.pt",list(factor_ret.columns),x.shape[1],config,"trained_on_user_data")
    pd.DataFrame(w,index=factor_ret.index[b:],columns=factor_ret.columns).to_csv(out/"daily_weights.csv",encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(out/"training_log.csv",index=False)
    report={"split":{"train_end":str(factor_ret.index[a-1].date()),"validation_end":str(factor_ret.index[b-1].date()),"test_start":str(factor_ret.index[b].date())},"metrics":all_metrics,"sharpe_improvement_vs_best_static":improvement,"passes_15pct_target":bool(improvement>.15),"config":asdict(config)}
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame({"RL":np.cumprod(1+rl),**{k:np.cumprod(1+test@v) for k,v in baselines.items()}},index=factor_ret.index[b:]).plot(figsize=(10,5)); plt.tight_layout(); plt.savefig(out/"comparison.png",dpi=140); plt.close()
    lines=["# 多因子动态权重回测", "",f"测试期：{report['split']['test_start']} 起（训练、验证和测试按时间顺序隔离）","","| 方案 | 夏普 | 年化收益 | 最大回撤 |","|---|---:|---:|---:|"]
    for k,v in all_metrics.items(): lines.append(f"| {k} | {v['sharpe']:.3f} | {v['annual_return']:.2%} | {v['max_drawdown']:.2%} |")
    lines += ["",f"RL 相对最佳静态方案的测试期夏普变化：**{improvement:.1%}**。", "","> 该结果只属于本次数据与划分，不保证未来表现；未达到 15% 时必须如实保留失败结论。"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return report


def main(argv=None)->int:
    p=argparse.ArgumentParser(description="PPO 多因子动态权重"); sub=p.add_subparsers(dest="mode",required=True)
    train_p=sub.add_parser("train"); train_p.add_argument("--panel",required=True); train_p.add_argument("--returns"); train_p.add_argument("--output",default="outputs/rl-weighting"); train_p.add_argument("--epochs",type=int,default=80); train_p.add_argument("--seed",type=int,default=42)
    online_p=sub.add_parser("online"); online_p.add_argument("--panel",required=True); online_p.add_argument("--returns"); online_p.add_argument("--checkpoint",required=True); online_p.add_argument("--output",default="outputs/rl-online"); online_p.add_argument("--update-model",action="store_true")
    a=p.parse_args(argv)
    result=run(a.panel,a.output,Config(epochs=a.epochs,seed=a.seed),a.returns) if a.mode=="train" else online(a.panel,a.checkpoint,a.output,a.returns,a.update_model)
    print(json.dumps(result.get("metrics",result),ensure_ascii=False,indent=2)); return 0


if __name__=="__main__": raise SystemExit(main())
