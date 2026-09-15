import numpy as np
import pandas as pd

from pathlib import Path

from scripts.rl_weighting import Config, discounted, features, infer, load_checkpoint, metrics, next_feature, rewards, seed_all, static_weights, train


def test_weights_are_simplex_and_training_reproducible():
    seed_all(7); states=np.random.randn(40,10).astype("float32"); ret=np.random.randn(40,2).astype("float32")*.01; ic=np.random.randn(40,2).astype("float32")*.03
    m1,_=train(states,ret,ic,Config(epochs=2,seed=7)); m2,_=train(states,ret,ic,Config(epochs=2,seed=7))
    w1,w2=infer(m1,states),infer(m2,states)
    assert np.allclose(w1.sum(1),1); assert np.all(w1>=0); assert np.allclose(w1,w2)


def test_reward_penalizes_turnover():
    ret=np.zeros((2,2)); ic=np.zeros((2,2)); steady=np.array([[.5,.5],[.5,.5]]); flip=np.array([[1,0],[0,1]])
    assert rewards(steady,ret,ic,.1,0).sum()>rewards(flip,ret,ic,.1,0).sum()


def test_features_and_static_use_past_sample():
    idx=pd.date_range("2024-01-01",periods=30); r=pd.DataFrame({"a":np.arange(30)/1000,"b":np.arange(30)[::-1]/1000},index=idx); ic=r.copy()
    assert features(r,ic).shape==(30,10)
    original=features(r,ic); changed=r.copy(); changed.iloc[-1]=999
    assert np.allclose(original[-1],features(changed,ic)[-1])
    assert next_feature(r,ic).shape==(1,10)
    weights=static_weights(r.iloc[:20],ic.iloc[:20]); assert all(np.isclose(x.sum(),1) for x in weights.values())


def test_metrics_and_discounted():
    assert metrics(np.array([.01,-.005,.002]))["max_drawdown"]<0
    assert np.allclose(discounted(np.array([1,1]),.5),[1.5,1])


def test_bundled_checkpoint_is_explicitly_synthetic():
    model,meta=load_checkpoint(Path("assets/demo_pretrained.pt"))
    assert meta["label"]=="synthetic_demo_only_not_for_real_research"
    assert len(infer(model,np.zeros((1,meta["state_dim"]),dtype="float32"))[0])==len(meta["factors"])
