# null distribution of the Shao-Zhang (2010) self-normalised change-point statistic
import numpy as np, sys
from concurrent.futures import ProcessPoolExecutor
def stat(x):
    x = x - x.mean(-1, keepdims=True); T = x.shape[-1]; t = np.arange(1, T + 1.)
    def left(x):
        S = x.cumsum(-1); return S, (S**2).cumsum(-1) - 2*S/t*(t*S).cumsum(-1) + S**2/t**2*(t**2).cumsum()
    S, L = left(x); _, R = left(x[..., ::-1]); R = R[..., ::-1]
    return (S[..., :-1]**2 / T / ((L[..., :-1] + R[..., 1:]) / T**2)).max(-1)
def job(s): return stat(np.random.default_rng(s).normal(size=(2500, 1000)))
if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex: q = np.concatenate(list(ex.map(job, range(80))))
    P = [.9,.7,.5,.3,.2,.1,.05,.025,.01,.005,.001]
    print(len(q)); print(P); print(np.round(np.quantile(q, 1-np.array(P)), 2).tolist())
