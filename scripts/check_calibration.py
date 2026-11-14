"""Statistical calibration check of the inference (slow: a few minutes).

True parameters are drawn from the prior and data are generated with thermal
noise and flux-scale errors.  For a correct likelihood the 68 % and 95 %
credible intervals must then contain the truth 68 % and 95 % of the time.
Coarse grids in a_max under-cover; the grid below is fine enough.

    python scripts/check_calibration.py
"""
import time
from dataclasses import replace

import numpy as np

import mwrl
from mwrl.inference import posterior as post


def main():
    inf = mwrl.InferenceConfig(mwrl.GridAxis(-2.0, 1.0, 181), mwrl.GridAxis(-1.5, 1.0, 201), mwrl.GridAxis(10.0, 50.0, 121))
    bands=tuple(mwrl.ObservationBand(n,f,0.04,rms,c) for n,f,rms,c in (("B3",100,0.02,0.05),("B6",230,0.04,0.10),("B7",345,0.08,0.10)))
    base=mwrl.ExperimentConfig(source=mwrl.RingModel(1,1,20,40.0,5.0),bands=bands,inference=inf,inject_noise=True,inject_calibration_error=True)
    rng=np.random.default_rng(0); N=600; hit68=np.zeros(3); hit95=np.zeros(3); qs=[]
    t=time.time()
    for k in range(N):
        th=(rng.uniform(-2,1), rng.uniform(-1.5,1), rng.uniform(10,50))
        cfg=replace(base, source=replace(base.source, sigma0_g_cm2=10**th[0], amax_mm=10**th[1], temperature_K=th[2]))
        r=mwrl.fit_grid(mwrl.simulate_profiles(cfg, rng=rng), cfg)
        q=[post.quantile_position(r.axes[p], r.marginal(p), th[i]) for i,p in enumerate(post.PARAMS)]
        qs.append(q)
    qs=np.array(qs)
    print("time %.1f"%(time.time()-t))
    print("coverage68:", ((qs>0.16)&(qs<0.84)).mean(0), " coverage95:", ((qs>0.025)&(qs<0.975)).mean(0))
    print("mean truth quantile (0.5 expected):", qs.mean(0))


if __name__ == "__main__":
    main()
