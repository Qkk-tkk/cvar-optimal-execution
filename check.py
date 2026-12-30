"""Independent tests of gradients, CVaR, scenario timing and output invariants."""
from pathlib import Path
import numpy as np
from tail_model import components,empirical_cvar,optimize_cvar,make_paths,predict_next,fit_predictor
from base_model import load_market
root=Path(__file__).resolve().parent
rng=np.random.default_rng(2026)
volumes=np.exp(rng.normal(5,.25,(20,6)))
prices=np.cumsum(rng.normal(0,10,(20,6)),axis=1)
y=np.full(6,.1)
losses,gradient,risk,risk_gradient=components(y,volumes,prices,50,.8,20)
for j in range(6):
    plus=y.copy();minus=y.copy();plus[j]+=1e-6;minus[j]-=1e-6
    lp,_,rp,_=components(plus,volumes,prices,50,.8,20)
    lm,_,rm,_=components(minus,volumes,prices,50,.8,20)
    assert np.allclose((lp-lm)/2e-6,gradient[:,j],rtol=1e-5,atol=1e-5)
    assert abs((rp-rm)/2e-6-risk_gradient[j])<1e-5
assert abs(empirical_cvar(np.arange(20.)) -18.5)<1e-10
assert abs(empirical_cvar(np.array([3.,3.,3.]))-3)<1e-10
neutral,_=optimize_cvar(1,volumes,prices,50,20,tail_weight=0.)
averse,meta=optimize_cvar(1,volumes,prices,50,20,tail_weight=1.)
assert abs(neutral.sum()-1)<1e-6 and abs(averse.sum()-1)<1e-6
neutral_losses=components(neutral,volumes,prices,50,1.,20)[0]
averse_losses=components(averse,volumes,prices,50,1.,20)[0]
assert empirical_cvar(averse_losses)<=empirical_cvar(neutral_losses)+1e-5
assert meta['violation']<1e-5
scarce,info=optimize_cvar(1,np.ones((20,6)),np.zeros((20,6)),100,20)
assert scarce.sum()<.01 and info['forecast_shortage']>.99
# Identical scenarios reduce to a known inverse-liquidity quadratic allocation.
identical=np.tile([50.,100.,150.],(20,1))
uniform_prices=np.zeros((20,3))
analytic,meta=optimize_cvar(1,identical,uniform_prices,10.,0.)
assert np.allclose(analytic,np.array([1,2,3])/6,atol=2e-4)
raw,_=load_market(root/'data','BTCUSDT')
hourly=raw[:,:,5].reshape(-1,24,12).sum(axis=2)
model=fit_predictor(hourly,155)
before=predict_next(model,hourly[155,:12],hourly[154],12)
changed=hourly.copy();changed[155,12:]*=100
after=predict_next(model,changed[155,:12],changed[154],12)
assert before==after
print('PASS: finite-difference gradients, exact finite-sample CVaR, tail-risk tradeoff, feasibility and causal features')
import json,csv
path=root/'results/report.json'
if path.exists():
    report=json.loads(path.read_text())
    if not report['smoke']:
        with (root/'results/daily.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==(2*30+2*3*3)*2*5
        assert len({(r['symbol'],r['date'],r['case'],r['size'],r['strategy']) for r in rows})==len(rows)
        assert all(0<=float(r['completion'])<=1.000001 for r in rows)
        assert report['diagnostics']['max_violation']<1e-5
        assert len(report['frontier'])==10
        print('PASS: 780 unique historical/stress runs, inventory bounds and solver feasibility')
