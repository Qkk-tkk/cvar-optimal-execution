"""Enrich the report with paired tail-cost intervals and render the local page."""
import csv,json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
report=json.loads((root/'results/report.json').read_text())
with (root/'results/daily.csv').open() as f:
    daily=list(csv.DictReader(f))
def tail_mean_matrix(values,alpha=.9):
    ordered=np.sort(values,axis=1)[:,::-1]
    mass=values.shape[1]*(1-alpha)
    whole=int(np.floor(mass+1e-10))
    fraction=mass-whole
    total=ordered[:,:whole].sum(axis=1)
    if fraction>1e-9:total+=fraction*ordered[:,whole]
    return total/mass
for row in report['summary']:
    row['tail_ci']=None
    reference=[r for r in daily if r['symbol']==row['symbol'] and float(r['size'])==row['size']
        and r['case']==row['case'] and r['strategy']=='Historical VWAP']
    selected=[r for r in daily if r['symbol']==row['symbol'] and float(r['size'])==row['size']
        and r['case']==row['case'] and r['strategy']==row['strategy']]
    base=np.array([float(r['penalized_bp']) for r in reference])
    costs=np.array([float(r['penalized_bp']) for r in selected])
    row['tail_difference']=row['cvar90']-next(x['cvar90'] for x in report['summary']
        if x['symbol']==row['symbol'] and x['size']==row['size'] and x['case']==row['case']
        and x['strategy']=='Historical VWAP')
    if row['case']=='historical':
        n=len(costs);rng=np.random.default_rng(42)
        starts=rng.integers(0,n,(2000,int(np.ceil(n/7))))
        index=((starts[:,:,None]+np.arange(7))%n).reshape(2000,-1)[:,:n]
        diff=tail_mean_matrix(costs[index])-tail_mean_matrix(base[index])
        row['tail_ci']=np.quantile(diff,[.025,.975]).tolist()
report['scenario_snapshot']=json.loads((root/'results/scenarios.json').read_text())
report['daily']=[dict(symbol=r['symbol'],date=r['date'],size=float(r['size']),case=r['case'],strategy=r['strategy'],cost=float(r['penalized_bp'])) for r in daily]
(root/'results/report.json').write_text(json.dumps(report,allow_nan=False))
fields=list(report['summary'][0])
with (root/'results/summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(report['summary'])
(root/'index.html').write_text((root/'page.html').read_text().replace('REPORT_DATA',json.dumps(report)))
