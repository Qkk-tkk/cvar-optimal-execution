"""Export a decision-time path fan without using its subsequent observations."""
from pathlib import Path
import json
import numpy as np
from base_model import load_market,fit_forecasts,utc_date
from tail_model import fit_predictor,predict_next,make_paths
root=Path(__file__).resolve().parent
snapshot=[]
for symbol in ['BTCUSDT','ETHUSDT']:
    market,_=load_market(root/'data',symbol)
    hourly=market[:,:,5].reshape(-1,24,12).sum(axis=2)
    forecasts=fit_forecasts(hourly)
    day=next(i for i in range(len(market)) if utc_date(market[i])=='2025-06-15')
    model=fit_predictor(hourly,day)
    train=hourly[day-20:day]
    returns=np.log(market[day-20:day,11::12,4]/market[day-20:day,::12,1])
    for hour in [0,12]:
        next_pred=predict_next(model,hourly[day,:hour],hourly[day-1],hour)
        v,p=make_paths(train.mean(axis=0),next_pred,train/forecasts[day-20:day],returns,hour)
        snapshot.append(dict(symbol=symbol,hour=hour,volume=v.tolist(),prices=p.tolist()))
(root/'results/scenarios.json').write_text(json.dumps(snapshot))
