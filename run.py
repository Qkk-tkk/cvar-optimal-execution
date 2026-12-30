"""Full-path CVaR execution; June retrospective evaluation and labeled stress tests."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from base_model import load_market,fit_forecasts,optimize_schedule,utc_date
from tail_model import (fit_predictor,predict_next,make_paths,optimize_cvar,
                        empirical_cvar,TAIL_WEIGHT)
ROOT=Path(__file__).resolve().parent
STRATEGIES=['Historical VWAP','Inventory MPC','Risk-neutral paths','CVaR paths','Shuffled CVaR']
CASES=['historical','liquidity_drop','adverse_gap','higher_costs']

def market_case(original,case):
    day=original.copy()
    if case=='liquidity_drop':
        day[144:,5]*=.25
        day[144:,7]*=.25
    if case=='adverse_gap':
        day[144:,1:5]*=1.03
        day[144:,7]*=1.03
    return day

def bootstrap_pair(values):
    values=np.asarray(values);rng=np.random.default_rng(42)
    starts=rng.integers(0,len(values),(2000,int(np.ceil(len(values)/7))))
    indices=((starts[:,:,None]+np.arange(7))%len(values)).reshape(2000,-1)[:,:len(values)]
    return np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()

def shuffled_paths(seasonal,next_prediction,ratios,returns,hour):
    # Preserve each hour's joint volume/return pairing; destroy cross-hour ordering.
    rng=np.random.default_rng(42+hour)
    rv=ratios.copy();rr=returns.copy()
    for j in range(24):
        perm=rng.permutation(len(ratios))
        rv[:,j]=ratios[perm,j];rr[:,j]=returns[perm,j]
    return make_paths(seasonal,next_prediction,rv,rr,hour)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    daily=[];decisions=[];trades=[];frontier=[];manifests=[]
    diagnostics=dict(calls=0,max_violation=0.,iterations=0)
    for symbol in ['BTCUSDT','ETHUSDT']:
        market,manifest=load_market(ROOT/'data',symbol);manifests+=manifest
        volumes=market[:,:,5].reshape(-1,24,12).sum(axis=2)
        forecasts=fit_forecasts(volumes)
        all_returns=np.log(market[:,11::12,4]/market[:,::12,1])
        days=[i for i in range(60,len(market)) if utc_date(market[i])>='2025-06-01']
        if args.smoke:days=days[:1]
        for day_index in days:
            date=utc_date(market[day_index])
            train=volumes[day_index-20:day_index]
            seasonal=train.mean(axis=0)
            ratios=train/forecasts[day_index-20:day_index]
            history_returns=all_returns[day_index-20:day_index]
            sigma=float(history_returns.std()*10000)
            predictor=fit_predictor(volumes,day_index)
            cases=CASES if date in ['2025-06-05','2025-06-15','2025-06-25'] else ['historical']
            for case in cases:
                actual=market_case(market[day_index],case)
                actual_hourly=actual[:,5].reshape(24,12).sum(axis=1)
                fee,impact=(3.,30.) if case=='higher_costs' else (1.,10.)
                arrival=actual[0,1];last=actual[-1,4]
                for size in [.02,.08]:
                    order=float(size*train.sum(axis=1).mean())
                    capacity=.1*actual[:,5].sum()
                    for strategy in STRATEGIES:
                        remaining=1.;cash=0.;fees=0.;forecast_shortages=0;cap_hits=0
                        for hour in range(24):
                            if remaining<1e-9:break
                            before=remaining
                            next_prediction=predict_next(predictor,actual_hourly[:hour],
                                                         volumes[day_index-1],hour)
                            info={}
                            if strategy=='Historical VWAP':
                                request_fraction=remaining*seasonal[hour]/seasonal[hour:].sum()
                            elif strategy=='Inventory MPC':
                                scale=np.clip(next_prediction/seasonal[hour],.1,10)
                                predicted=seasonal[hour:]*np.exp(np.log(scale)*np.exp(-np.arange(24-hour)/4))
                                plan,shortage,iterations=optimize_schedule(
                                    remaining,predicted,order,sigma,True,impact_bp=impact)
                                request_fraction=float(plan[0]);forecast_shortages+=shortage>0
                            else:
                                generator=shuffled_paths if strategy=='Shuffled CVaR' else make_paths
                                path_volumes,path_prices=generator(seasonal,next_prediction,ratios,
                                                                   history_returns,hour)
                                weight=0. if strategy=='Risk-neutral paths' else TAIL_WEIGHT
                                plan,info=optimize_cvar(remaining,path_volumes,path_prices,order,sigma,
                                                       tail_weight=weight,fee_bp=fee,impact_bp=impact)
                                diagnostics['calls']+=1
                                diagnostics['iterations']+=info['iterations']
                                diagnostics['max_violation']=max(diagnostics['max_violation'],float(info['violation']))
                                request_fraction=float(plan[0])
                                forecast_shortages+=info['forecast_shortage']>0
                                if case=='historical' and date=='2025-06-15' and size==.02 and hour==0:
                                    if strategy=='CVaR paths':
                                        for theta in [0.,.1,.25,.5,1.]:
                                            front_plan,meta=optimize_cvar(remaining,path_volumes,path_prices,
                                                order,sigma,tail_weight=theta,fee_bp=fee,impact_bp=impact)
                                            frontier.append(dict(symbol=symbol,weight=theta,
                                                expected_cost=meta['expected_cost'],cvar_cost=meta['cvar_cost'],
                                                inventory_risk=meta['inventory_risk'],
                                                progress=np.cumsum(front_plan).tolist()))
                            requested=min(request_fraction,remaining)*order/12
                            for bar in range(hour*12,(hour+1)*12):
                                volume=actual[bar,5]
                                fill=min(requested,.1*volume,remaining*order)
                                cap_hits+=requested>.1*volume+1e-9
                                price=actual[bar,7]/volume
                                charge=fill*price*(fee+impact*fill/volume)/10000
                                cash+=fill*price+charge;fees+=charge
                                remaining=max(0.,remaining-fill/order)
                                if date=='2025-06-15':
                                    trades.append(dict(symbol=symbol,date=date,case=case,size=size,strategy=strategy,
                                        bar=bar,requested=requested,filled=fill,remaining=remaining*order,
                                        price=price,fees=charge))
                            if date=='2025-06-15':
                                decisions.append(dict(symbol=symbol,date=date,case=case,size=size,
                                    strategy=strategy,hour=hour,remaining_before=before,
                                    requested_fraction=request_fraction,remaining_after=remaining,
                                    next_volume_prediction=next_prediction,**info))
                        total=cash+remaining*order*last
                        penalty=remaining*order*last*20/10000
                        daily.append(dict(symbol=symbol,date=date,case=case,size=size,strategy=strategy,
                            completion=1-remaining,
                            status='completed' if remaining<1e-6 else
                                'capacity_insufficient' if capacity<order else 'execution_shortfall',
                            capacity_feasible=bool(capacity>=order),
                            shortfall_bp=float(10000*(total/(order*arrival)-1)),
                            penalized_bp=float(10000*((total+penalty)/(order*arrival)-1)),
                            explicit_cost_bp=float(10000*fees/(order*arrival)),
                            forecast_shortage_hours=int(forecast_shortages),capacity_hits=cap_hits))
            print(symbol,date,'done',flush=True)
    summary=[]
    for symbol in ['BTCUSDT','ETHUSDT']:
        for size in [.02,.08]:
            for case in CASES:
                selected=[r for r in daily if r['symbol']==symbol and r['size']==size and r['case']==case]
                if not selected:continue
                base=np.array([r['penalized_bp'] for r in selected if r['strategy']=='Historical VWAP'])
                for strategy in STRATEGIES:
                    rows=[r for r in selected if r['strategy']==strategy]
                    costs=np.array([r['penalized_bp'] for r in rows])
                    feasible=[r for r in rows if r['capacity_feasible']]
                    summary.append(dict(symbol=symbol,size=size,case=case,strategy=strategy,days=len(rows),
                        mean_cost=float(costs.mean()),cvar90=empirical_cvar(costs),
                        completion=float(np.mean([r['completion'] for r in rows])),
                        completion_success=float(np.mean([r['status']=='completed' for r in rows])),
                        feasible_days=len(feasible),
                        feasible_success=float(np.mean([r['status']=='completed' for r in feasible])) if feasible else None,
                        paired_mean_difference=float((costs-base).mean()),
                        ci=bootstrap_pair(costs-base) if case=='historical' else None))
    def save(name,rows):
        if not rows:return
        fields=list(dict.fromkeys(key for row in rows for key in row))
        with (ROOT/'results'/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    save('daily.csv',daily);save('summary.csv',summary)
    save('example_decisions.csv',decisions);save('example_trades.csv',trades)
    (ROOT/'results/report.json').write_text(json.dumps(dict(summary=summary,frontier=frontier,
        decisions=decisions,trades=trades,manifest=manifests,diagnostics=diagnostics,
        smoke=args.smoke),allow_nan=False))
    print(diagnostics,flush=True)

if __name__=='__main__':main()
