"""Correlated historical scenario paths and convex CVaR execution."""
import numpy as np
from scipy.optimize import minimize

ALPHA = 0.90
PARTICIPATION = 0.10
TAIL_WEIGHT = 0.25
RISK_WEIGHT = 0.002
FEE_BP = 1.0
IMPACT_BP = 10.0
REMAINDER_BP = 20.0

def fit_predictor(hourly, day):
    """Fit only the 20 completed trading days preceding the current UTC day."""
    from base_model import feature_matrix
    features = feature_matrix(hourly[:day])
    train = features[day-20:day].reshape(-1, 8)
    target = np.log(hourly[day-20:day]).reshape(-1)
    valid = np.isfinite(train).all(axis=1)
    train, target = train[valid], target[valid]
    mean, scale = train.mean(axis=0), train.std(axis=0)
    mean[0], scale[0] = 0, 1
    scale = np.maximum(scale, 1e-8)
    z = (train-mean)/scale
    penalty = np.eye(8)*10
    penalty[0, 0] = 0
    beta = np.linalg.solve(z.T@z+penalty, z.T@target)
    smear = np.exp(target-z@beta).mean()
    return mean, scale, beta, smear

def predict_next(predictor, observed, yesterday, hour):
    """The current hour's volume must not be present in observed."""
    mean, scale, beta, smear = predictor
    previous = np.log(observed[-1] if len(observed) else yesterday[-1])
    recent = np.log(observed[-3:]).mean() if len(observed) else previous
    x = np.array([1, np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
        np.sin(4*np.pi*hour/24), np.cos(4*np.pi*hour/24),
        previous, recent, np.log(yesterday[hour])])
    return float(np.exp(np.clip(((x-mean)/scale)@beta, -20, 20))*smear)

def make_paths(seasonal, next_prediction, historical_ratios, historical_returns, hour):
    """Each scenario retains a whole historical day's liquidity and price shocks."""
    scale = np.clip(next_prediction/seasonal[hour], .1, 10)
    baseline = seasonal[hour:]*np.exp(np.log(scale)*np.exp(-np.arange(24-hour)/4))
    volumes = baseline[None, :]*historical_ratios[:, hour:]
    # Column centering removes the sample's average directional return assumption.
    centered = historical_returns-historical_returns.mean(axis=0, keepdims=True)
    price_offsets = 10000*np.expm1(np.cumsum(centered[:, hour:], axis=1))
    return np.maximum(volumes, 1e-9), price_offsets

def empirical_cvar(costs, alpha=ALPHA):
    """Rockafellar-Uryasev finite-sample representation, including fractional tail."""
    values = np.asarray(costs)
    candidates = np.unique(values)
    objectives = [t+np.maximum(values-t, 0).mean()/(1-alpha) for t in candidates]
    return float(min(objectives))

def components(y, volumes, prices, order_remaining, remaining,
               volatility_bp, fee_bp=FEE_BP, impact_bp=IMPACT_BP):
    """Scenario losses in bp per unit of current inventory; analytic derivatives."""
    n = volumes.shape[1]
    total = y.sum()
    residue = 1-total
    coefficients = impact_bp*order_remaining/volumes
    losses = (coefficients@(y*y) + prices@y + fee_bp*total
              + prices[:, -1]*residue + REMAINDER_BP*residue**2)
    gradients = (2*coefficients*y[None, :] + prices + fee_bp
                 - prices[:, -1, None]-2*REMAINDER_BP*residue)
    inventory = 1-np.cumsum(y)
    risk = RISK_WEIGHT*remaining*volatility_bp**2*np.sum(inventory**2)
    risk_gradient = -2*RISK_WEIGHT*remaining*volatility_bp**2*np.cumsum(inventory[::-1])[::-1]
    return losses, gradients, float(risk), risk_gradient

def optimize_cvar(remaining, volumes, prices, order, volatility_bp, tail_weight=TAIL_WEIGHT,
                  fee_bp=FEE_BP, impact_bp=IMPACT_BP):
    """One nonanticipative remaining-day schedule shared by all scenario paths."""
    scenarios, n = volumes.shape
    if remaining <= 1e-9:
        return np.zeros(n), dict(iterations=0, violation=0., forecast_shortage=0.)
    order_remaining = order*remaining
    caps = np.minimum(PARTICIPATION*np.quantile(volumes, .1, axis=0)/order_remaining, 1)
    target = min(1.0, float(caps.sum()))
    shortage = max(0., 1-float(caps.sum()))
    if target <= 1e-12:
        return np.zeros(n), dict(iterations=0, violation=0., forecast_shortage=shortage)
    y0 = target*caps/caps.sum()
    loss0, _, risk0, _ = components(y0, volumes, prices, order_remaining,
                                   remaining, volatility_bp, fee_bp, impact_bp)
    numerical_scale = max(10.0, float(np.max(np.abs(loss0))), abs(risk0))

    def parts(y):
        return components(y, volumes, prices, order_remaining, remaining,
                          volatility_bp, fee_bp, impact_bp)
    if tail_weight:
        threshold = float(np.quantile(loss0, ALPHA))
        initial = np.r_[y0, threshold, np.maximum(loss0-threshold, 0)+1e-8]
        def objective(z):
            losses, _, risk, _ = parts(z[:n])
            return (losses.mean()+risk+tail_weight*(z[n]+z[n+1:].mean()/(1-ALPHA)))/numerical_scale
        def jacobian(z):
            _, gradients, _, risk_grad = parts(z[:n])
            return np.r_[gradients.mean(axis=0)+risk_grad, tail_weight,
                np.full(scenarios, tail_weight/(scenarios*(1-ALPHA)))]/numerical_scale
        def epigraph(z):
            return (z[n]+z[n+1:]-parts(z[:n])[0])/numerical_scale
        def epigraph_jac(z):
            gradients = parts(z[:n])[1]
            return np.c_[-gradients, np.ones(scenarios), np.eye(scenarios)]/numerical_scale
        constraints = [
            {'type':'eq', 'fun':lambda z:z[:n].sum()-target,
             'jac':lambda z:np.r_[np.ones(n), np.zeros(scenarios+1)]},
            {'type':'ineq','fun':epigraph,'jac':epigraph_jac}]
        bounds = list(zip(np.zeros(n), caps))+[(None, None)]+[(0, None)]*scenarios
    else:
        initial = y0
        def objective(z):
            losses, _, risk, _ = parts(z)
            return (losses.mean()+risk)/numerical_scale
        def jacobian(z):
            _, gradients, _, risk_grad = parts(z)
            return (gradients.mean(axis=0)+risk_grad)/numerical_scale
        constraints = [{'type':'eq','fun':lambda z:z.sum()-target,'jac':lambda z:np.ones(n)}]
        bounds = list(zip(np.zeros(n), caps))
    result = minimize(objective, initial, jac=jacobian, bounds=bounds,
                      constraints=constraints, method='SLSQP',
                      options={'ftol':1e-9,'maxiter':250})
    y = result.x[:n]
    violation = max(abs(y.sum()-target), float(np.max(np.maximum(y-caps, 0))),
                    float(np.max(np.maximum(-y, 0))))
    if tail_weight:
        violation = max(violation, float(np.max(np.maximum(-epigraph(result.x), 0))))
    if not result.success or violation > 1e-5:
        raise RuntimeError('CVaR optimization failed: '+result.message+
                           ' violation='+str(violation))
    losses, _, risk, _ = parts(y)
    return np.clip(y, 0, caps)*remaining, dict(iterations=int(result.nit), violation=violation,
        forecast_shortage=shortage, expected_cost=float(losses.mean()),
        cvar_cost=empirical_cvar(losses), inventory_risk=risk)
