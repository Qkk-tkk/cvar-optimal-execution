"""Causal hourly forecasting and convex receding-horizon execution."""
import hashlib
import io
import csv
from datetime import datetime, timezone
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize

PARTICIPATION = 0.10
IMPACT_BP = 10.0
FEE_BP = 1.0
RISK_WEIGHT = 0.002
TERMINAL_PENALTY_BP = 20.0
WINDOW = 20

def load_market(folder, symbol):
    arrays, manifest = [], []
    for path in sorted(folder.glob(symbol + '-*.zip')):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != path.with_suffix('.sha256').read_text().split()[0]:
            raise ValueError('SHA256 mismatch: ' + path.name)
        with ZipFile(path) as archive:
            raw = list(csv.reader(io.StringIO(archive.read(archive.namelist()[0]).decode())))
        rows = np.array([[float(x) for x in row[:8]] for row in raw])
        arrays.append(rows)
        manifest.append(dict(file=path.name, bars=len(rows), sha256=digest))
    rows = np.concatenate(arrays)
    if not np.all(np.diff(rows[:, 0]) == 300_000_000) or np.any(rows[:, 5] <= 0):
        raise ValueError('Invalid market timeline or volume')
    return rows.reshape(-1, 288, 8), manifest

def feature_matrix(hourly):
    """Features available before each hourly decision; no target-hour values."""
    days = len(hourly)
    log_volume = np.log(hourly)
    features = np.full((days, 24, 8), np.nan)
    for day in range(1, days):
        for hour in range(24):
            recent = log_volume[day, max(0, hour-3):hour]
            previous = log_volume[day, hour-1] if hour else log_volume[day-1, -1]
            features[day, hour] = [
                1.0, np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                np.sin(4*np.pi*hour/24), np.cos(4*np.pi*hour/24),
                previous, recent.mean() if hour else previous, log_volume[day-1, hour]]
    return features

def fit_forecasts(hourly):
    """Predictions are computed for every day with its own strictly earlier fit."""
    features = feature_matrix(hourly)
    forecasts = np.full_like(hourly, np.nan)
    for day in range(WINDOW, len(hourly)):
        x = features[day-WINDOW:day].reshape(-1, 8)
        y = np.log(hourly[day-WINDOW:day]).reshape(-1)
        valid = np.isfinite(x).all(axis=1)
        x, y = x[valid], y[valid]
        mean, scale = x.mean(axis=0), x.std(axis=0)
        mean[0], scale[0] = 0.0, 1.0
        scale = np.maximum(scale, 1e-8)
        z = (x-mean)/scale
        regularizer = 10*np.eye(8)
        regularizer[0, 0] = 0
        beta = np.linalg.solve(z.T@z+regularizer, z.T@y)
        smear = np.mean(np.exp(y-z@beta))
        forecasts[day] = np.exp(np.clip((features[day]-mean)/scale@beta, -20, 20))*smear
    return forecasts

def optimize_schedule(remaining, scenario_volumes, order, volatility_bp,
                      mandatory, risk_weight=RISK_WEIGHT, impact_bp=IMPACT_BP):
    """Convex QP in fractions of the original order, solved with analytic gradient."""
    volumes = np.maximum(np.atleast_2d(scenario_volumes), 1e-9)
    scenario_weights = np.ones(len(volumes))/len(volumes)
    inverse_volume = scenario_weights@(1/volumes)
    caps = PARTICIPATION*volumes.min(axis=0)/order
    target = min(remaining, float(caps.sum()))
    predicted_shortage = max(0.0, remaining-float(caps.sum()))
    n = len(caps)
    # L maps child orders into cumulative purchases. Remaining inventory is r-Lx.
    lower = np.tril(np.ones((n, n)))
    risk = risk_weight*volatility_bp**2
    hessian = 2*np.diag(impact_bp*order*inverse_volume) + 2*risk*(lower.T@lower)
    linear = np.full(n, FEE_BP)-2*risk*remaining*lower.sum(axis=0)
    if not mandatory:
        hessian += 2*TERMINAL_PENALTY_BP*np.ones((n, n))
        linear -= 2*TERMINAL_PENALTY_BP*remaining
    if remaining <= 1e-12:
        return np.zeros(n), predicted_shortage, 0
    if mandatory and caps.sum() <= remaining:
        return caps.copy(), predicted_shortage, 0
    # Normalize decisions by current inventory to avoid tiny equality constraints.
    bound = np.minimum(caps/remaining, 1.0)
    target_fraction = target/remaining
    scaled_hessian = hessian*remaining
    magnitude = max(1.0, float(np.max(np.abs(scaled_hessian))), float(np.max(np.abs(linear))))
    scaled_hessian /= magnitude
    scaled_linear = linear/magnitude
    objective = lambda y: 0.5*y@scaled_hessian@y+scaled_linear@y
    gradient = lambda y: scaled_hessian@y+scaled_linear
    y0 = target_fraction*bound/max(float(bound.sum()), 1e-12)
    constraints = [{'type': 'eq' if mandatory else 'ineq',
        'fun': (lambda y: y.sum()-target_fraction) if mandatory else (lambda y: 1-y.sum()),
        'jac': (lambda y: np.ones(n)) if mandatory else (lambda y: -np.ones(n))}]
    result = minimize(objective, y0, jac=gradient, bounds=list(zip(np.zeros(n), bound)),
                      constraints=constraints, method='SLSQP',
                      options={'ftol': 1e-11, 'maxiter': 200})
    x = np.clip(result.x, 0, bound)*remaining
    feasible = x.sum() <= remaining+1e-7 and (not mandatory or abs(x.sum()-target) < 1e-7)
    if not result.success or not feasible:
        raise RuntimeError('Optimization failed: ' + result.message)
    return x, predicted_shortage, int(result.nit)

def utc_date(raw_day):
    return datetime.fromtimestamp(raw_day[0, 0]/1e6, timezone.utc).date().isoformat()
