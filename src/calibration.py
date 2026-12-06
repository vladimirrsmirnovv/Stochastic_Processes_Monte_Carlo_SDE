import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import ncx2

from .data_loader import END, START

WINDOWS = {'1 год': 1, '2 года': 2, '3 года': 3, 'Полная история': None}


def window(series, label, end=END):
    """При короткой истории используем все доступные наблюдения до end."""
    end = pd.Timestamp(end)
    years = WINDOWS[label]
    start = (
        pd.Timestamp(START) if years is None
        else max(pd.Timestamp(START), end - pd.DateOffset(years=years))
    )
    return series.loc[(series.index >= start) & (series.index <= end)]


def intervals(series):
    values = series.to_numpy()
    dt = (
        np.diff(series.index.values)
        .astype('timedelta64[D]').astype(float) / 365
    )
    return values[:-1], values[1:], dt


def cir_transition(x, dt, k, theta, sigma):
    decay = np.exp(-k * dt)
    scale = sigma**2 * (-np.expm1(-k * dt)) / (4 * k)
    degrees = 4 * k * theta / sigma**2
    return scale, degrees, x * decay / scale


def cir_logpdf(y, x, dt, k, theta, sigma):
    scale, degrees, noncentrality = cir_transition(x, dt, k, theta, sigma)
    return ncx2.logpdf(y / scale, degrees, noncentrality) - np.log(scale)


def cir_moments(x, dt, k, theta, sigma):
    decay = np.exp(-k * np.asarray(dt))
    mean = theta + (x - theta) * decay
    variance = (
        x * sigma**2 * decay * (1 - decay) / k
        + theta * sigma**2 * (1 - decay)**2 / (2 * k)
    )
    return mean, variance


def cir_wls(series):
    x, y, dt = intervals(series)
    if np.any(x <= 0):
        raise ValueError('WLS требует положительных ставок')
    design = np.column_stack([np.sqrt(dt / x), np.sqrt(x * dt)])
    target = (y - x) / np.sqrt(x * dt)
    alpha, beta = np.linalg.lstsq(design, target, rcond=None)[0]
    k = -beta
    theta = -alpha / beta if beta != 0 else np.nan

    # Используем прямой WLS только при допустимых оценках параметров.
    if k <= 0 or not 1e-6 <= theta <= 1:
        raise ValueError('WLS дал недопустимые параметры CIR')
    residual = target - k * theta * design[:, 0] + k * design[:, 1]
    sigma = np.sqrt(np.dot(residual, residual) / (len(target) - 2))
    return dict(k=k, theta=theta, sigma=sigma)


def cir_mle(series):
    x, y, dt = intervals(series)
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError('MLE требует положительных ставок')
    wls = cir_wls(series)
    bounds = np.log([[1e-4, 2000], [1e-6, 1], [1e-5, 2]])

    def loss(z):
        likelihood = cir_logpdf(y, x, dt, *np.exp(z))
        return -likelihood.mean() if np.isfinite(likelihood).all() else 1e10

    starts = [
        [wls['k'], wls['theta'], max(wls['sigma'], 1e-5)],
        [1, x.mean(), max(wls['sigma'], 0.001)],
        [20, x.mean(), max(wls['sigma'], 0.001)],
    ]
    results = []
    for start in starts:
        z0 = np.clip(np.log(start), bounds[:, 0], bounds[:, 1])
        result = minimize(
            loss, z0,
            bounds=bounds, method='L-BFGS-B',
            options={'maxiter': 450, 'ftol': 1e-10},
        )
        if result.success and np.isfinite(result.fun) and result.fun < 1e9:
            results.append(result)
    if not results:
        raise RuntimeError('Не удалось оценить CIR методом MLE')
    best = min(results, key=lambda result: result.fun)
    k, theta, sigma = np.exp(best.x)
    return dict(k=k, theta=theta, sigma=sigma)


def fx_fit(series):
    x, y, dt = intervals(series)
    returns = np.log(y / x)
    drift = returns.sum() / dt.sum()
    sigma = np.sqrt(np.mean((returns - drift * dt)**2 / dt))
    return dict(b=drift, sigma=sigma)


def joint_residuals(frame, rub, usd, fx):
    dt = (
        np.diff(frame.index.values)
        .astype('timedelta64[D]').astype(float) / 365
    )
    residuals = {}
    for column, parameters in [('RUB', rub), ('USD', usd)]:
        rate = frame[column].to_numpy()
        drift = parameters['k'] * (parameters['theta'] - rate[:-1]) * dt
        residuals[column] = (np.diff(rate) - drift) / (
            parameters['sigma'] * np.sqrt(rate[:-1] * dt)
        )
    residuals['FX'] = (np.diff(np.log(frame.FX)) - fx['b'] * dt) / (
        fx['sigma'] * np.sqrt(dt)
    )
    return pd.DataFrame(residuals, index=frame.index[1:])


def vasicek_fit(series):
    x, y, dt = intervals(series)

    # При заданной скорости возврата находим уровень и дисперсию напрямую.
    def profile(log_speed, parameters=False):
        speed = np.exp(log_speed)
        decay = np.exp(-speed * dt)
        variance_factor = -np.expm1(-2 * speed * dt) / (2 * speed)
        weight = -np.expm1(-speed * dt)
        target = y - decay * x
        level = np.sum(weight * target / variance_factor) / np.sum(
            weight**2 / variance_factor
        )
        sigma2 = np.mean((target - level * weight)**2 / variance_factor)
        variance = max(sigma2, 1e-20) * variance_factor
        loss = 0.5 * np.mean(
            np.log(2 * np.pi * variance)
            + (target - level * weight)**2 / variance
        )
        return (speed, level, np.sqrt(sigma2)) if parameters else loss

    # По сетке выбираем три начальных интервала и уточняем минимумы.
    grid = np.linspace(np.log(1e-4), np.log(2000), 65)
    candidates = np.argsort([profile(z) for z in grid])[:3]
    results = [
        minimize_scalar(
            profile,
            bounds=(grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]),
            method='bounded', options={'xatol': 1e-10},
        )
        for i in candidates
    ]
    valid = [result for result in results if result.success]
    if not valid:
        raise RuntimeError('Не удалось оценить Vasicek')
    best = min(valid, key=lambda result: result.fun)
    speed, level, sigma = profile(best.x, parameters=True)
    return dict(k=speed, theta=level, sigma=sigma)
