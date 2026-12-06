import numpy as np
import pandas as pd
from scipy.stats import norm

from .simulation import simulate_joint


def summarize(values, nominal=1):
    n = len(values)
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(n)
    halfwidth = 1.96 * se
    return dict(
        value=mean, se=se,
        ci_low=mean - halfwidth, ci_high=mean + halfwidth,
        halfwidth_nominal=halfwidth / nominal, n_paths=n,
    )


def validate_contract(N, lb, ub, start_date, end_date):
    if N < 0:
        raise ValueError('Некорректный номинал')
    if pd.Timestamp(end_date) <= pd.Timestamp(start_date):
        raise ValueError('Некорректные даты')
    if lb is not None and ub is not None and lb > ub:
        raise ValueError('Некорректные границы')


def price_range_accrual(
    N, lb, ub, start_date, end_date, *, market, n_paths=10000,
    steps_per_day=1, seed=123, batch_size=2000,
):
    """Цена и ошибка Монте-Карло; фиксинги ежедневные календарные."""
    validate_contract(N, lb, ub, start_date, end_date)
    if n_paths < 2:
        raise ValueError('Нужно хотя бы две траектории')
    rng = np.random.default_rng(seed)
    values, payoffs, bonds = [], [], []
    lower = -np.inf if lb is None else lb
    upper = np.inf if ub is None else ub
    for begin in range(0, n_paths, batch_size):
        out = simulate_joint(
            market, start_date, end_date, min(batch_size, n_paths - begin),
            steps_per_day, rng=rng,
        )
        S = out['paths'][1:, :, 2]
        inside = (S >= lower) & (S <= upper)
        payoff = N * inside.mean(axis=0)
        values.append(payoff * out['discount'])
        payoffs.append(payoff)
        bonds.append(out['discount'])
    values = np.concatenate(values)
    payoffs, bonds = np.concatenate(payoffs), np.concatenate(bonds)
    result = summarize(values, N if N else 1)
    result.update(
        expected_payoff=payoffs.mean(), bond_price=bonds.mean(),
        samples=values,
    )
    return result


def gbm_benchmark(
    N, lb, ub, start_date, end_date, *, s0, rub_rate, usd_rate, sigma,
):
    validate_contract(N, lb, ub, start_date, end_date)
    n = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
    t = np.arange(1, n + 1) / 365
    mean = np.log(s0) + (rub_rate - usd_rate - 0.5 * sigma**2) * t
    if sigma == 0:
        S = np.exp(mean)
        probability = (
            (S >= (-np.inf if lb is None else lb))
            & (S <= (np.inf if ub is None else ub))
        )
    else:
        lower = (
            np.full(n, -np.inf) if lb is None or lb <= 0
            else (np.log(lb) - mean) / (sigma * np.sqrt(t))
        )
        upper = (
            np.full(n, np.inf) if ub is None
            else np.full(n, -np.inf) if ub <= 0
            else (np.log(ub) - mean) / (sigma * np.sqrt(t))
        )
        probability = norm.cdf(upper) - norm.cdf(lower)
    expected = N * probability.mean()
    return expected * np.exp(-rub_rate * n / 365)


def cir_bond(r0, T, k, theta, sigma):
    if sigma == 0:
        integral = (
            theta * T + (r0 - theta) * (-np.expm1(-k * T)) / k
            if k > 0 else r0 * T
        )
        return np.exp(-integral)
    gamma = np.sqrt(k * k + 2 * sigma * sigma)
    e = np.exp(gamma * T) - 1
    denominator = (gamma + k) * e + 2 * gamma
    B = 2 * e / denominator
    log_a = 2 * k * theta / sigma**2 * (
        np.log(2 * gamma) + (k + gamma) * T / 2 - np.log(denominator)
    )
    return np.exp(log_a - B * r0)
