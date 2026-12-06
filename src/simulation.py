import time

import numpy as np
import pandas as pd


def validate_market(market):
    corr = np.asarray(market['corr'], dtype=float)
    if (
        corr.shape != (3, 3)
        or not np.allclose(corr, corr.T)
        or not np.allclose(np.diag(corr), 1)
    ):
        raise ValueError('Неверная корреляционная матрица')
    if market['s0'] <= 0:
        raise ValueError('Начальный валютный курс должен быть положительным')
    return np.linalg.cholesky(corr)


def advance(rub, usd, log_s, rub_integral, usd_integral, dw, dt, market):
    cir = market.get('model', 'cir') == 'cir'
    # Полное усечение для CIR.
    r = np.maximum(rub, 0) if cir else rub
    usd_rate = np.maximum(usd, 0) if cir else usd
    # Логарифм валютного курса.
    sigma = market['sigma_fx']
    log_s = log_s + (r - usd_rate - 0.5 * sigma**2) * dt + sigma * dw[:, 2]
    # Интегралы ставок для дисконтирования и проверки мартингала.
    rub_integral = rub_integral + r * dt
    usd_integral = usd_integral + usd_rate * dt
    rub_parameters, usd_parameters = market['rub'], market['usd']
    rub = (
        rub + rub_parameters['k'] * (rub_parameters['theta'] - r) * dt
        + rub_parameters['sigma'] * (np.sqrt(r) if cir else 1) * dw[:, 0]
    )
    usd = (
        usd + usd_parameters['k'] * (usd_parameters['theta'] - usd_rate) * dt
        + usd_parameters['sigma']
        * (np.sqrt(usd_rate) if cir else 1) * dw[:, 1]
    )
    return rub, usd, log_s, rub_integral, usd_integral


def simulate_joint(
    market, start_date, end_date, n_paths=1000, steps_per_day=1,
    seed=123, rng=None,
):
    """Совместные траектории ставок и курса с ежедневным сохранением."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start != pd.Timestamp(market['date']) or end <= start:
        raise ValueError(
            'Нужны состояние рынка на дату начала '
            'и более поздняя дата окончания'
        )
    if n_paths < 1 or steps_per_day < 1:
        raise ValueError(
            'Число траекторий и шагов в дне должно быть положительным'
        )
    L = validate_market(market)
    rng = np.random.default_rng(seed) if rng is None else rng
    days = (end - start).days
    r = np.full(n_paths, market['rub0'])
    usd = np.full(n_paths, market['usd0'])
    log_s = np.full(n_paths, np.log(market['s0']))
    rub_integral, usd_integral = np.zeros(n_paths), np.zeros(n_paths)
    paths = np.empty((days + 1, n_paths, 3))
    paths[0] = np.column_stack([r, usd, np.exp(log_s)])
    dt = 1 / (365 * steps_per_day)
    for day in range(days):
        for _ in range(steps_per_day):
            dw = (rng.standard_normal((n_paths, 3)) @ L.T) * np.sqrt(dt)
            r, usd, log_s, rub_integral, usd_integral = advance(
                r, usd, log_s, rub_integral, usd_integral, dw, dt, market
            )
        rates = (
            [np.maximum(r, 0), np.maximum(usd, 0)]
            if market.get('model', 'cir') == 'cir' else [r, usd]
        )
        paths[day + 1] = np.column_stack(rates + [np.exp(log_s)])
    return dict(
        paths=paths, dates=pd.date_range(start, end),
        discount=np.exp(-rub_integral),
        martingale=np.exp(log_s + usd_integral - rub_integral),
    )


def coupled_payoffs(
    market, end_date, contracts, n_paths=10000, grids=(1, 2, 4, 8),
    seed=42, batch_size=1000,
):
    """Выплаты на вложенных сетках: грубые приращения равны суммам тонких."""
    if any(max(grids) % grid for grid in grids):
        raise ValueError('Грубые сетки должны быть вложены в тонкую')
    L = validate_market(market)
    days = (pd.Timestamp(end_date) - pd.Timestamp(market['date'])).days
    finest = max(grids)
    rng = np.random.default_rng(seed)
    result = {grid: np.empty((n_paths, len(contracts))) for grid in grids}
    nominal = np.array([contract['N'] for contract in contracts])
    lower = np.array([
        -np.inf if contract['lb'] is None else contract['lb']
        for contract in contracts
    ])
    upper = np.array([
        np.inf if contract['ub'] is None else contract['ub']
        for contract in contracts
    ])
    checkpoints, started = [], time.perf_counter()
    for begin in range(0, n_paths, batch_size):
        size = min(batch_size, n_paths - begin)
        states, counts = {}, {}
        for grid in grids:
            states[grid] = (
                np.full(size, market['rub0']), np.full(size, market['usd0']),
                np.full(size, np.log(market['s0'])),
                np.zeros(size), np.zeros(size),
            )
            counts[grid] = np.zeros((size, len(contracts)))
        for _ in range(days):
            fine = (
                rng.standard_normal((finest, size, 3)) @ L.T
            ) / np.sqrt(365 * finest)
            for grid in grids:
                block = finest // grid
                for step in range(grid):
                    dw = fine[step * block : (step + 1) * block].sum(axis=0)
                    states[grid] = advance(
                        *states[grid], dw, 1 / (365 * grid), market
                    )
                spot = np.exp(states[grid][2])[:, None]
                counts[grid] += (spot >= lower) & (spot <= upper)
        for grid in grids:
            payoff = counts[grid] / days * nominal
            result[grid][begin : begin + size] = (
                payoff * np.exp(-states[grid][3][:, None])
            )
        checkpoints.append((begin + size, time.perf_counter() - started))
    return dict(discounted=result, checkpoints=checkpoints)
