"""Проверки распределений, совместной схемы и календаря фиксингов."""

import unittest

import numpy as np

from src.calibration import cir_moments
from src.simulation import coupled_payoffs, simulate_joint, validate_market
from test_pricing import fixed_market


class SimulationTests(unittest.TestCase):
    def test_correlated_gaussians(self):
        corr = np.array(fixed_market()['corr'])
        z = (
            np.random.default_rng(5).standard_normal((300000, 3))
            @ np.linalg.cholesky(corr).T
        )
        np.testing.assert_allclose(
            np.corrcoef(z, rowvar=False), corr, atol=0.008
        )

    def test_positive_fx_and_reproducibility(self):
        market = fixed_market()
        market['rub'].update(k=2.0, theta=0.04, sigma=0.3)
        first = simulate_joint(
            market, market['date'], '2022-01-10', 400, 2, 123
        )
        second = simulate_joint(
            market, market['date'], '2022-01-10', 400, 2, 123
        )
        self.assertTrue((first['paths'][:, :, 2] > 0).all())
        self.assertTrue((first['paths'][:, :, :2] >= 0).all())
        np.testing.assert_array_equal(first['paths'], second['paths'])
        self.assertEqual(len(first['dates']) - 1, 31)

    def test_invalid_correlation(self):
        market = fixed_market()
        market['corr'][0][1] = 0.9
        with self.assertRaises(ValueError):
            validate_market(market)

    def test_moments_and_martingale(self):
        market = fixed_market()
        market['rub'].update(k=2.0, theta=0.05, sigma=0.1)
        out = simulate_joint(
            market, market['date'], '2022-12-10', 18000, 4, 311
        )
        values = out['paths'][-1, :, 0]
        mean, variance = cir_moments(market['rub0'], 1, **market['rub'])
        self.assertLess(
            abs(values.mean() - mean),
            4 * values.std(ddof=1) / np.sqrt(len(values)) + 1e-5,
        )
        self.assertLess(
            abs(values.var(ddof=1) - variance),
            5 * np.std((values - mean)**2) / np.sqrt(len(values)),
        )
        martingale = out['martingale']
        self.assertLess(
            abs(martingale.mean() - market['s0']),
            4 * martingale.std(ddof=1) / np.sqrt(len(martingale)),
        )

    def test_nested_brownian_sums(self):
        # При постоянных ставках логарифмическая схема точна на любой сетке.
        # Ежедневные фиксинги на вложенных сетках совпадают.
        market = fixed_market()
        contracts = [dict(N=1.0, lb=70.0, ub=80.0)]
        out = coupled_payoffs(
            market, '2022-03-10', contracts, 2000, (1, 2, 4, 8), seed=71
        )
        for grid in [1, 2, 4]:
            np.testing.assert_allclose(
                out['discounted'][grid], out['discounted'][8], atol=1e-12
            )


if __name__ == '__main__':
    unittest.main()
