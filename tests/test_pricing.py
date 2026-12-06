"""Предельные случаи, инварианты и независимый аналитический ориентир."""

import unittest

import numpy as np

from src.pricing import cir_bond, gbm_benchmark, price_range_accrual


def fixed_market():
    return dict(
        date='2021-12-10', rub0=0.07, usd0=0.01, s0=73.6,
        rub=dict(k=0.0, theta=0.07, sigma=0.0),
        usd=dict(k=0.0, theta=0.01, sigma=0.0), sigma_fx=0.13,
        corr=[[1, 0.1, -0.2], [0.1, 1, 0.05], [-0.2, 0.05, 1]], model='cir',
    )


class PricingTests(unittest.TestCase):
    def price(self, lb, ub, N=100000, **kwargs):
        return price_range_accrual(
            N, lb, ub, '2021-12-10', '2022-12-10', market=fixed_market(),
            n_paths=8000, seed=91, **kwargs,
        )

    def test_no_bounds(self):
        price = self.price(None, None)
        self.assertAlmostEqual(price['expected_payoff'], 100000)
        self.assertAlmostEqual(
            price['value'], 100000 * np.exp(-0.07), places=7
        )
        self.assertAlmostEqual(price['value'], 100000 * price['bond_price'])

    def test_impossible_range(self):
        price = self.price(-2, -1)
        self.assertEqual(price['value'], 0)
        self.assertEqual(price['se'], 0)

    def test_monotonicity_and_scaling(self):
        narrow = self.price(72, 75)
        wide = self.price(70, 80)
        self.assertTrue(np.all(wide['samples'] >= narrow['samples']))
        doubled = self.price(72, 75, N=200000)
        np.testing.assert_allclose(doubled['samples'], 2 * narrow['samples'])

    def test_one_sided_partition(self):
        lower = self.price(75, None)
        upper = self.price(None, 75)
        total = self.price(None, None)
        np.testing.assert_allclose(
            lower['samples'] + upper['samples'], total['samples'], atol=1e-8
        )

    def test_seed(self):
        np.testing.assert_array_equal(
            self.price(70, 80)['samples'], self.price(70, 80)['samples']
        )

    def test_invalid_inputs(self):
        for kwargs in [
            dict(N=-1, lb=70, ub=80, start_date='2021-12-10',
                 end_date='2022-12-10'),
            dict(N=1, lb=80, ub=70, start_date='2021-12-10',
                 end_date='2022-12-10'),
            dict(N=1, lb=70, ub=80, start_date='2021-12-10',
                 end_date='2021-12-09'),
            dict(N=1, lb=70, ub=80, start_date='2021-12-11',
                 end_date='2022-12-10'),
        ]:
            with self.assertRaises(ValueError):
                price_range_accrual(**kwargs, market=fixed_market())

    def test_gbm_analytic(self):
        price = self.price(70, 80)
        exact = gbm_benchmark(
            100000, 70, 80, '2021-12-10', '2022-12-10', s0=73.6,
            rub_rate=0.07, usd_rate=0.01, sigma=0.13,
        )
        self.assertLess(abs(price['value'] - exact), 4 * price['se'])

    def test_stochastic_bond(self):
        market = fixed_market()
        market['rub'].update(k=1.5, theta=0.06, sigma=0.1)
        price = price_range_accrual(
            1, None, None, '2021-12-10', '2022-12-10', market=market,
            n_paths=16000, steps_per_day=2, seed=92,
        )
        analytic = cir_bond(market['rub0'], 1, **market['rub'])
        self.assertLess(abs(price['value'] - analytic), 4 * price['se'] + 1e-5)


if __name__ == '__main__':
    unittest.main()
