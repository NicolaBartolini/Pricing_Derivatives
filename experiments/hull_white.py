# -*- coding: utf-8 -*-
"""
One-factor Hull-White model (constant mean reversion and volatility)

    dr(t) = [theta(t) - kappa * r(t)] dt + sigma * dW(t)

written as r(t) = x(t) + alpha(t), with dx = -kappa * x dt + sigma dW.
theta(t) is never needed explicitly: the fit to the market curve is in alpha(t).

All times are year fractions from the reference date of the term structure.
"""

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# ADJUST to the name of the module that contains your abstract class
from additive_process import additive_process
from market.TermStructure.TermStructure import TermStructure


class HullWhite(additive_process):

    def __init__(self, kappa: float, sigma: float, term_structure: TermStructure):

        if kappa <= 0 or sigma <= 0:
            raise ValueError("kappa and sigma must be positive.")

        self.kappa = kappa
        self.sigma = sigma
        self.term_structure = term_structure

        # Snapshot of the curve nodes. TermStructure.GetFactor appends to its own
        # list, so it is not called during pricing or simulation.
        nodes = term_structure.GetRates()
        nodes = nodes[np.argsort(nodes[:, 0])]
        nodes = nodes[nodes[:, 0] > 0]
        tenors, idx = np.unique(nodes[:, 0], return_index=True)

        if len(tenors) < 2:
            raise ValueError("The term structure needs at least two maturities.")

        self._tenors = tenors
        self._rates = nodes[idx, 1]
        self._slopes = np.diff(self._rates) / np.diff(tenors)

    # ------------------------------------------------------------------ curve

    def year_fraction(self, date) -> float:
        """Convert a datetime into the time variable used by the model."""
        t0 = self.term_structure.discount_factors[0].t
        return self.term_structure.convention.year_fraction(t0, date)

    def _zero_rate_and_slope(self, t):
        # linear in the zero rate, with linear extrapolation (as TermStructure)
        t = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(self._tenors, t, side="right") - 1,
                    0, len(self._slopes) - 1)
        slope = self._slopes[i]
        return self._rates[i] + slope * (t - self._tenors[i]), slope

    def market_discount(self, T):
        """P^M(0, T)"""
        r, _ = self._zero_rate_and_slope(T)
        return np.exp(-r * np.asarray(T, dtype=float))

    def market_forward(self, t):
        """f^M(0, t) = -d ln P^M(0, t) / dt"""
        r, slope = self._zero_rate_and_slope(t)
        return r + np.asarray(t, dtype=float) * slope

    def alpha(self, t):
        t = np.asarray(t, dtype=float)
        decay = -np.expm1(-self.kappa * t)
        return self.market_forward(t) + 0.5 * (self.sigma / self.kappa * decay)**2

    # ------------------------------------------------------- additive_process

    def simulate(self, X0: Optional[Sequence[float]], T: float, n_steps: int,
                 n=10) -> np.ndarray:
        """
        Exact simulation of the short rate under the risk-neutral measure.

        X0 : [r(0)]. Pass None to use f^M(0,0), which is the value that
             reproduces the market curve.

        Returns an array of shape (n_steps + 1, 2**n).
        """

        if T < 0 or n_steps <= 0 or n < 0:
            raise ValueError("Need T >= 0, n_steps > 0 and n >= 0.")

        N = 1 << n
        dt = T / n_steps
        times = np.linspace(0.0, T, n_steps + 1)

        x0 = 0.0 if X0 is None else X0[0] - self.alpha(0.0)
        decay = np.exp(-self.kappa * dt)
        std = self.sigma * np.sqrt(-np.expm1(-2.0 * self.kappa * dt)
                                   / (2.0 * self.kappa))

        x = np.empty((n_steps + 1, N))
        x[0] = x0

        for i in range(1, n_steps + 1):

            if N > 1:
                eps = np.random.standard_normal(N // 2)
                eps = np.hstack((eps, -eps))  # antithetic variates
            else:
                eps = np.random.standard_normal(1)

            x[i] = decay * x[i - 1] + std * eps

        return x + self.alpha(times)[:, None]

    def _B(self, T, t):
        # B of formula (3.39), positive
        return -np.expm1(-self.kappa * (np.asarray(T) - t)) / self.kappa

    def affine_coefficient(self, T: float, t: float) -> dict:
        """
        A and B such that

            P(t,T) = E[exp(-int_t^T r_u du) | F_t] = exp(A + B * r_t)

        Note that A is the logarithm of A(t,T) in (3.39) and B is negative.
        """

        if np.any(np.asarray(T) < t):
            raise ValueError("T must be greater than or equal to t.")

        B = self._B(T, t)

        A = (np.log(self.market_discount(T) / self.market_discount(t))
             + B * self.market_forward(t)
             - self.sigma**2 / (4.0 * self.kappa)
             * (-np.expm1(-2.0 * self.kappa * t)) * B**2)

        return {"A": A, "B": -B}

    # ---------------------------------------------------------------- pricing

    def _short_rate(self, t, r_t):
        if r_t is not None:
            return r_t
        if t != 0:
            raise ValueError("r_t is required when t > 0.")
        return self.market_forward(0.0)

    def bond_price(self, T, t: float = 0.0, r_t=None):
        """P(t,T)"""
        coeff = self.affine_coefficient(T, t)
        return np.exp(coeff["A"] + coeff["B"] * self._short_rate(t, r_t))

    def _bond_option(self, omega, T, S, strike, t, r_t):
        # omega = +1 call, -1 put
        if not t <= T <= np.min(S):
            raise ValueError("Need t <= T <= S.")

        P_T = self.bond_price(T, t, r_t)
        P_S = self.bond_price(S, t, r_t)

        sigma_p = (self.sigma * self._B(S, T)
                   * np.sqrt(-np.expm1(-2.0 * self.kappa * (T - t))
                             / (2.0 * self.kappa)))

        if np.all(sigma_p == 0):  # option at expiry, or S == T
            return np.maximum(omega * (P_S - strike * P_T), 0.0)

        h = np.log(P_S / (P_T * strike)) / sigma_p + 0.5 * sigma_p

        return omega * (P_S * norm.cdf(omega * h)
                        - strike * P_T * norm.cdf(omega * (h - sigma_p)))

    def zbc(self, T, S, strike, t: float = 0.0, r_t=None):
        """European call, maturity T, on a zero coupon bond maturing at S (3.40)"""
        return self._bond_option(1, T, S, strike, t, r_t)

    def zbp(self, T, S, strike, t: float = 0.0, r_t=None):
        """European put (3.41)"""
        return self._bond_option(-1, T, S, strike, t, r_t)

    def _cap_floor(self, omega, times, strike, nominal, taus, t, r_t):
        times = np.asarray(times, dtype=float)
        taus = np.diff(times) if taus is None else np.asarray(taus, dtype=float)

        total = 0.0
        for reset, pay, tau in zip(times[:-1], times[1:], taus):
            gross = 1.0 + strike * tau
            total += gross * self._bond_option(omega, reset, pay, 1.0 / gross,
                                               t, r_t)
        return nominal * total

    def cap(self, times, strike, nominal=1.0, taus=None, t: float = 0.0, r_t=None):
        """times = [t_0, ..., t_n]: first reset followed by the payment times."""
        return self._cap_floor(-1, times, strike, nominal, taus, t, r_t)

    def floor(self, times, strike, nominal=1.0, taus=None, t: float = 0.0, r_t=None):
        return self._cap_floor(1, times, strike, nominal, taus, t, r_t)

    def _swaption(self, omega, T, pay_times, strike, nominal, taus, t, r_t):
        pay_times = np.asarray(pay_times, dtype=float)

        if pay_times[0] <= T or strike <= 0:
            raise ValueError("Need pay_times > T and a positive strike.")

        if taus is None:
            taus = np.diff(np.concatenate(([T], pay_times)))

        c = strike * np.asarray(taus, dtype=float)
        c[-1] += 1.0

        # Jamshidian: find r* such that the coupon bond is worth par at T
        def excess(r):
            return np.sum(c * self.bond_price(pay_times, T, r)) - 1.0

        r_star = brentq(excess, -1.0, 1.0)
        strikes = self.bond_price(pay_times, T, r_star)

        options = self._bond_option(omega, T, pay_times, strikes, t, r_t)

        return nominal * np.sum(c * options)

    def payer_swaption(self, T, pay_times, strike, nominal=1.0, taus=None,
                       t: float = 0.0, r_t=None):
        return self._swaption(-1, T, pay_times, strike, nominal, taus, t, r_t)

    def receiver_swaption(self, T, pay_times, strike, nominal=1.0, taus=None,
                          t: float = 0.0, r_t=None):
        return self._swaption(1, T, pay_times, strike, nominal, taus, t, r_t)
