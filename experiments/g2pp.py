# -*- coding: utf-8 -*-
"""
Two-factor Hull-White model in the G2++ form (Brigo-Mercurio, chapter 4)

    r(t) = x(t) + y(t) + phi(t)
    dx = -a x dt + sigma dW1        x(0) = 0
    dy = -b y dt + eta   dW2        y(0) = 0
    dW1 dW2 = rho dt

phi(t) fits the market curve. All times are year fractions from the reference
date of the term structure. The state is factors = [x(t), y(t)].
"""

from typing import Optional, Sequence

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

# the curve handling is inherited from the one-factor class
from hull_white import HullWhite
from market.TermStructure.TermStructure import TermStructure


def _g(k, tau):
    """(1 - exp(-k tau)) / k"""
    return -np.expm1(-k * np.asarray(tau, dtype=float)) / k


class G2PlusPlus(HullWhite):

    def __init__(self, a: float, b: float, sigma: float, eta: float,
                 rho: float, term_structure: TermStructure):

        if min(a, b, sigma, eta) <= 0 or not -1 < rho < 1:
            raise ValueError("a, b, sigma, eta must be positive and |rho| < 1.")

        super().__init__(a, sigma, term_structure)
        self.a, self.b, self.eta, self.rho = a, b, eta, rho

    def alpha(self, t):
        """phi(t): the deterministic shift"""
        t = np.asarray(t, dtype=float)
        gx = self.sigma * _g(self.a, t)
        gy = self.eta * _g(self.b, t)
        return self.market_forward(t) + 0.5 * (gx**2 + gy**2) + self.rho * gx * gy

    def _V(self, tau):
        """variance of int (x + y) du over an interval of length tau"""
        a, b = self.a, self.b
        tau = np.asarray(tau, dtype=float)

        def own(k, vol):
            return (vol / k)**2 * (tau - 2 * _g(k, tau) + _g(2 * k, tau))

        cross = (2 * self.rho * self.sigma * self.eta / (a * b)
                 * (tau - _g(a, tau) - _g(b, tau) + _g(a + b, tau)))

        return own(a, self.sigma) + own(b, self.eta) + cross

    # ------------------------------------------------------- additive_process

    def simulate(self, X0: Optional[Sequence[float]], T: float, n_steps: int,
                 n=10) -> tuple[np.ndarray, np.ndarray]:
        """
        Exact simulation under the risk-neutral measure.

        X0 : [x0, y0], or None for [0, 0] (which reproduces the market curve).

        Returns
        -------
        r : array (n_steps + 1, 2**n), the short rate
        factors : array (2, n_steps + 1, 2**n), with x = factors[0], y = factors[1]
        """

        if T < 0 or n_steps <= 0 or n < 0:
            raise ValueError("Need T >= 0, n_steps > 0 and n >= 0.")

        N = 1 << n
        dt = T / n_steps
        times = np.linspace(0.0, T, n_steps + 1)
        decay = np.exp(-np.array([self.a, self.b]) * dt)[:, None]

        cov_xy = self.rho * self.sigma * self.eta * _g(self.a + self.b, dt)
        cov = [[self.sigma**2 * _g(2 * self.a, dt), cov_xy],
               [cov_xy, self.eta**2 * _g(2 * self.b, dt)]]
        L = np.linalg.cholesky(cov) if dt > 0 else np.zeros((2, 2))

        factors = np.empty((2, n_steps + 1, N))
        factors[:, 0, :] = 0.0 if X0 is None else np.asarray(X0, float)[:, None]

        for i in range(1, n_steps + 1):

            if N > 1:
                eps = np.random.standard_normal((2, N // 2))
                eps = np.hstack((eps, -eps))  # antithetic variates
            else:
                eps = np.random.standard_normal((2, 1))

            factors[:, i] = decay * factors[:, i - 1] + L @ eps

        r = factors[0] + factors[1] + self.alpha(times)[:, None]

        return r, factors

    def affine_coefficient(self, T: float, t: float) -> dict:
        """
        A and B = [B_x, B_y] such that

            P(t,T) = exp(A + B_x * x_t + B_y * y_t)
        """

        T = np.asarray(T, dtype=float)

        if np.any(T < t):
            raise ValueError("T must be greater than or equal to t.")

        A = (np.log(self.market_discount(T) / self.market_discount(t))
             + 0.5 * (self._V(T - t) - self._V(T) + self._V(t)))

        B = -np.array([_g(self.a, T - t), _g(self.b, T - t)])

        return {"A": A, "B": B}

    # ---------------------------------------------------------------- pricing

    def _state(self, t, factors):
        if factors is not None:
            return factors
        if t != 0:
            raise ValueError("factors = [x_t, y_t] are required when t > 0.")
        return (0.0, 0.0)

    def bond_price(self, T, t: float = 0.0, factors=None):
        """P(t,T); x_t and y_t may be arrays of simulated values"""
        coeff = self.affine_coefficient(T, t)
        x, y = self._state(t, factors)
        return np.exp(coeff["A"] + coeff["B"][0] * x + coeff["B"][1] * y)

    def _bond_option(self, omega, T, S, strike, t, factors):
        # omega = +1 call, -1 put
        if not t <= T <= np.min(S):
            raise ValueError("Need t <= T <= S.")

        a, b, tau = self.a, self.b, T - t
        P_T = self.bond_price(T, t, factors)
        P_S = self.bond_price(S, t, factors)
        Bx = _g(a, np.asarray(S) - T)
        By = _g(b, np.asarray(S) - T)

        sigma_p = np.sqrt((self.sigma * Bx)**2 * _g(2 * a, tau)
                          + (self.eta * By)**2 * _g(2 * b, tau)
                          + 2 * self.rho * self.sigma * self.eta
                          * Bx * By * _g(a + b, tau))

        if np.all(sigma_p == 0):
            return np.maximum(omega * (P_S - strike * P_T), 0.0)

        h = np.log(P_S / (P_T * strike)) / sigma_p + 0.5 * sigma_p

        return omega * (P_S * norm.cdf(omega * h)
                        - strike * P_T * norm.cdf(omega * (h - sigma_p)))

    def zbc(self, T, S, strike, t: float = 0.0, factors=None):
        return self._bond_option(1, T, S, strike, t, factors)

    def zbp(self, T, S, strike, t: float = 0.0, factors=None):
        return self._bond_option(-1, T, S, strike, t, factors)

    def cap(self, times, strike, nominal=1.0, taus=None, t: float = 0.0,
            factors=None):
        """times = [t_0, ..., t_n]: first reset followed by the payment times."""
        return self._cap_floor(-1, times, strike, nominal, taus, t, factors)

    def floor(self, times, strike, nominal=1.0, taus=None, t: float = 0.0,
              factors=None):
        return self._cap_floor(1, times, strike, nominal, taus, t, factors)

    def _swaption(self, omega, T, pay_times, strike, nominal, taus, t, factors,
                  n_nodes):
        # Theorem 4.2.3: one-dimensional integral, trapezoidal rule over +/- 10 sd
        # (stays accurate when the integrand is steep, unlike Gauss-Hermite)
        # omega = +1 payer, -1 receiver
        pay_times = np.asarray(pay_times, dtype=float)

        if not t < T < pay_times[0] or strike <= 0:
            raise ValueError("Need t < T < pay_times and a positive strike.")

        if taus is None:
            taus = np.diff(np.concatenate(([T], pay_times)))

        c = strike * np.asarray(taus, dtype=float)
        c[-1] += 1.0

        a, b, sig, eta, rho = self.a, self.b, self.sigma, self.eta, self.rho
        tau = T - t
        x_t, y_t = self._state(t, factors)

        # moments of (x(T), y(T)) under the T-forward measure
        def drift(k, l, vol, other):
            cross = rho * vol * other
            return ((vol**2 / k + cross / l) * _g(k, tau)
                    - vol**2 / k * _g(2 * k, tau)
                    - cross / l * _g(k + l, tau))

        mu_x = x_t * np.exp(-a * tau) - drift(a, b, sig, eta)
        mu_y = y_t * np.exp(-b * tau) - drift(b, a, eta, sig)
        sd_x = sig * np.sqrt(_g(2 * a, tau))
        sd_y = eta * np.sqrt(_g(2 * b, tau))
        corr = rho * sig * eta * _g(a + b, tau) / (sd_x * sd_y)
        root = np.sqrt(1.0 - corr**2)

        z = np.linspace(-10.0, 10.0, n_nodes)
        w = np.exp(-0.5 * z**2)
        w /= w.sum()
        x = mu_x + sd_x * z

        coeff = self.affine_coefficient(pay_times, T)
        Ba, Bb = -coeff["B"]
        log_lam = np.log(c) + coeff["A"] - np.outer(x, Ba)

        # ybar(x): value of y for which the coupon bond is worth par (Newton)
        ybar = np.zeros_like(x)
        for _ in range(100):
            u = log_lam - np.outer(ybar, Bb)
            value = logsumexp(u, axis=1)
            slope = -np.sum(np.exp(u - value[:, None]) * Bb, axis=1)
            step = value / slope
            ybar -= step
            if np.max(np.abs(step)) < 1e-12:
                break
        else:
            raise RuntimeError("ybar did not converge.")

        h1 = (ybar - mu_y) / (sd_y * root) - corr * z / root
        h2 = h1[:, None] + Bb * sd_y * root
        kappa = -Bb * (mu_y - 0.5 * root**2 * sd_y**2 * Bb
                       + corr * sd_y * z[:, None])

        integrand = (norm.cdf(-omega * h1)
                     - np.sum(np.exp(log_lam + kappa
                                     + norm.logcdf(-omega * h2)), axis=1))

        return nominal * omega * self.bond_price(T, t, factors) * np.sum(w * integrand)

    def payer_swaption(self, T, pay_times, strike, nominal=1.0, taus=None,
                       t: float = 0.0, factors=None, n_nodes=2001):
        return self._swaption(1, T, pay_times, strike, nominal, taus, t,
                              factors, n_nodes)

    def receiver_swaption(self, T, pay_times, strike, nominal=1.0, taus=None,
                          t: float = 0.0, factors=None, n_nodes=2001):
        return self._swaption(-1, T, pay_times, strike, nominal, taus, t,
                              factors, n_nodes)
