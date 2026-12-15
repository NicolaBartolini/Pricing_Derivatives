# -*- coding: utf-8 -*-
"""
Inflation models (Brigo-Mercurio, chapters 15-17)

    JarrowYildirim   : Gaussian nominal and real rates, lognormal CPI
    ForwardCPIModel  : second market model (lognormal forward CPIs)
    LFMInflation     : first market model (lognormal nominal and real forwards)

Common conventions
    times  = [T_0, T_1, ..., T_M], year fractions from today
    strike = inflation strike kappa of the caps/floors (0.02 = 2%), K = 1 + kappa
    psi    = accrual fractions of the periods (default: differences of times)
    cap/floor/yoy_leg values are multiplied by `nominal`
"""

from typing import Optional, Sequence

import numpy as np
from scipy.stats import norm

from additive_process import additive_process   # ADJUST as in hull_white.py
from hull_white import HullWhite
from market.TermStructure.TermStructure import TermStructure


def _g(k, tau):
    """(1 - exp(-k tau)) / k"""
    return -np.expm1(-k * np.asarray(tau, dtype=float)) / k


def _black(omega, forward, strike, std):
    """undiscounted E[(omega (X - strike))^+] for lognormal X (17.3)"""
    forward, std = np.asarray(forward, float), np.asarray(std, float)
    if np.all(std == 0):
        return np.maximum(omega * (forward - strike), 0.0)
    d1 = np.log(forward / strike) / std + 0.5 * std
    return omega * (forward * norm.cdf(omega * d1)
                    - strike * norm.cdf(omega * (d1 - std)))


def real_discounts_from_zc_swaps(nominal_discounts, maturities, zc_rates):
    """P_r(0,T) = P_n(0,T) (1 + K(T))^T, formula (16.8)"""
    return (np.asarray(nominal_discounts)
            * (1.0 + np.asarray(zc_rates))**np.asarray(maturities))


class _InflationPricer:
    """
    Caps, floors and year-on-year legs. A subclass defines _periods, which
    returns for every payment still to be made:
        P_n(t,T_i), psi_i, E^{T_i}[I(T_i)/I(T_{i-1})], std of the log ratio
    """

    def yoy_leg(self, times, nominal=1.0, psi=None, **state):
        """value of the inflation leg of a year-on-year swap"""
        df, psi, fwd, _ = self._periods(times, psi, **state)
        return nominal * np.sum(df * psi * (fwd - 1.0))

    def yoy_swap_rate(self, times, psi=None, **state):
        """fair fixed rate (fixed leg with the same accruals)"""
        df, psi, fwd, _ = self._periods(times, psi, **state)
        return np.sum(df * psi * (fwd - 1.0)) / np.sum(df * psi)

    def _cap_floor(self, omega, times, strike, nominal, psi, **state):
        df, psi, fwd, std = self._periods(times, psi, **state)
        return nominal * np.sum(df * psi * _black(omega, fwd, 1 + strike, std))

    def cap(self, times, strike, nominal=1.0, psi=None, **state):
        return self._cap_floor(1, times, strike, nominal, psi, **state)

    def floor(self, times, strike, nominal=1.0, psi=None, **state):
        return self._cap_floor(-1, times, strike, nominal, psi, **state)


# ------------------------------------------------------------ Jarrow-Yildirim

class JarrowYildirim(_InflationPricer, additive_process):
    """
    Under the nominal risk-neutral measure (15.2):

        dn = [theta_n - a_n n] dt + sigma_n dW_n
        dr = [theta_r - rho_rI sigma_I sigma_r - a_r r] dt + sigma_r dW_r
        dI = I (n - r) dt + sigma_I I dW_I

    self.nominal and self.real are HullWhite objects, to be used for pricing
    (e.g. self.nominal.payer_swaption). Do not use self.real.simulate, which
    lacks the quanto drift.

    State at t > 0: n_t, r_t, index_ratio.
    """

    def __init__(self, a_n, sigma_n, a_r, sigma_r, sigma_I,
                 rho_nr, rho_nI, rho_rI,
                 nominal_curve: TermStructure, real_curve: TermStructure):

        if sigma_I <= 0:
            raise ValueError("sigma_I must be positive.")

        self.nominal = HullWhite(a_n, sigma_n, nominal_curve)
        self.real = HullWhite(a_r, sigma_r, real_curve)
        self.a_n, self.sigma_n = a_n, sigma_n
        self.a_r, self.sigma_r = a_r, sigma_r
        self.sigma_I = sigma_I
        self.rho_nr, self.rho_nI, self.rho_rI = rho_nr, rho_nI, rho_rI

        # order of the Brownian motions: n, r, I
        self.corr = np.array([[1, rho_nr, rho_nI],
                              [rho_nr, 1, rho_rI],
                              [rho_nI, rho_rI, 1]], dtype=float)

        if np.linalg.eigvalsh(self.corr)[0] < -1e-12:
            raise ValueError("The correlation matrix is not positive semidefinite.")

    def _step_covariance_root(self, dt):
        # shocks: x_n, int x_n, x_r, int x_r, W_I
        z, w = np.polynomial.legendre.leggauss(32)
        u, w = 0.5 * dt * (z + 1), 0.5 * dt * w
        h = np.array([self.sigma_n * np.exp(-self.a_n * u),
                      self.sigma_n * _g(self.a_n, u),
                      self.sigma_r * np.exp(-self.a_r * u),
                      self.sigma_r * _g(self.a_r, u),
                      np.ones_like(u)])
        bm = [0, 0, 1, 1, 2]
        cov = (h * w) @ h.T * self.corr[np.ix_(bm, bm)]
        val, vec = np.linalg.eigh(cov)
        return vec * np.sqrt(np.clip(val, 0.0, None))

    def simulate(self, X0: Optional[Sequence[float]], T: float, n_steps: int,
                 n=10) -> tuple[np.ndarray, ...]:
        """
        Exact joint simulation under the nominal risk-neutral measure.

        X0 : [I0], or None for I0 = 1. The rates always start from the curves.

        Returns n_rate, r_rate, cpi, discount, each (n_steps + 1, 2**n), where
        discount = exp(-int_0^t n_u du).
        """

        if T <= 0 or n_steps <= 0 or n < 0:
            raise ValueError("Need T > 0, n_steps > 0 and n >= 0.")

        I0 = 1.0 if X0 is None else X0[0]
        N = 1 << n
        dt = T / n_steps
        t = np.linspace(0.0, T, n_steps + 1)[:, None]
        root = self._step_covariance_root(dt)

        xn, Xn, xr, Xr, W = (np.zeros((n_steps + 1, N)) for _ in range(5))

        for i in range(1, n_steps + 1):

            if N > 1:
                eps = np.random.standard_normal((5, N // 2))
                eps = np.hstack((eps, -eps))  # antithetic variates
            else:
                eps = np.random.standard_normal((5, 1))

            e = root @ eps
            xn[i] = np.exp(-self.a_n * dt) * xn[i - 1] + e[0]
            Xn[i] = Xn[i - 1] + _g(self.a_n, dt) * xn[i - 1] + e[1]
            xr[i] = np.exp(-self.a_r * dt) * xr[i - 1] + e[2]
            Xr[i] = Xr[i - 1] + _g(self.a_r, dt) * xr[i - 1] + e[3]
            W[i] = W[i - 1] + e[4]

        def integral_alpha(hw, k, vol):
            var = (vol / k)**2 * (t - 2 * _g(k, t) + _g(2 * k, t))
            return -np.log(hw.market_discount(t)) + 0.5 * var

        quanto = self.rho_rI * self.sigma_I * self.sigma_r

        n_rate = xn + self.nominal.alpha(t)
        r_rate = xr + self.real.alpha(t) - quanto * _g(self.a_r, t)

        int_n = Xn + integral_alpha(self.nominal, self.a_n, self.sigma_n)
        int_r = (Xr + integral_alpha(self.real, self.a_r, self.sigma_r)
                 - quanto * (t - _g(self.a_r, t)) / self.a_r)

        cpi = I0 * np.exp(int_n - int_r - 0.5 * self.sigma_I**2 * t
                          + self.sigma_I * W)

        return n_rate, r_rate, cpi, np.exp(-int_n)

    def affine_coefficient(self, T: float, t: float, curve="nominal") -> dict:
        """P_x(t,T) = exp(A + B * x_t), x = n (nominal) or r (real)"""
        if curve not in ("nominal", "real"):
            raise ValueError("curve must be 'nominal' or 'real'.")
        return getattr(self, curve).affine_coefficient(T, t)

    def zero_coupon_swap(self, T, rate, nominal=1.0, t=0.0, n_t=None, r_t=None,
                         index_ratio=1.0):
        """
        Receive inflation, pay (1 + rate)^T - 1, formula (16.6).
        index_ratio = I(t) / I(0)
        """
        return nominal * (index_ratio * self.real.bond_price(T, t, r_t)
                          - (1 + rate)**T * self.nominal.bond_price(T, t, n_t))

    def _correction(self, t, start, end):
        """C(t, T_{i-1}, T_i) of formula (16.15)"""
        an, ar, sr = self.a_n, self.a_r, self.sigma_r
        Br = _g(ar, start - t)
        Bn = _g(an, start - t)
        k = self.rho_nr * self.sigma_n / (an + ar)
        return sr * _g(ar, end - start) * (
            Br * (self.rho_rI * self.sigma_I - 0.5 * sr * Br + k * (1 + ar * Bn))
            - k * Bn)

    def _variance(self, t, start, end):
        """V^2(t, T_{i-1}, T_i): variance of ln I(T_i)/I(T_{i-1}), chapter 17"""
        an, ar, sn, sr, sI = (self.a_n, self.a_r, self.sigma_n, self.sigma_r,
                              self.sigma_I)
        d, lag = end - start, start - t
        Gn, Gr = _g(an, d), _g(ar, d)

        def own(k, vol):
            return (vol**2 * _g(k, d)**2 * _g(2 * k, lag)
                    + (vol / k)**2 * (d - 2 * _g(k, d) + _g(2 * k, d)))

        return (own(an, sn) + own(ar, sr) + sI**2 * d
                - 2 * self.rho_nr * sn * sr
                * (Gn * Gr * _g(an + ar, lag)
                   + (d - Gn - Gr + _g(an + ar, d)) / (an * ar))
                + 2 * self.rho_nI * sn * sI / an * (d - Gn)
                - 2 * self.rho_rI * sr * sI / ar * (d - Gr))

    def _periods(self, times, psi, t=0.0, n_t=None, r_t=None, index_ratio=1.0):
        # here index_ratio = I(t) / I(T_{i-1}) of the period already running
        times = np.asarray(times, dtype=float)
        psi = np.diff(times) if psi is None else np.asarray(psi, float)

        alive = times[1:] > t
        start, end, psi = times[:-1][alive], times[1:][alive], psi[alive]
        ratio = np.where(start < t, index_ratio, 1.0)
        start = np.maximum(start, t)

        Pn_s = self.nominal.bond_price(start, t, n_t)
        Pn_e = self.nominal.bond_price(end, t, n_t)
        Pr_s = self.real.bond_price(start, t, r_t)
        Pr_e = self.real.bond_price(end, t, r_t)

        fwd = (ratio * Pn_s / Pn_e * Pr_e / Pr_s
               * np.exp(self._correction(t, start, end)))

        return Pn_e, psi, fwd, np.sqrt(self._variance(t, start, end))


# -------------------------------------------------------------- market models

class _MarketModel(_InflationPricer):
    """Valuation at time 0 from the nominal and real curves."""

    def __init__(self, nominal_curve: TermStructure, real_curve: TermStructure):
        # HullWhite is used only to read the curves
        self.nominal = HullWhite(1.0, 1.0, nominal_curve)
        self.real = HullWhite(1.0, 1.0, real_curve)

    def _curves(self, times, psi):
        times = np.asarray(times, dtype=float)
        if times[0] < 0 or np.any(np.diff(times) <= 0):
            raise ValueError("times must be non-negative and increasing.")
        start, end = times[:-1], times[1:]
        tau = end - start
        psi = tau if psi is None else np.asarray(psi, float)
        Pn = self.nominal.market_discount
        Pr = self.real.market_discount
        Fn = (Pn(start) / Pn(end) - 1) / tau
        Fr = (Pr(start) / Pr(end) - 1) / tau
        return start, tau, psi, Pn(end), Fn, Fr


class ForwardCPIModel(_MarketModel):
    """
    Second market model (16.5 and 17.2). Each parameter is a number or an
    array with one value per period i.

        sigma_I    : volatility of the forward CPI I_i
        sigma_prev : volatility of I_{i-1} (None: previous element of sigma_I)
        sigma_n    : volatility of the nominal forward F_n(.;T_{i-1},T_i)
        rho_In     : correlation between I_{i-1} and that nominal forward
        rho_I      : correlation between I_{i-1} and I_i

    The drift is frozen at time 0, so the result is exact only if rho_In = 0.
    """

    def __init__(self, sigma_I, sigma_n, rho_In, rho_I, nominal_curve,
                 real_curve, sigma_prev=None):
        super().__init__(nominal_curve, real_curve)
        self.sigma_I, self.sigma_n = sigma_I, sigma_n
        self.rho_In, self.rho_I = rho_In, rho_I
        self.sigma_prev = sigma_prev

    def _periods(self, times, psi):
        start, tau, psi, df, Fn, Fr = self._curves(times, psi)
        M = len(tau)

        s_i = np.broadcast_to(self.sigma_I, M).astype(float)
        if self.sigma_prev is None:
            s_prev = np.concatenate((s_i[:1], s_i[:-1]))
        else:
            s_prev = np.broadcast_to(self.sigma_prev, M)

        D = s_prev * (tau * self.sigma_n * Fn / (1 + tau * Fn) * self.rho_In
                      - self.rho_I * s_i + s_prev) * start
        var = ((s_prev**2 + s_i**2 - 2 * self.rho_I * s_prev * s_i) * start
               + s_i**2 * tau)

        fwd = (1 + tau * Fn) / (1 + tau * Fr) * np.exp(D)

        return df, psi, fwd, np.sqrt(var)


class LFMInflation(_MarketModel):
    """
    First market model (16.4 and appendix of chapter 17). Each parameter is a
    number or an array with one value per period i. Forwards must be positive.

        sigma_n, sigma_r : volatilities of the nominal and real forwards
        sigma_I          : volatility of the forward CPI I_i
        rho              : correlation between nominal and real forwards
        rho_Ir           : correlation between I_i and the real forward

    Integrals are computed by Gauss-Hermite quadrature. With sigma_r = 0 the
    cap/floor formula reduces to (17.13).
    """

    def __init__(self, sigma_n, sigma_r, sigma_I, rho, rho_Ir, nominal_curve,
                 real_curve, n_nodes=64):
        super().__init__(nominal_curve, real_curve)
        self.sigma_n, self.sigma_r, self.sigma_I = sigma_n, sigma_r, sigma_I
        self.rho, self.rho_Ir = rho, rho_Ir
        z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
        self._z, self._w = z, w / w.sum()

    def _ratios(self, times, psi):
        # ratio (1 + tau F_n) / (1 + tau F_r) at T_{i-1} on a 2d grid of nodes
        start, tau, psi, df, Fn, Fr = self._curves(times, psi)

        if np.any(Fn <= 0) or np.any(Fr <= 0):
            raise ValueError("The lognormal LFM needs positive forward rates.")

        M = len(tau)
        sn, sr, sI, rho, rho_Ir = (
            np.broadcast_to(p, M)[:, None, None] for p in
            (self.sigma_n, self.sigma_r, self.sigma_I, self.rho, self.rho_Ir))
        T = start[:, None, None]
        z1, z2 = self._z[None, :, None], self._z[None, None, :]

        X = -0.5 * sn**2 * T + sn * np.sqrt(T) * (
            rho * z2 + np.sqrt(1 - rho**2) * z1)
        Y = (-0.5 * sr**2 - rho_Ir * sI * sr) * T + sr * np.sqrt(T) * z2

        tau3 = tau[:, None, None]
        ratio = ((1 + tau3 * Fn[:, None, None] * np.exp(X))
                 / (1 + tau3 * Fr[:, None, None] * np.exp(Y)))
        std = (sI * np.sqrt(tau3))

        return df, psi, ratio, std

    def _expect(self, values):
        return np.einsum("ijk,j,k->i", values, self._w, self._w)

    def _periods(self, times, psi):
        df, psi, ratio, _ = self._ratios(times, psi)
        return df, psi, self._expect(ratio), None

    def _cap_floor(self, omega, times, strike, nominal, psi):
        df, psi, ratio, std = self._ratios(times, psi)
        payoff = self._expect(_black(omega, ratio, 1 + strike, std))
        return nominal * np.sum(df * psi * payoff)
