from abc import ABC, abstractmethod
from typing import Sequence 

from dupire2 import ParametricImpliedVolSurface

import numpy as np


def cir_conditional_mean(x0: float, k: float, theta: float, sigma: float, dt: float) -> float:
    return x0 * np.exp(-k * dt) + theta * (1 - np.exp(-k * dt))


def cir_conditional_variance(x0: float, k: float, theta: float, sigma: float, dt: float) -> float:
    return (
        x0 * (sigma ** 2) / k * (np.exp(-k * dt) - np.exp(-2 * k * dt))
        + (theta * sigma ** 2) / (2 * k) * (1 - np.exp(-k * dt)) ** 2
    )


class ExponentialProcess(ABC):
    @abstractmethod
    def set_parameters(self, parameters: np.array) -> None:
        pass

    @abstractmethod
    def simulate(
        self, X0: Sequence[float], T: float, n_steps: int, n=10
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        pass

    @abstractmethod
    def characteristic_fun(
        self, u: complex, X0: Sequence[float], T: float, t: float
    ) -> complex:
        pass

    @abstractmethod
    def cos_cumulants(
        self, X0: Sequence[float], T: float
    ) -> tuple[float, float, float]:
        """
        Returns (c1, c2, c4)
        """
        pass


class LocalVolGBM(ExponentialProcess):
    """
    Simulates GBM with Dupire local volatility:
        dS_t = (r - q) * S_t * dt + sigma_loc(S_t, t) * S_t * dW_t

    Parameters convention in `set_parameters(parameters)`:
        [r, q, eps_t, eps_k, eps_denom, min_loc_vol, max_loc_vol]
        - r: risk-free rate (float)
        - q: continuous dividend/repo yield (float)
        - eps_t: time step for finite-difference dw/dT (default 1e-4)
        - eps_k: log-moneyness step for finite-difference dw/dk and d2w/dk2 (default 1e-4)
        - eps_denom: floor on Dupire butterfly denominator (default 1e-8)
        - min_loc_vol: lower clamp on local vol (default 1e-4)
        - max_loc_vol: upper clamp on local vol (default 3.0)
    """

    def __init__(self, iv_surface: "ParametricImpliedVolSurface", r: float = 0.0, q: float = 0.0, eps_t: float = 1e-4, eps_k: float = 1e-4, eps_denom: float = 1e-8,
                 min_loc_vol: float = 1e-4, max_loc_vol: float = 3.0, seed: int | None = None) -> None:
       
        self.iv_surface = iv_surface
        self.r = float(r)
        self.q = float(q)
        self.eps_t = float(eps_t)
        self.eps_k = float(eps_k)
        self.eps_denom = float(eps_denom)
        self.min_loc_vol = float(min_loc_vol)
        self.max_loc_vol = float(max_loc_vol)
        self._rng = np.random.default_rng(seed)

    def set_parameters(self, parameters: np.ndarray | Sequence[float]) -> None:
        params = np.asarray(parameters, dtype=float).ravel()
        if len(params) < 2:
            raise ValueError("parameters must provide at least [r, q].")

        self.r = float(params[0])
        self.q = float(params[1])
        if len(params) > 2:
            self.eps_t = float(params[2])
        if len(params) > 3:
            self.eps_k = float(params[3])
        if len(params) > 4:
            self.eps_denom = float(params[4])
        if len(params) > 5:
            self.min_loc_vol = float(params[5])
        if len(params) > 6:
            self.max_loc_vol = float(params[6])

    def _eval_w_from_k_t(self, k: np.ndarray, t: np.ndarray, s_ref: np.ndarray) -> np.ndarray:
        """
        Evaluate total implied variance w(k, t) given log-moneyness k, maturity t,
        and reference spot s_ref such that K = F_t * exp(k) = s_ref * exp((r - q)*t + k).
        """
        t_safe = np.maximum(t, 1e-6)
        forward_t = s_ref * np.exp((self.r - self.q) * t_safe)
        strike_k = forward_t * np.exp(k)
        _, w_val = self.iv_surface.total_variance(K=strike_k, T=t_safe, S_t=s_ref, r=self.r, q=self.q)
        return np.asarray(w_val, dtype=float)

    def dupire_local_vol(self, k: np.ndarray, t: np.ndarray, s_ref: np.ndarray) -> np.ndarray:
        """
        Compute Dupire local volatility sigma_loc(k, t) from total implied variance w(k, t).
        """
        k_arr = np.asarray(k, dtype=float)
        t_arr = np.asarray(t, dtype=float)
        s_arr = np.asarray(s_ref, dtype=float)

        dt = self.eps_t
        dk = self.eps_k

        # Time derivative dw/dT (using forward difference near t = 0, central otherwise)
        t_plus = t_arr + dt
        w_curr = self._eval_w_from_k_t(k_arr, t_arr, s_arr)
        w_plus = self._eval_w_from_k_t(k_arr, t_plus, s_arr)

        if np.any(t_arr <= dt):
            dw_dt = (w_plus - w_curr) / dt
        else:
            t_minus = np.maximum(t_arr - dt, 1e-6)
            w_minus = self._eval_w_from_k_t(k_arr, t_minus, s_arr)
            dw_dt = (w_plus - w_minus) / (t_plus - t_minus)

        # Moneyness derivatives dw/dk and d2w/dk2
        w_k_plus = self._eval_w_from_k_t(k_arr + dk, t_arr, s_arr)
        w_k_minus = self._eval_w_from_k_t(k_arr - dk, t_arr, s_arr)

        dw_dk = (w_k_plus - w_k_minus) / (2.0 * dk)
        d2w_dk2 = (w_k_plus - 2.0 * w_curr + w_k_minus) / (dk ** 2)

        # Gatheral / Dupire total-variance denominator
        w_safe = np.maximum(w_curr, 1e-12)
        term_k = (k_arr / w_safe) * dw_dk
        term_k2 = 0.25 * (-0.25 - 1.0 / w_safe + (k_arr ** 2) / (w_safe ** 2)) * (dw_dk ** 2)
        term_kk = 0.5 * d2w_dk2

        denom = 1.0 - term_k + term_k2 + term_kk
        denom_safe = np.where(denom > self.eps_denom, denom, np.nan)

        local_var = np.maximum(dw_dt, 0.0) / denom_safe
        loc_vol = np.sqrt(np.maximum(local_var, 0.0))

        # Fallback to implied vol sqrt(w / max(t, 1e-6)) where denominator is non-positive/NaN
        fallback_vol = np.sqrt(w_safe / np.maximum(t_arr, 1e-6))
        loc_vol = np.where(np.isnan(loc_vol), fallback_vol, loc_vol)
        return np.clip(loc_vol, self.min_loc_vol, self.max_loc_vol)

    def simulate(self, X0: Sequence[float], T: float, n_steps: int, n: int = 10) -> np.ndarray:
        """
        Simulate `n` paths of length `n_steps + 1` (columns 0..n_steps) over horizon `T`,
        starting from initial spot(s) X0.

        If X0 is a single float/1-element sequence [s0], all `n` paths start at s0.
        If len(X0) == n, each path j starts at X0[j].
        """
        x0_arr = np.asarray(X0, dtype=float).ravel()
        if len(x0_arr) == 0 or np.any(x0_arr <= 0.0):
            raise ValueError("X0 must contain strictly positive initial spot price(s).")
        if T <= 0.0:
            raise ValueError("T must be strictly positive.")
        if n_steps <= 0 or n <= 0:
            raise ValueError("n_steps and n must be positive integers.")

        if len(x0_arr) == 1:
            s_init = np.full(n, x0_arr[0], dtype=float)
        elif len(x0_arr) == n:
            s_init = x0_arr.copy()
        else:
            raise ValueError(f"X0 must have length 1 or n ({n}), got {len(x0_arr)}.")

        dt = float(T) / n_steps
        sqrt_dt = np.sqrt(dt)
        z = self._rng.standard_normal((n_steps, n))

        paths = np.empty((n_steps + 1, n), dtype=float)
        paths[0,:] = s_init

        for i in range(n_steps):
            t_curr = i * dt
            t_vec = np.full(n, t_curr, dtype=float)
            f_curr = s_init * np.exp((self.r - self.q) * t_curr)
            k_curr = np.log(paths[i, :] / f_curr)

            sigma_loc = self.dupire_local_vol(k=k_curr, t=t_vec, s_ref=s_init)

            drift = (self.r - self.q - 0.5 * (sigma_loc ** 2)) * dt
            diffusion = sigma_loc * sqrt_dt * z[i, :]
            paths[i + 1, :] = paths[i, :] * np.exp(drift + diffusion)

        return paths

    def characteristic_fun(self, u: complex, X0: Sequence[float], T: float, t: float) -> complex:
        raise NotImplementedError(
            "Dupire local volatility does not admit a closed-form characteristic function."
        )

    def cos_cumulants(self, X0: Sequence[float], T: float) -> tuple[float, float, float]:
        raise NotImplementedError(
            "Exact COS cumulants are not analytically available for general local volatility."
        )


if __name__ == "__main__":

    mkt_strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    mkt_maturities = np.array([0.25, 0.50, 1.00, 2.00])
    mkt_iv = np.array([
        [0.28, 0.24, 0.21, 0.20, 0.21],
        [0.27, 0.23, 0.20, 0.19, 0.20],
        [0.26, 0.225, 0.195, 0.185, 0.19],
        [0.25, 0.22, 0.19, 0.18, 0.185],
    ])

    s0, r, q = 100.0, 0.03, 0.01

    surf = ParametricImpliedVolSurface.from_market_grid(strikes=mkt_strikes, maturities=mkt_maturities, iv_grid=mkt_iv, S_0=s0, r=r, q=q)

    t_2d = np.linspace(0.25, 2.0, 8)[:, None]
    k_2d = np.linspace(85.0, 115.0, 11)[None, :]

    k_logm, w_2d = surf.total_variance(k_2d, t_2d, S_t=s0, r=r, q=q)
    iv_2d = surf.implied_vol(k_2d, t_2d, S_t=s0, r=r, q=q)

    print("k_logm shape:", k_logm.shape)
    print("w_2d shape  :", w_2d.shape)
    print("iv_2d shape :", iv_2d.shape)

    print() 

    print('Model simulation')
    print() 

    model = LocalVolGBM(surf, 0.0, 0.0)

    S0 = [1.]

    N = 1000
    
    trj = model.simulate(S0, 1, 10, N)

    print(np.shape(trj))

    # print()
    # print(trj)


    martingale_check = np.mean(trj, axis=1)

    print(martingale_check)
