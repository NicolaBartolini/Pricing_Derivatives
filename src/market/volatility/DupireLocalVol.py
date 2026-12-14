import numpy as np
from scipy.optimize import least_squares


def svi_total_variance(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    # parametric approach to represent the volatility to avoid arbitrages (Gatheral's approach)
    """
    Raw SVI total implied variance w(k) for a single maturity slice:
        w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
    """
    # k : log(K/F), where K is the option strike and F = S_t * e^{(r-q)*T}, where r is the risk-free rate and q is the dividend yield 

    k_arr = np.asarray(k, dtype=float)
    dk = k_arr - m
    return a + b * (rho * dk + np.sqrt(dk * dk + sigma * sigma))


def fit_svi_slice(k: np.ndarray, w_target: np.ndarray, weights: np.ndarray | None = None,) -> dict[str, float]:
    """
    Fit raw SVI parameters (a, b, rho, m, sigma) to observed total variance w_target
    at a single maturity using bounded nonlinear least squares.
    """

    # k : np.array of log(K/F), where K is the option strike and F = S_t * e^{(r-q)*T}, where r is the risk-free rate and q is the dividend yield 
    # w_target : is sigma^2 * T
    # weights : 

    k = np.asarray(k, dtype=float)
    w_target = np.asarray(w_target, dtype=float)
    if weights is None:
        sqrt_w = np.ones_like(w_target, dtype=float)
    else:
        sqrt_w = np.sqrt(np.maximum(np.asarray(weights, dtype=float), 1e-12))

    order = np.argsort(k)
    atm_w = float(np.interp(0.0, k[order], w_target[order]))

    x0 = np.array([0.5 * atm_w, 0.10, -0.35, 0.0, 0.20], dtype=float)
    lower = np.array([-1.0, 1e-6, -0.999, -3.0, 1e-4], dtype=float)
    upper = np.array([5.0, 5.0, 0.999, 3.0, 5.0], dtype=float)
    x0 = np.clip(x0, lower + 1e-6, upper - 1e-6)

    def residuals(p: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = p
        return sqrt_w * (svi_total_variance(k, a, b, rho, m, sigma) - w_target)

    res = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf")
   
    a, b, rho, m, sigma = res.x
   
    return {"a": float(a), "b": float(b), "rho": float(rho), "m": float(m), "sigma": float(sigma)}


class ParametricImpliedVolSurface:
    """
    Parametric total-variance surface w(k, T) built from raw SVI maturity slices
    with linear parameter interpolation across maturities T.

    Allows querying total variance w(k, T) given (K, T, S_t, r, q) and extracting
    implied volatility sigma_imp(K, T) for 2D (K, T) inputs.
    """

    PARAM_KEYS = ("a", "b", "rho", "m", "sigma")

    def __init__(self, maturities: np.ndarray, slice_params: list[dict[str, float]]) -> None:

        self.maturities = np.asarray(maturities, dtype=float)
        
        if self.maturities.ndim != 1 or len(self.maturities) == 0:
            raise ValueError("maturities must be a non-empty 1D array.")
        if np.any(np.diff(self.maturities) <= 0):
            raise ValueError("maturities must be strictly increasing.")
        if len(slice_params) != len(self.maturities):
            raise ValueError("slice_params must have the same length as maturities.")

        self.slice_params: list[dict[str, float]] = []
        
        for sp in slice_params:
            missing = [key for key in self.PARAM_KEYS if key not in sp]
            if missing:
                raise ValueError(f"Missing SVI parameter keys: {missing}")
            self.slice_params.append({key: float(sp[key]) for key in self.PARAM_KEYS})

    @classmethod
    def from_market_grid(cls, strikes: np.ndarray, maturities: np.ndarray, iv_grid: np.ndarray, S_0: float, r: float, q: float, 
                         weights_grid: np.ndarray | None = None) -> "ParametricImpliedVolSurface":
        """
        Calibrate SVI slice parameters from a market implied volatility grid
        iv_grid of shape (len(maturities), len(strikes)).
        """
        strikes = np.asarray(strikes, dtype=float)
        maturities = np.asarray(maturities, dtype=float)
        iv_grid = np.asarray(iv_grid, dtype=float)

        if iv_grid.shape != (len(maturities), len(strikes)):
            raise ValueError(f"iv_grid must have shape {(len(maturities), len(strikes))}, "f"got {iv_grid.shape}.")

        fitted_slices: list[dict[str, float]] = []
        for idx, T in enumerate(maturities):
            forward_T = S_0 * np.exp((r - q) * T)
            k_slice = np.log(strikes / forward_T)
            w_slice = (iv_grid[idx] ** 2) * T
            w_weights = None if weights_grid is None else weights_grid[idx]
            fitted_slices.append(fit_svi_slice(k_slice, w_slice, weights=w_weights))

        return cls(maturities=maturities, slice_params=fitted_slices)

    def _interpolated_params(self, T_flat: np.ndarray) -> dict[str, np.ndarray]:
        """Interpolate each SVI parameter across maturities onto T_flat."""
        return {
            key: np.interp(T_flat, self.maturities, [sp[key] for sp in self.slice_params])
            for key in self.PARAM_KEYS
        }

    def total_variance(self, K: np.ndarray | float, T: np.ndarray | float, S_t: np.ndarray | float, r: np.ndarray | float, q: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute forward log-moneyness k = ln(K / F_T) and parametric total
        implied variance w(k, T) for 2D (or broadcastable) inputs.

        Returns:
            k: log-moneyness array matching broadcast shape of inputs
            w: total implied variance array matching broadcast shape of inputs
        """
        K_arr, T_arr, S_arr, r_arr, q_arr = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(T, dtype=float), np.asarray(S_t, dtype=float),
                                                                np.asarray(r, dtype=float), np.asarray(q, dtype=float))

        if np.any(K_arr <= 0.0) or np.any(S_arr <= 0.0):
            raise ValueError("K and S_t must be strictly positive.")
        if np.any(T_arr < 0.0):
            raise ValueError("T must be non-negative.")

        forward_T = S_arr * np.exp((r_arr - q_arr) * T_arr)
        k_arr = np.log(K_arr / forward_T)

        p_interp = self._interpolated_params(T_arr.ravel())
        k_flat = k_arr.ravel()

        dk = k_flat - p_interp["m"]
        rad = np.sqrt(dk * dk + p_interp["sigma"] ** 2)
        w_flat = p_interp["a"] + p_interp["b"] * (p_interp["rho"] * dk + rad)

        return k_arr, w_flat.reshape(K_arr.shape)

    def implied_vol(self, K: np.ndarray | float, T: np.ndarray | float, S_t: np.ndarray | float, r: np.ndarray | float, q: np.ndarray | float, min_t: float = 1e-8) -> np.ndarray:
        """
        Extract implied volatility sigma_imp(K, T) = sqrt(max(w(k, T), 0) / T)
        for a 2D (or broadcastable) set of strikes K and maturities T.
        """
        _, T_arr = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(T, dtype=float))
        _, w_arr = self.total_variance(K, T, S_t, r, q)

        w_pos = np.maximum(w_arr, 0.0)
        safe_T = np.maximum(T_arr, min_t)
        return np.sqrt(w_pos / safe_T)

    def __call__(self, K: np.ndarray | float, T: np.ndarray | float, S_t: np.ndarray | float, r: np.ndarray | float, q: np.ndarray | float) -> np.ndarray:
        return self.implied_vol(K, T, S_t, r, q)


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

    print(surf)