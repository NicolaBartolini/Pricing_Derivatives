import numpy as np


def svi_slice_and_derivs(k: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate raw SVI total variance w(k), dw/dk, and d2w/dk2 for a single maturity slice.
    params keys: a, b, rho, m, sigma
    """
    a = params["a"]
    b = params["b"]
    rho = params["rho"]
    m = params["m"]
    sigma = params["sigma"]

    dk = k - m
    rad = np.sqrt(dk * dk + sigma * sigma)

    w = a + b * (rho * dk + rad)
    dw_dk = b * (rho + dk / rad)
    d2w_dk2 = b * (sigma * sigma) / (rad ** 3)
    return w, dw_dk, d2w_dk2


def interpolate_svi_params(maturities: np.ndarray, slice_params: list[dict[str, float]], t_grid: np.ndarray) -> list[dict[str, float]]:
    """
    Linearly interpolate SVI parameters across maturities onto t_grid.
    For production surfaces, check calendar arbitrage across the resulting w(k, T) surface.
    """
    maturities = np.asarray(maturities, dtype=float)
    t_grid = np.asarray(t_grid, dtype=float)
    keys = ["a", "b", "rho", "m", "sigma"]

    interp_slices: list[dict[str, float]] = []
    for t in t_grid:
        p = {key: float(np.interp(t, maturities, [sp[key] for sp in slice_params])) for key in keys}
        interp_slices.append(p)
    return interp_slices


def dupire_local_vol_svi(
    k_grid: np.ndarray,
    t_grid: np.ndarray,
    maturities: np.ndarray,
    slice_params: list[dict[str, float]],
    eps_w: float = 1e-12,
    eps_denom: float = 1e-12,
) -> dict[str, np.ndarray]:
    """
    Compute Dupire local volatility sigma_loc(k, T) from an SVI total variance surface.

    Returns a dictionary containing:
      - w: total implied variance w(k, T), shape (len(t_grid), len(k_grid))
      - dw_dt: partial w / partial T
      - dw_dk: partial w / partial k
      - d2w_dk2: partial^2 w / partial k^2
      - denom: Gatheral butterfly-arbitrage denominator term
      - local_var: raw local variance dw_dt / denom
      - local_vol: sqrt(max(local_var, 0)) where arbitrage-free, else np.nan
      - is_valid: boolean mask where w > 0, dw_dt >= 0, denom > 0, and local_var >= 0
    """
    k_grid = np.asarray(k_grid, dtype=float)
    t_grid = np.asarray(t_grid, dtype=float)
    if np.any(np.diff(t_grid) <= 0):
        raise ValueError("t_grid must be strictly increasing.")

    slices = interpolate_svi_params(maturities, slice_params, t_grid)

    n_t = len(t_grid)
    n_k = len(k_grid)
    w = np.empty((n_t, n_k), dtype=float)
    dw_dk = np.empty((n_t, n_k), dtype=float)
    d2w_dk2 = np.empty((n_t, n_k), dtype=float)

    for i, sp in enumerate(slices):
        w[i], dw_dk[i], d2w_dk2[i] = svi_slice_and_derivs(k_grid, sp)

    # Non-uniform time derivative dw/dT using second-order interior / one-sided boundary formulas
    dw_dt = np.empty_like(w)
    for i in range(n_t):
        if i == 0:
            h0 = t_grid[1] - t_grid[0]
            dw_dt[0] = (w[1] - w[0]) / h0
        elif i == n_t - 1:
            hm = t_grid[-1] - t_grid[-2]
            dw_dt[-1] = (w[-1] - w[-2]) / hm
        else:
            hm = t_grid[i] - t_grid[i - 1]
            hp = t_grid[i + 1] - t_grid[i]
            dw_dt[i] = (
                (hm ** 2) * w[i + 1] + (hp ** 2 - hm ** 2) * w[i] - (hp ** 2) * w[i - 1]
            ) / (hm * hp * (hm + hp))

    # Broadcast k across time axis: shape (1, n_k)
    k_2d = k_grid[None, :]
    w_safe = np.maximum(w, eps_w)

    term_k = (k_2d / w_safe) * dw_dk
    term_k2 = 0.25 * (-0.25 - 1.0 / w_safe + (k_2d ** 2) / (w_safe ** 2)) * (dw_dk ** 2)
    term_kk = 0.5 * d2w_dk2

    denom = 1.0 - term_k + term_k2 + term_kk
    local_var = dw_dt / np.where(np.abs(denom) > eps_denom, denom, np.nan)

    is_valid = (w > eps_w) & (dw_dt >= -1e-12) & (denom > eps_denom) & (local_var >= 0.0)
    local_vol = np.where(is_valid, np.sqrt(np.maximum(local_var, 0.0)), np.nan)

    return {
        "w": w,
        "dw_dt": dw_dt,
        "dw_dk": dw_dk,
        "d2w_dk2": d2w_dk2,
        "denom": denom,
        "local_var": local_var,
        "local_vol": local_vol,
        "is_valid": is_valid,
    }


if __name__ == "__main__":
    # Example term structure of SVI slices across maturities (in years)
    maturities = np.array([0.25, 0.50, 1.00, 2.00])
    slice_params = [
        {"a": 0.004, "b": 0.08, "rho": -0.45, "m": 0.01, "sigma": 0.15},
        {"a": 0.008, "b": 0.09, "rho": -0.40, "m": 0.015, "sigma": 0.18},
        {"a": 0.016, "b": 0.10, "rho": -0.35, "m": 0.02, "sigma": 0.22},
        {"a": 0.032, "b": 0.11, "rho": -0.30, "m": 0.025, "sigma": 0.25},
    ]

    k_grid = np.linspace(-0.5, 0.5, 101)
    t_grid = np.linspace(0.25, 2.0, 36)

    out = dupire_local_vol_svi(k_grid, t_grid, maturities, slice_params)

    # Inspect ATM (k ~ 0) local vol vs implied vol at T = 1.0y
    t_idx = int(np.argmin(np.abs(t_grid - 1.0)))
    k_idx = int(np.argmin(np.abs(k_grid - 0.0)))

    atm_imp_vol = np.sqrt(out["w"][t_idx, k_idx] / t_grid[t_idx])
    atm_loc_vol = out["local_vol"][t_idx, k_idx]

    print(f"T = {t_grid[t_idx]:.2f}y, k = {k_grid[k_idx]:.2f}:")
    print(f"  Implied Vol : {atm_imp_vol:.4%}")
    print(f"  Local Vol   : {atm_loc_vol:.4%}")
    print(f"  Valid grid  : {np.mean(out['is_valid']):.1%}")