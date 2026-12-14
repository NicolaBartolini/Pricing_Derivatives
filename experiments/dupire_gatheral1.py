import numpy as np


def svi_slice_and_derivs(k: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate raw SVI total variance w(k), w'(k), and w''(k) for a single expiry.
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
    dw = b * (rho + dk / rad)
    d2w = b * (sigma * sigma) / (rad ** 3)
    return w, dw, d2w


def gatheral_g(k: np.ndarray, w: np.ndarray, dw: np.ndarray, d2w: np.ndarray, eps_w: float = 1e-12) -> np.ndarray:
    """
    Compute Gatheral's butterfly-arbitrage function g(k) from w(k), dw/dk, and d2w/dk2.
    No butterfly arbitrage requires g(k) >= 0 everywhere (and w(k) > 0).
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    dw = np.asarray(dw, dtype=float)
    d2w = np.asarray(d2w, dtype=float)

    w_safe = np.maximum(w, eps_w)
    term1 = (1.0 - 0.5 * (k * dw) / w_safe) ** 2
    term2 = 0.25 * (dw ** 2) * (1.0 / w_safe + 0.25)
    term3 = 0.5 * d2w
    return term1 - term2 + term3


def check_svi_slice_butterfly(
    k_grid: np.ndarray,
    params: dict[str, float],
    tol: float = 0.0,
    eps_w: float = 1e-12,
) -> dict[str, object]:
    """
    Check butterfly arbitrage on a single SVI slice over k_grid.
    """
    w, dw, d2w = svi_slice_and_derivs(k_grid, params)
    g = gatheral_g(k_grid, w, dw, d2w, eps_w=eps_w)

    pos_var = bool(np.all(w > eps_w))
    no_butterfly = bool(np.all(g >= -tol))
    min_g = float(np.min(g))
    violating_k = k_grid[g < -tol]

    return {
        "is_arbitrage_free": pos_var and no_butterfly,
        "pos_var": pos_var,
        "no_butterfly": no_butterfly,
        "min_g": min_g,
        "violating_k": violating_k,
        "g": g,
        "w": w,
    }


def check_svi_surface_arbitrage(
    k_grid: np.ndarray,
    maturities: np.ndarray,
    slice_params: list[dict[str, float]],
    tol: float = 0.0,
) -> dict[str, object]:
    """
    Check butterfly arbitrage per maturity slice AND calendar spread monotonicity
    across ordered maturities on k_grid.
    """
    maturities = np.asarray(maturities, dtype=float)
    if np.any(np.diff(maturities) <= 0):
        raise ValueError("maturities must be strictly increasing.")
    if len(maturities) != len(slice_params):
        raise ValueError("maturities and slice_params must have the same length.")

    n_t = len(maturities)
    n_k = len(k_grid)
    w_surface = np.empty((n_t, n_k), dtype=float)
    g_surface = np.empty((n_t, n_k), dtype=float)
    slice_reports = []

    for i, sp in enumerate(slice_params):
        rep = check_svi_slice_butterfly(k_grid, sp, tol=tol)
        w_surface[i] = rep["w"]
        g_surface[i] = rep["g"]
        slice_reports.append(rep)

    # Calendar arbitrage check: w(k, T_{i+1}) >= w(k, T_i) for all k
    dw_diffs = np.diff(w_surface, axis=0)
    min_calendar_diff = float(np.min(dw_diffs)) if n_t > 1 else 0.0
    no_calendar_arb = bool(np.all(dw_diffs >= -tol)) if n_t > 1 else True

    all_butterfly_free = all(bool(r["is_arbitrage_free"]) for r in slice_reports)

    return {
        "is_surface_arbitrage_free": all_butterfly_free and no_calendar_arb,
        "all_butterfly_free": all_butterfly_free,
        "no_calendar_arb": no_calendar_arb,
        "min_g": float(np.min(g_surface)),
        "min_calendar_diff": min_calendar_diff,
        "w_surface": w_surface,
        "g_surface": g_surface,
        "slice_reports": slice_reports,
    }


if __name__ == "__main__":
    k_grid = np.linspace(-1.0, 1.0, 401)
    maturities = np.array([0.25, 0.50, 1.00])

    # Deliberately high b on the first slice to trigger a butterfly violation in the wing
    slice_params = [
        {"a": 0.005, "b": 0.45, "rho": -0.70, "m": 0.00, "sigma": 0.10},
        {"a": 0.015, "b": 0.12, "rho": -0.40, "m": 0.01, "sigma": 0.18},
        {"a": 0.030, "b": 0.11, "rho": -0.35, "m": 0.02, "sigma": 0.22},
    ]

    report = check_svi_surface_arbitrage(k_grid, maturities, slice_params, tol=1e-10)

    print(f"Surface arbitrage-free : {report['is_surface_arbitrage_free']}")
    print(f"All butterfly-free     : {report['all_butterfly_free']}")
    print(f"Calendar arb-free      : {report['no_calendar_arb']}")
    print(f"Min g(k) across grid   : {report['min_g']:.6f}")
    print(f"Min w(T+1) - w(T)      : {report['min_calendar_diff']:.6f}")

    for idx, (t, rep) in enumerate(zip(maturities, report["slice_reports"])):
        n_bad = len(rep["violating_k"])
        print(f"  T={t:.2f}y | min g(k)={rep['min_g']:.6f} | violating k count={n_bad}")