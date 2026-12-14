
import numpy as np

from scipy.optimize import minimize
from typing import Sequence, Optional


def calibration_objective(
    parameters: np.ndarray,
    process,
    pricer,
    options: Sequence,
    X0: Sequence[float],
    r: float,
    day,
    weights: Optional[np.ndarray] = None
) -> float:
    """
    Weighted least-squares calibration objective.

    Parameters
    ----------
    parameters : np.ndarray
        Candidate model parameters.

    process : ExponentialProcess
        Stochastic process to calibrate.

    pricer : PricingEngine
        Pricing engine used to compute model prices.

    options : Sequence
        List of option instances. Each option must have a
        market premium available through get_premium().

    X0 : Sequence[float]
        Initial state of the stochastic process.

    r : float
        Risk-free interest rate.

    day : datetime
        Valuation date.

    weights : np.ndarray, optional
        Weights associated with each option.

    Returns
    -------
    float
        Weighted sum of squared pricing errors.
    """

    parameters = np.asarray(parameters, dtype=float)

    n_options = len(options)

    if weights is None:
        weights = np.ones(n_options)

    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 1 or len(weights) != n_options:
        raise ValueError("weights must have one entry per option.")

    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite and non-negative.")

    if n_options == 0:
        raise ValueError("At least one option is required.")

    # Update the stochastic process parameters
    process.set_parameters(np.hstack((np.array([r]), parameters)))

    objective = 0.0

    # Compute model prices and compare with market prices
    for i, option in enumerate(options):

        market_price = option.get_premium()

        if not np.isfinite(market_price):
            raise ValueError(
                f"Invalid market premium for option {i}."
            )

        model_price = pricer.evaluate_option(
            option=option,
            process=process,
            X0=X0,
            r=r,
            day=day
        )

        error = model_price - market_price

        objective += weights[i] * error**2

    return float(objective)


def calibration_fit(
    initial_parameters: np.ndarray,
    process,
    pricer,
    options: Sequence,
    X0: Sequence[float],
    r: float,
    day,
    weights: Optional[np.ndarray] = None,
    method: str = "L-BFGS-B",
    bounds=None,
    optimizer_options: Optional[dict] = None
):
    """
    Calibrate a stochastic process by minimizing
    the weighted least-squares objective.
    """

    result = minimize(
        fun=calibration_objective,
        x0=np.asarray(initial_parameters, dtype=float),
        args=(
            process,
            pricer,
            options,
            X0,
            r,
            day,
            weights
        ),
        method=method,
        bounds=bounds,
        options=optimizer_options
    )

    # Ensure that the process contains the optimal parameters
    process.set_parameters(np.hstack((np.array([r]), result.x)))

    return result


if __name__=='__main__':

        
    # import numpy as np

    from datetime import datetime, timedelta

    from process.heston93 import Heston93
    from pricing.PricingEngine_class import CosPricer

    from instruments.options.EuropeanOption_class import EuroCall, EuroPut

    from calibration.CalibrationFit import calibration_fit


    # ============================================================
    # 1. Market and model settings
    # ============================================================

    today = datetime(2026, 1, 1)

    maturity_dates = [
        today + timedelta(days=180),
        today + timedelta(days=365),
        today + timedelta(days=730)
    ]

    S0 = 1.0
    v0 = 0.04
    r = 0.05

    X0 = [S0, v0]


    # ============================================================
    # 2. Generate synthetic market prices
    # ============================================================

    # True Heston parameters
    # IMPORTANT: ordering must match set_parameters()
    true_parameters = np.array([
        1.5,     # kappa
        0.04,    # theta
        0.30,    # eta
        -0.70    # rho
    ])

    true_model = Heston93(
        mu=r,
        kappa=true_parameters[0],
        theta=true_parameters[1],
        eta=true_parameters[2],
        rho=true_parameters[3]
    )

    # COS pricing engine
    pricer = CosPricer(N=256, L=10)


    # ============================================================
    # 3. Build the option portfolio
    # ============================================================

    strikes = [0.8, 0.9, 1.0, 1.1, 1.2]

    options = []

    for maturity in maturity_dates:

        for strike in strikes:

            call = EuroCall(strike, maturity)
            put = EuroPut(strike, maturity)

            options.append(call)
            options.append(put)


    # ============================================================
    # 4. Generate market premiums
    # ============================================================

    market_prices = []

    for option in options:

        price = pricer.evaluate_option(
            option=option,
            process=true_model,
            X0=X0,
            r=r,
            day=today
        )

        option.set_market_premium(price)

        market_prices.append(price)


    market_prices = np.array(market_prices)

    print("\nSynthetic market prices:")
    print(market_prices)


    # ============================================================
    # 5. Initial calibration parameters
    # ============================================================

    initial_parameters = np.array([
        0.5,      # kappa
        0.08,     # theta
        0.15,     # eta
        -0.30     # rho
    ])


    # ============================================================
    # 6. Calibration weights and bounds
    # ============================================================

    weights = np.ones(len(options))

    bounds = [
        (0.001, 10.0),     # kappa
        (0.001, 1.0),      # theta
        (0.001, 5.0),      # eta
        (-0.999, 0.999)    # rho
    ]


    # ============================================================
    # 7. Calibrate the model
    # ============================================================

    calibration_model = Heston93(
        mu=r,
        kappa=initial_parameters[0],
        theta=initial_parameters[1],
        eta=initial_parameters[2],
        rho=initial_parameters[3]
    )

    result = calibration_fit(
        initial_parameters=initial_parameters,
        process=calibration_model,
        pricer=pricer,
        options=options,
        X0=X0,
        r=r,
        day=today,
        weights=weights,
        bounds=bounds,
        method="L-BFGS-B",
        optimizer_options={
            "maxiter": 2000,
            "ftol": 1e-12
        }
    )


    # ============================================================
    # 8. Display calibration results
    # ============================================================

    print("\n===================================")
    print("CALIBRATION RESULTS")
    print("===================================")

    print("\nTrue parameters:")
    print(true_parameters)

    print("\nInitial parameters:")
    print(initial_parameters)

    print("\nCalibrated parameters:")
    print(result.x)

    print("\nParameter errors:")
    print(result.x - true_parameters)

    print("\nObjective function:")
    print(result.fun)

    print("\nOptimizer success:")
    print(result.success)

    print("\nOptimizer message:")
    print(result.message)


    # ============================================================
    # 9. Compare market and calibrated prices
    # ============================================================

    calibrated_prices = []

    for option in options:

        price = pricer.evaluate_option(
            option=option,
            process=calibration_model,
            X0=X0,
            r=r,
            day=today
        )

        calibrated_prices.append(price)


    calibrated_prices = np.array(calibrated_prices)

    pricing_errors = calibrated_prices - market_prices


    print("\n===================================")
    print("PRICE COMPARISON")
    print("===================================")

    print(
        f"{'Strike':>10} {'Maturity':>12} "
        f"{'Type':>8} {'Market':>12} "
        f"{'Calibrated':>12} {'Error':>12}"
    )

    for i, option in enumerate(options):

        option_type = type(option).__name__

        print(
            f"{option.strike:10.4f} "
            f"{option.maturity_date:%Y-%m-%d} "
            f"{option_type:>8} "
            f"{market_prices[i]:12.8f} "
            f"{calibrated_prices[i]:12.8f} "
            f"{pricing_errors[i]:12.8f}"
        )


    print("\nMaximum absolute pricing error:")
    print(np.max(np.abs(pricing_errors)))

    print("\nRoot mean squared pricing error:")
    print(np.sqrt(np.mean(pricing_errors**2)))
