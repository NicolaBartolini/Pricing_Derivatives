# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 15:23:58 2026

@author: Nicola
"""


import numpy as np 
from copy import copy 
from datetime import datetime 

from instruments.options.EuropeanOption_class import EuroCall, EuroPut
from process.process_class import process
from typing import Sequence


def SincPricingEngine(option, process : process, X0: Sequence[float], r: float, N: int = 256, day=None, L: float = 10, Xc=None):
    """
    Direct SINC pricing engine for European calls and puts.

    Parameters
    ----------
    option:
        European call or put.
    process:
        Stochastic process providing characteristic_fun and cos_cumulants.
    X0:
        Initial state. X0[0] is the initial asset price.
    r:
        Continuously compounded risk-free rate.
    N:
        Number of Fourier frequencies in the paper's notation.
        Must be a positive multiple of 4.
    day:
        Valuation date.
    L:
        Parameter used for the cumulant-based truncation interval.
    Xc:
        Optional manually specified half-width of the symmetric
        truncation interval.

    Notes
    -----
    Assumes zero dividends and a risk-neutral process.
    """

    if day is None:
        day = datetime.now()

    if N < 4 or N % 4 != 0:
        raise ValueError("N must be a positive multiple of 4.")

    if L <= 0:
        raise ValueError("L must be positive.")

    T = option.get_tenor(day)

    if T <= 0:
        raise ValueError("Option maturity must be after the valuation date.")

    S0 = float(X0[0])
    K = float(option.strike)

    if S0 <= 0 or K <= 0:
        raise ValueError("Spot and strike must be positive.")

    # Normalize the initial asset price to one.
    X1 = np.array(X0, dtype=float, copy=True)
    X1[0] = 1.0

    # Cumulants of the log-return.
    c1, c2, c4 = process.cos_cumulants(X1, T)

    # The SINC variable is:
    # s_T = log(S_T / S_0) - r*T
    c1 = c1 - r * T

    # Choose the symmetric truncation interval [-Xc, Xc].
    # This is a cumulant-based heuristic, not the paper's
    # more precise CDF-tail selection procedure.
    if Xc is None:

        width = np.sqrt(c2 + np.sqrt(abs(c4)))
        Xc = abs(c1) + L * width

    if Xc <= 0:
        raise ValueError("Xc must be positive.")

    # Log-strike in the SINC variable.
    k = np.log(K / S0) - r * T

    # Positive odd Fourier frequencies.
    n_terms = N // 4

    price_sum = 0.0

    for n in range(1, n_terms + 1):

        odd_n = 2 * n - 1

        u = odd_n * np.pi / Xc

        # Characteristic function of:
        # s_T = log(S_T/S_0) - r*T
        #
        # phi_s(u) = exp(-i*u*r*T) * phi_log_price(u)
        phi = process.characteristic_fun(u, X1, T, 0.0)
        phi = phi * np.exp(-1j * u * r * T)

        # Asset-or-nothing component requires the shifted
        # characteristic function phi_s(u - i).
        phi_shifted = process.characteristic_fun(u - 1j, X1, T, 0.0)
        phi_shifted = phi_shifted * np.exp(-1j * (u - 1j) * r * T)

        # Combined Fourier coefficient for the put.
        H = K * np.exp(-r * T) * phi - S0 * phi_shifted

        angle = u * k

        term = (np.sin(angle) * np.real(H) - np.cos(angle) * np.imag(H))

        price_sum += term / odd_n

    # Direct SINC put price.
    put_price = (0.5 * (K * np.exp(-r * T) - S0) + (2.0 / np.pi) * price_sum)

    # Use put-call parity for European calls.
    # The supplied EuroCall and EuroPut payoff functions
    # distinguish the two option types.
    if isinstance(option, EuroCall):

        price = put_price + S0 - K * np.exp(-r * T)

    else:

        price = put_price

    return float(np.real(price))
