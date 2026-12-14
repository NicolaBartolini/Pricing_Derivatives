# -*- coding: utf-8 -*-
"""
Created on Wed Sep 23 15:24:50 2026

@author: Nicola
"""

# import os 
# import sys 

# root = os.getcwd().split("\\")[:-1]
# sys.path.append(os.path.join('\\'.join(root)))

import numpy as np
import pytest

from datetime import datetime, timedelta
from scipy.stats import norm

# from process.process_class import GBM
from process.gbm import GBM
from instruments.options.EuropeanOption_class import EuroCall, EuroPut, EuroCallDigital, EuroPutDigital
from instruments.options.EuropeanOption_class import EuroCallAssetOrNothing
from pricing.PricingEngine_class import CosPricer, MonteCarloPricer, FourierDampingPricer, MonteCarloPricer, SincPricer
from process.BlackScholesFormulas import *
from instruments.options.AsianOption_class import AsianCall , AsianPut
# from MonteCarloEngine import PathDependentMonteCarloEngine


np.random.seed(42)


class TestGBMPricing:
    
    @pytest.fixture
    def market_params(self):
        """Fixture providing shared baseline market and option parameters."""
        D =  {"S0": 1.0, "K": 1.0, "r": 0.05, "today": datetime(2026, 1, 1),
              "N": 256, "L": 10, 'nPath' : 15, 'nSteps' : 252, 'alpha' : 1.5}
        
        cos_pricer = CosPricer(D['N'], D['L'])
        sinc_pricer = SincPricer(256, D['L'])
        mc_pricer = MonteCarloPricer(D['nSteps'], D['nPath'])
        # damping_pricer = FourierDampingPricer(D['alpha'])
        
        D['cos_pricer'] = cos_pricer
        D['mc_pricer'] = mc_pricer 
        D['sinc_pricer'] = sinc_pricer
        # D['damping_pricer'] = damping_pricer
        
        return D
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_cos_matches_black_scholes_eurocall(self, market_params, sigma, T):
        """Test that the COS call price matches the Black-Scholes analytical formula."""
        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroCall(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        cos_price = p['cos_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_call = EuroCall_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(cos_price, bs_call, rtol=1e-2, atol=1e-2)
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_cos_matches_black_scholes_europut(self, market_params, sigma, T):
        """Test that the COS put price matches the Black-Scholes analytical formula."""

        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroPut(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        cos_price = p['cos_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_price = EuroPut_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(cos_price, bs_price, rtol=1e-2, atol=1e-2)
    
    ################### SINC 
    
    
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_sinc_matches_black_scholes_eurocall(self, market_params, sigma, T):
        """Test that the COS call price matches the Black-Scholes analytical formula."""
        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroCall(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        sinc_price = p['sinc_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_call = EuroCall_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(sinc_price, bs_call, rtol=1e-2, atol=1e-2)
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_sinc_matches_black_scholes_europut(self, market_params, sigma, T):
        """Test that the COS put price matches the Black-Scholes analytical formula."""

        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroPut(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        sinc_price = p['sinc_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_price = EuroPut_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(sinc_price, bs_price, rtol=1e-2, atol=1e-2)
    
    
    ####################
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_cos_matches_black_scholes_eurocall_digital(self, market_params, sigma, T):
        """Test that the COS eurocall digital price matches the Black-Scholes analytical formula."""

        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroCallDigital(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        cos_price = p['cos_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_price = EuroCallDigital_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(cos_price, bs_price, rtol=1e-2, atol=1e-2)
        
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_cos_matches_black_scholes_europut_digital(self, market_params, sigma, T):
        """Test that the COS europut digital price matches the Black-Scholes analytical formula."""

        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroPutDigital(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        cos_price = p['cos_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_price = EuroPutDigital_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(cos_price, bs_price, rtol=1e-2, atol=1e-2)
        
    
    # @pytest.mark.parametrize("sigma", [0.20, 0.40])
    # @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    # def test_cos_matches_black_scholes_eurocall_AON(self, market_params, sigma, T):
    #     """Test that the COS put price matches the Black-Scholes analytical formula."""

    #     p = market_params
        
    #     maturity = p["today"] + timedelta(days=int(365 * T))

    #     contract = EuroCallAssetOrNothing(p["K"], maturity)
    #     model = GBM(p["r"], sigma)
        
    #     cos_price = p['cos_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
    #     bs_price = EuroCallAssetOrNothing_BS(p["S0"], p["K"], T, p["r"], sigma)

    #     np.testing.assert_allclose(cos_price, bs_price, rtol=1e-2, atol=1e-2) 
    
    #### Damping method now 
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_damping_matches_black_scholes_eurocall(self, market_params, sigma, T):
        """Test that the COS call price matches the Black-Scholes analytical formula."""
        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroCall(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        pricer = FourierDampingPricer(p['alpha'])
        
        fourier_price = pricer.evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_call = EuroCall_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(fourier_price, bs_call, rtol=1e-2, atol=1e-2)
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_damping_matches_black_scholes_europut(self, market_params, sigma, T):
        """Test that the COS put price matches the Black-Scholes analytical formula."""

        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroPut(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        pricer = FourierDampingPricer(-p['alpha'])
        
        fourier_price = pricer.evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_price = EuroPut_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(fourier_price, bs_price, rtol=1e-2, atol=1e-2)
    
    ##### Monte Carlo pricer
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_monte_carlo_matches_black_scholes_eurocall(self, market_params, sigma, T):
        """Test that the COS call price matches the Black-Scholes analytical formula."""
        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroCall(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        # pricer = FourierDampingPricer(p['alpha'])
        
        fourier_price = p['mc_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_call = EuroCall_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(fourier_price, bs_call, rtol=1e-2, atol=1e-2)
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_monte_carlo_matches_black_scholes_europut(self, market_params, sigma, T):
        """Test that the COS put price matches the Black-Scholes analytical formula."""

        p = market_params
        
        maturity = p["today"] + timedelta(days=int(365 * T))

        contract = EuroPut(p["K"], maturity)
        model = GBM(p["r"], sigma)
        
        # pricer = FourierDampingPricer(-p['alpha'])
        
        fourier_price = p['mc_pricer'].evaluate_option(contract, model, X0=[p["S0"]], r=p["r"], day=p['today'] )
        
        bs_price = EuroPut_BS(p["S0"], p["K"], T, p["r"], sigma)

        np.testing.assert_allclose(fourier_price, bs_price, rtol=1e-2, atol=1e-2)
    
    
    ### testing for Asian Options 
    
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_asian_call_mc_matches_analytic(self, market_params, sigma, T):
        
        params = market_params
        
        S0 = params['S0']
        # K = params['K']
        # r = 0.02
        
        model = GBM(mu=params['r'], sigma=sigma)
        
        # 1 year maturity option
        today = datetime(2026,1,1)
        maturity = today + timedelta(days=int(365))
                            
        exact_price = geometric_asian_call(S0, params['K'], params['r'], sigma, 1)
        
        contract = AsianCall(params['K'], maturity, 'geometric')
        
        # mc_price = PathDependentMonteCarloEngine(option, process, X0, r, n_steps, n_paths)
        mc_price = params['mc_pricer'].evaluate_option(contract, model, X0=[params["S0"]], r=params["r"], day=params['today'] )
        
        print()
        print("MC    =",mc_price)
        print("Exact =",exact_price)
        print("Diff  =",mc_price-exact_price)

        np.testing.assert_allclose(mc_price, exact_price, rtol=5e-2, atol=5e-2)
        
    @pytest.mark.parametrize("sigma", [0.20, 0.40])
    @pytest.mark.parametrize("T", [.25, 0.50, 1.00])
    def test_asian_put_mc_matches_analytic(self, market_params, sigma, T):
        
        params = market_params
        
        S0 = params['S0']
        # K = params['K']
        # r = 0.02
        
        model = GBM(mu=params['r'], sigma=sigma)
        
        # 1 year maturity option
        today = datetime(2026,1,1)
        maturity = today + timedelta(days=int(365))
                            
        exact_price = geometric_asian_put(S0, params['K'], params['r'], sigma, 1)
        
        contract = AsianPut(params['K'], maturity, 'geometric')
        
        # mc_price = PathDependentMonteCarloEngine(option, process, X0, r, n_steps, n_paths)
        mc_price = params['mc_pricer'].evaluate_option(contract, model, X0=[params["S0"]], r=params["r"], day=params['today'] )
        
        print()
        print("MC    =",mc_price)
        print("Exact =",exact_price)
        print("Diff  =",mc_price-exact_price)

        np.testing.assert_allclose(mc_price, exact_price, rtol=5e-2, atol=5e-2)
