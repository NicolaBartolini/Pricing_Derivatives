import numpy as np 
import pytest  
from market.volatility.DupireLocalVol import ParametricImpliedVolSurface 
from process.GatheralDupire import LocalVolGBM 


class TestsGatheralDupire:

    @pytest.fixture
    def inputs(self):

        mkt_strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        mkt_maturities = np.array([0.25, 0.50, 1.00, 2.00])
        #implied volatility
        mkt_iv = np.array([
            [0.28, 0.24, 0.21, 0.20, 0.21],
            [0.27, 0.23, 0.20, 0.19, 0.20],
            [0.26, 0.225, 0.195, 0.185, 0.19],
            [0.25, 0.22, 0.19, 0.18, 0.185],
        ])

        S0 = 100

        return {'mkt_strikes':mkt_strikes, 'mkt_maturities':mkt_maturities, 'S0' : S0, 'mkt_iv' : mkt_iv}

    def test_curve_instance(self, inputs):

        S0 = inputs['S0']
        mkt_strikes = inputs['mkt_strikes']
        mkt_maturities = inputs['mkt_maturities']
        mkt_iv = inputs['mkt_iv']

        r = 0
        q = 0 

        surf = ParametricImpliedVolSurface.from_market_grid(strikes=mkt_strikes, maturities=mkt_maturities, iv_grid=mkt_iv, S_0=S0, r=r, q=q)

        assert isinstance(surf, ParametricImpliedVolSurface)

    def test_curve_exption_raise(self, inputs):

        S0 = inputs['S0']
        mkt_strikes = inputs['mkt_strikes']
        mkt_maturities = inputs['mkt_maturities']
        mkt_iv = inputs['mkt_iv'][:-1, :-1] # artificialy make the wrong dimensions

        r = 0
        q = 0 

        with pytest.raises(ValueError):
            surf = ParametricImpliedVolSurface.from_market_grid(strikes=mkt_strikes, maturities=mkt_maturities, iv_grid=mkt_iv, S_0=S0, r=r, q=q)

    @pytest.mark.parametrize('T', [0.25, 0.50, 1.00, 2.00])
    def test_martingale(self, inputs, T):

        S0 = inputs['S0']
        mkt_strikes = inputs['mkt_strikes']
        mkt_maturities = inputs['mkt_maturities']
        mkt_iv = inputs['mkt_iv']

        r = 0
        q = 0 

        surf = ParametricImpliedVolSurface.from_market_grid(strikes=mkt_strikes, maturities=mkt_maturities, iv_grid=mkt_iv, S_0=S0, r=r, q=q)

        X0 = [S0]
        
        N = 1000
        model = LocalVolGBM(surf, 0.0, 0.0)

        trj = model.simulate(X0, T, 10, N)

        # print(np.shape(trj))

        martingale_check = np.mean(trj[-1])

        np.testing.assert_allclose(100., martingale_check, atol=.01, rtol=.01)

