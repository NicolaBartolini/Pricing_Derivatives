import numpy as np  
from scipy.stats import norm 

import numpy.typing as npt

from typing import Any, Callable, Optional, Union, Sequence, Iterable 

from process.base_class_exponential_process import ExponentialProcess  


class Sabr(ExponentialProcess):
    # Sabr model = Hagan 2002
    def __init__(self, beta=np.nan, sigma = np.nan, rho=np.nan):
        
        self.beta = beta
        self.sigma = sigma # vol-vol
        self.rho = rho
        
    def set_parameters(self, parameters):
        self.beta = parameters[0]
        self.sigma = parameters[1]
        self.rho = parameters[2]
        
    def simulate(self, X0, T, n_steps, n):
        
        N = 1<<n # total number of Monte-Carlo simulations (2^n, usefull for antithetic variate)
        F0 = X0[0] # getting the initial value 
        nu0 = X0[1] # starting point of the vol
        
        Ft = np.empty((n_steps+1, N)) # memory pre-allocation of the simulation
        Ft[0] = F0 # initializing the first value 
        
        nut = np.empty((n_steps+1, N)) # memory pre-allocation of the simulation
        nut[0] = nu0 # initializing the first value 
        
        dt = T/n_steps # time increment
        sqrt_dt = np.sqrt(dt)
        
        drift_vol = -.5 * self.sigma**2 * dt 
        SIGMA = np.array([[1,                                  0], 
                         [self.rho,    np.sqrt(1 - self.rho**2)]])
        
        for i in range(1, n_steps+1):
            # Compute via antithetic variate the Gaussian noise
            if n>0:
                eps = np.random.normal(0,1, (2, int(N/2)))
                eps = np.hstack((eps, -eps))
            else:
                eps = np.random.normal(0, 1, 2) 
            
            # computing the correlated BM
            eps = SIGMA @ eps
            
            nut[i] = nut[i-1] * np.exp(drift_vol + self.sigma * sqrt_dt * eps[0])
            
            # Ft[i] = np.maximum(Ft[i-1] + Ft[i-1]**self.beta * sqrt_dt * np.sqrt(nut[i-1]) * eps[1], 1e-5)
            Ft[i] = np.maximum(Ft[i-1] + Ft[i-1]**self.beta * sqrt_dt * nut[i-1] * eps[1], 1e-5)
            
        return Ft, nut 
    
    def characteristic_fun(self, u, X0, T=0):
        
        pass
    
    def cos_cumulants(self, X0, T):

        pass