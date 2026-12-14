import numpy as np  
from scipy.stats import norm 

import numpy.typing as npt

from typing import Any, Callable, Optional, Union, Sequence, Iterable 

from process.base_class_exponential_process import ExponentialProcess  


class VarianceGamma(ExponentialProcess):

    def __init__(self, mu, sigma, nu, theta):
        
        self.mu = mu
        self.sigma = sigma
        self.nu = nu
        self.theta = theta
        
    def set_parameters(self, parameters : np.array) -> None :
        
        self.mu = parameters[0]
        self.sigma = parameters[1]
        self.nu = parameters[2]
        self.theta = parameters[3]

    def simulate(self, X0, T, n_steps, n=10):

        S0 = X0[0]

        N_paths = 1 << n
        dt = T/n_steps

        S = np.empty((n_steps+1, N_paths))

        S[0] = S0

        # VG drift correction
        omega = (1/self.nu *np.log(1 - self.theta*self.nu -0.5*self.sigma**2*self.nu))

        for i in range(1,n_steps+1):

            # Gamma subordinator
            gamma = np.random.gamma(dt/self.nu, self.nu,N_paths)

            Z = np.random.normal(0, 1, N_paths)

            dX = (self.mu*dt + self.theta*gamma + self.sigma*np.sqrt(gamma)*Z + omega*dt)

            S[i] = S[i-1]*np.exp(dX)

        return S



    def characteristic_fun(self, u, X0, T, t=0):

        S0 = X0[0]

        tau = T-t 
        
        omega = (1/self.nu * np.log(1 - self.theta*self.nu -0.5*self.sigma**2*self.nu))

        # log-price characteristic function

        exponent = ( 1j*u*(np.log(S0)+self.mu*tau+omega*tau))

        VG = (1-1j * self.theta*self.nu*u + 0.5*self.sigma**2*self.nu*u**2)

        return np.exp(exponent)*VG**(-tau/self.nu)



    def cos_cumulants(self,X0,T):

        S0=X0[0]

        omega = (1/self.nu * np.log(1 -self.theta*self.nu - 0.5*self.sigma**2*self.nu))

        # cumulants of VG log process

        c1 = (np.log(S0) + (self.mu+omega+self.theta)*T)

        c2 = (T*(self.sigma**2 + self.theta**2*self.nu))

        # COS only requires c4 approximation
        c4 = (3*T * (self.sigma**4*self.nu + 2*self.theta**2*self.sigma**2*self.nu**2 + self.theta**4*self.nu**3))

        return c1,c2,c4