import numpy as np  
from scipy.stats import norm 

import numpy.typing as npt

from typing import Any, Callable, Optional, Union, Sequence, Iterable 

from process.base_class_exponential_process import ExponentialProcess  

  
class Heston93(ExponentialProcess):
    
    def __init__(self, mu=np.nan, kappa=np.nan, theta=np.nan, eta=np.nan, rho=np.nan, gamma1=.5, gamma2=.5):
        
        self.mu = mu
        self.kappa = kappa 
        self.theta = theta
        self.eta = eta 
        self.rho = rho
        
        self.gamma1 = gamma1
        self.gamma2 = gamma2
    
    def set_parameters(self, parameters : np.array) -> None :
        
        self.mu = parameters[0]
        self.kappa = parameters[1] 
        self.theta = parameters[2]
        self.eta = parameters[3] 
        self.rho = parameters[4]
        
    def simulate(self, X0, T, n_steps, n=10):
        
        S0 = X0[0]
        v0 = X0[1]

        N = 1 << n
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        S = np.empty((n_steps + 1, N))
        V = np.empty((n_steps + 1, N))

        S[0] = S0
        V[0] = v0


        for i in range(1, n_steps + 1):
            
            ## Geerating brownian_motions 
            
            if N==1: 
                
                Z1 = np.random.normal(0,1)
                Z2 = np.random.normal(0,1) 
                
                dBM1 = sqrt_dt * Z1 
                dBM2 = sqrt_dt * (self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2)
            
            else:
                
                Z1 = np.random.normal(0,1, N//2)
                Z1 = np.hstack((Z1, -Z1))
                
                Z2 = np.random.normal(0,1, N//2) 
                Z2 = np.hstack((Z2, -Z2))
                
                dBM1 = sqrt_dt * Z1 
                dBM2 = sqrt_dt * (self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2) 
            
            ### vol part 
            
            V_pred = V[i-1] 
            v = V_pred + self.kappa * (self.theta - V_pred) * dt + self.eta * np.sqrt(V_pred) * dBM1 
            v[v<0] = 0
            V[i] = v
            
            ### stock part 
                        
            S[i] = S[i-1] * np.exp((self.mu - .5*V[i-1]) * dt +  np.sqrt(V[i-1]) * dBM2)

        return S, V
        
    
    
    def characteristic_fun(self, u, X0, T, t=0):
        # this method computes the characteristic function of a stochastic process

        S0 = X0[0]
        nu0 = X0[1]
    
        mu = self.mu
        kappa = self.kappa
        theta = self.theta
        eta = self.eta
        rho = self.rho
    
        tau = T - t
    
        d = np.sqrt((kappa - 1j * rho * eta * u)**2 + eta**2 * (u**2 + 1j*u))
    
        g = ( kappa - 1j*rho*eta*u - d) / (kappa - 1j*rho*eta*u + d)
    
        C = (1j*u*(np.log(S0) + mu*tau) + (kappa*theta/eta**2)* ( (kappa - 1j*rho*eta*u - d)*tau - 2*np.log((1-g*np.exp(-d*tau))/(1-g) )))
    
        D = ((kappa - 1j*rho*eta*u - d) / eta**2* (1 - np.exp(-d*tau)) / ( 1 - g*np.exp(-d*tau) ))
    
        return np.exp(C + D*nu0)
    

    def cos_cumulants(self, X0, T):
        """
        Returns (c1, c2, c4)
        """
        S0 = X0[0]
        nu0 = X0[1]
    
        kappa = self.kappa
        theta = self.theta
        eta = self.eta
        rho = self.rho
        mu = self.mu
    
        expkt = np.exp(-kappa*T)
    
        c1 = (np.log(S0) + mu*T - 0.5*theta*T - (nu0-theta)*(1-expkt)/(2*kappa))
    
        c2 = (theta*T*eta**2/(8*kappa) * (4*rho*kappa/eta - 4*rho**2 + 2*kappa*T + 4*rho*kappa*T/eta - rho**2*kappa*T) + (nu0-theta) * eta**2 / (4*kappa**3) * (2*kappa*T*expkt - 3 + 4*expkt - np.exp(-2*kappa*T)) + nu0*(1-expkt)/kappa )
        
        c4 = 0.0
    
        return c1, c2, c4