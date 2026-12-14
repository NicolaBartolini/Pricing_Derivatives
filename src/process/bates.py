import numpy as np  
from scipy.stats import norm 

import numpy.typing as npt

from typing import Any, Callable, Optional, Union, Sequence, Iterable 

from process.base_class_exponential_process import ExponentialProcess  



class Bates(ExponentialProcess):

    def __init__(self, mu=np.nan, kappa=np.nan, theta=np.nan, eta=np.nan, rho=np.nan, lam=np.nan, muj=np.nan, sigmaj=np.nan):

        self.mu = mu
        self.kappa = kappa
        self.theta = theta
        self.eta = eta
        self.rho = rho

        self.lam = lam
        self.muj = muj
        self.sigmaj = sigmaj
        
    def set_parameters(self, parameters : np.array) -> None :
        
        self.mu = parameters[0]
        self.kappa = parameters[1] 
        self.theta = parameters[2]
        self.eta = parameters[3] 
        self.rho = parameters[4] 
        self.lam = parameters[5]
        self.muj = parameters[6]
        self.sigmaj = parameters[7]
        

    ####################################################################
    # Monte Carlo simulation
    ####################################################################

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

        # jump compensator        
        jump_laplace_transform = np.exp(self.muj + .5*(self.sigmaj**2));
        
        jump_compensator = self.lam * dt * (1 - jump_laplace_transform);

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
            
            #### jumps 
            
            n_jumps = np.random.poisson(self.lam*dt, N) 
            
            Jumps = self.muj * n_jumps + self.sigmaj*np.sqrt(n_jumps) * np.random.normal(0,1,N) 
            
            ### stock part 
                        
            S[i] = S[i-1] * np.exp((self.mu - .5*V[i-1]) * dt +  np.sqrt(V[i-1]) * dBM2 + jump_compensator + Jumps)

        return S, V


    ####################################################################
    # Characteristic function
    ####################################################################

    def characteristic_fun(self, u, X0, T, t=0):

        S0 = X0[0]
        v0 = X0[1]

        tau = T-t
        
        # Heston93 part of the characteristic function

        d = np.sqrt((self.kappa-1j*self.rho*self.eta*u)**2 + self.eta**2*(u**2+1j*u))

        g = (self.kappa - 1j*self.rho*self.eta*u - d) / (self.kappa - 1j*self.rho*self.eta*u + d)

        C = (1j*u*np.log(S0) + 1j*u*self.mu*tau + (self.kappa*self.theta/self.eta**2) * ((self.kappa -1j*self.rho*self.eta*u - d)*tau - 2*np.log( (1-g*np.exp(-d*tau))/ (1-g))))

        D = ((self.kappa - 1j*self.rho*self.eta*u - d) / self.eta**2 * (1-np.exp(-d*tau)) / (1-g*np.exp(-d*tau)))

        # Jump characteristic function (Compund Poisson processs)

        phiJ = np.exp(1j*u*self.muj - 0.5*self.sigmaj**2*u**2)

        kJ = np.exp( self.muj + 0.5*self.sigmaj**2) - 1.0

        jump_part = self.lam*tau*(phiJ - 1 - 1j*u*kJ)

        return np.exp(C + D*v0 + jump_part)


    ####################################################################
    # COS cumulants
    ####################################################################

    def cos_cumulants(self, X0, T):

        S0 = X0[0]
        v0 = X0[1]

        expkt = np.exp(-self.kappa*T)

        c1 = (np.log(S0) + (self.mu - self.lam*(np.exp(self.muj+0.5*self.sigmaj**2)-1))*T - 0.5*self.theta*T - (v0-self.theta)*(1-expkt)/(2*self.kappa))

        c2 = (self.theta*T*self.eta**2/(8*self.kappa) * (4*self.rho*self.kappa/self.eta - 4*self.rho**2 + 2*self.kappa*T + 4*self.rho*self.kappa*T/self.eta - self.rho**2*self.kappa*T) + (v0-self.theta) * self.eta**2 / (4*self.kappa**3) * (2*self.kappa*T*expkt-3 + 4*expkt - np.exp(-2*self.kappa*T)) + v0*(1-expkt)/self.kappa + self.lam*T*(self.sigmaj**2+self.muj**2))

        c4 = (3*self.lam*T *( self.sigmaj**4 + 6*self.muj**2*self.sigmaj**2 + self.muj**4))

        return c1, c2, c4