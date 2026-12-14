from abc import ABC, abstractmethod 
import numpy as np  
from scipy.stats import norm 

import numpy.typing as npt

from typing import Any, Callable, Optional, Union, Sequence, Iterable

def cir_conditional_mean(x0 : float, k : float, theta : float, sigma : float, dt : float) -> float:
    
    return x0 * np.exp(-k * dt) + theta * (1 - np.exp(-k*dt))

def cir_conditional_variance(x0 : float, k : float, theta : float, sigma : float, dt : float) -> float:
    
    return x0 * (sigma**2)/k * (np.exp(-k*dt) - np.exp(-2*k*dt)) + (theta*sigma**2)/(2*k) * (1 - np.exp(-k*dt))**2;


class ExponentialProcess(ABC):
    
    @abstractmethod 
    def set_parameters(self, parameters : np.array) -> None :
        pass
    
    
    @abstractmethod 
    def simulate(self, X0 : Sequence[float], T : float, n_steps : int, n=10) -> np.ndarray | tuple[np.ndarray, np.ndarray] :
        # this method simulates a stochastic process
        pass 
    
    @abstractmethod
    def characteristic_fun(self, u : complex, X0 : Sequence[float], T : float, t : float) -> complex:
        # this method computes the characteristic function of a stochastic process
        pass
    
    @abstractmethod
    def cos_cumulants(self, X0 : Sequence[float], T : float) -> tuple[float, float, float] :
        """
        Returns (c1, c2, c4)
        """
        pass