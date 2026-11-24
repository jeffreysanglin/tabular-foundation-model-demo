# Abstract Base class, so we can use it with multiple functions
from abc import ABC, abstractmethod
import numpy as np

# Utilities ---------------------------------------------------------------------------
def log_uniform(rng, low, high):
    """Draw a positive value spread evenly across orders of magnitude."""
    # Equal change of choosing a number on interval [low, high)
    rand_val = rng.uniform(np.log(low), np.log(high))
    # exponentiate to keep positive and grow across orders of magnitude.
    return np.exp(rand_val)


class MissingXError(ValueError):
    """Raised when a prior needs feature data for X but none was given."""
    def __init__(self, prior_name):
        super().__init__(f"{prior_name} needs X to place the function within proper data shape.")

# -------------------------------------------------------------------------------------
# Prior Classes
# -------------------------------------------------------------------------------------

class MathematicPrior(ABC):
    """A base class for families of functions. Define a subclass for a new member."""
    name = 'base'

    def _require_X(X):
        if X is None:
            raise MissingXError(self.name)
        return X

    @abstractmethod
    def gen_param_sample(self, rng, X=None):
        """Draw random parameters for the mathematical function where X will serve as input for the data generator."""
        
    @abstractmethod
    def compute(self, params, X):
        """Return f(x) for the given parameters."""

    def sample(self, rng, X):
        """Return f(X) for given parameters."""
        params = self.gen_param_sample(rng, X)
        return self.compute(params, X), params

    def add_noise(self, rng, fX, noise_ratio_range=(0.0, 0.5)):
        """Add Gaussian noise scaled to spread of f.

        Returns noisy values y and noise ratio that was drawn.
        """
        # Create a noise ratio that will be randomly selected from 0 to 0.5.
        noise_ratio = rng.uniform(*noise_ratio_range)
        # Then we multiply by the std of fX, so it is still exhibits similar pattern.
        noise_sd = noise_ratio * fX.std() + 1e-8
        # Final output is still centered on fX with some noise for scale arg.
        y = fX + rng.normal(0, noise_sd, size=fX.shape)
        return y, noise_ratio
    

class LinearPrior(MathematicPrior):
    """y = m * X + b"""
    name = 'linear'

    def gen_param_sample(self, rng, X):
        params = {
            "m": rng.normal(0,2),
            "b": rng.normal(0,5)
        }
        return(params)
    
    def compute(self, params, X):
        f = params["m"] * X + params["b"]
        return(f)

class QuadraticPrior(MathematicPrior):
    """y = a(z-h)^2 + bz + c, where z is X standardised to data."""
    name = 'quadratic'

    def __init__(self, curvature_range=(0.1, 3.0), slope_range=(0.1, 3.0)):
        self.curvature_range = curvature_range
        self.slope_range = slope_range

    def gen_param_sample(self, rng, X):
        X = self._require_X(self, X)

        # Randomised scales, drawn first and separately for each term
        scale_a = log_uniform(rng, *self.curvature_range)
        scale_b = log_uniform(rng, *self.slope_range)

        params = {
            "z_center": X.mean(),             # Standardise X from data.
            "z_spread": X.std() + 1e-8,       #
            "h": rng.uniform(-1.5, 1.5),      # in standard deviations from the mean
            "a": rng.normal(0, scale_a),      # curvature; coefficient for x^2 can be positive or negative
            "b": rng.normal(0, scale_b),      # the term for linear tilt.
            "c": rng.normal(0, 5)             # the vertical offset
        }
        return(params)
    
    def compute(self, params, X):
        z = (X - params["z_center"]) / params["z_spread"]
        f = params["a"] * (z - params["h"])**2 + params["b"] * z + params["c"]
        return(f)