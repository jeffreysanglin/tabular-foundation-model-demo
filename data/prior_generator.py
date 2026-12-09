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
# Toy Prior Classes
# -------------------------------------------------------------------------------------

class MathematicPrior(ABC):
    """A base class for families of functions. Define a subclass for a new member."""
    name = 'base'
    max_features = 1

    def _require_X(self, X):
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

    def sample_table(
        self, rng,
        n_rows,
        n_features=1,
        x_loc_range=(-5.0, 5.0),
        x_scale_range=(0.5, 5.0)
    ):
        """Return X [n_rows, 1] and y [n_rows], the same shapes as CausalGraphPrior.sample_table."""
        if n_features != 1:
            raise ValueError(f"{self.name} prior supports exactly one X column.")
        loc = rng.uniform(*x_loc_range)
        scale = log_uniform(rng, *x_scale_range)
        X = rng.normal(loc, scale, size=n_rows)
        fX, _ = self.sample(rng, X)
        y, _ = self.add_noise(rng, fX)
        return X[:, None], y
    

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
        X = self._require_X(X)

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


# -------------------------------------------------------------------------------------
# Causal-graph (DAG) prior
# -------------------------------------------------------------------------------------

ACTIVATIONS = {
    "identity": lambda z: z,
    "tanh": np.tanh,
    "relu": lambda z: np.maximum(z, 0.0),
    "sine": np.sin,
    "square": np.square,
}


def sample_cauchy_dag(rng, n_nodes):
    """Random DAG: parents[j] lists the earlier nodes that cause node j.

    Adapted from TabICL's RandomCauchyDAG (https://github.com/soda-inria/tabicl),
    BSD 3-Clause License, Copyright (c) 2025, Soda team @ Inria.
    """
    offset = rng.standard_cauchy()                     # offset added to each pair's score to move edge probs together.
    as_parent = rng.standard_cauchy(n_nodes)           # how strongly each node tends to cause others
    as_child = rng.standard_cauchy(n_nodes)            # how strongly each node tends to be caused
    logits = offset + as_parent[:, None] + as_child[None, :]
    edge_prob = 0.5 * (1 + np.tanh(logits / 2))        # sigmoid, written to avoid overflow
    edges = rng.random((n_nodes, n_nodes)) <= edge_prob # True when random draw for pair at or below pair's prob.
    return [[i for i in range(j) if edges[i, j]] for j in range(n_nodes)] # outer list is child, inner list is parents.


def ancestors(parents, node):
    """Every node with a directed path into `node`, including `node` itself."""
    seen, stack = {node}, [node]
    while stack:
        for p in parents[stack.pop()]:
            if p not in seen: 
                seen.add(p)
                stack.append(p)
    return seen

class CausalGraphPrior:
    """Random structural causal model: noise flows through a random DAG; random nodes become X and y.

    Structure simplified from Hollmann et al. (2025), Nature 637, 319-326; graph sampler from TabICL.
    """
    name = "causal_graph"
    max_features = None     # any number of X columns

    def __init__(self, n_nodes_range=(4, 12), noise_range=(0.01, 0.3), activations=None):
        self.n_nodes_range = n_nodes_range
        self.noise_range = noise_range
        self.activations = activations or ACTIVATIONS

    def sample_graph(self, rng, n_features):
        """Draw a DAG, a target node and n_features feature nodes that share an ancestor with the target."""
        while True:
            n_nodes = int(rng.integers(max(self.n_nodes_range[0], n_features + 1), self.n_nodes_range[1] + 1))
            parents = sample_cauchy_dag(rng, n_nodes)
            target = int(rng.integers(n_nodes))
            others = [i for i in range(n_nodes) if i != target]
            features = [int(i) for i in rng.choice(others, size=n_features, replace=False)]
            target_anc = ancestors(parents, target) # Compute y's ancestors
            if any(ancestors(parents, f) & target_anc for f in features):   # If X and y are related somehow
                return parents, features, target

    def sample_table(self, rng, n_rows, n_features=1, graph=None, activations=None):
        """Return X [n_rows, n_features] and y [n_rows].

        graph: optional (parents, features, target) that fixes the structure (for demonstrations).
        activations: optional {node: activation name} that fixes nodes' activations (for demonstrations).
        """
        parents, features, target = graph or self.sample_graph(rng, n_features) # generate the graph
        noise_sd = log_uniform(rng, *self.noise_range)                          # gen noise
        values = np.empty((n_rows, len(parents)))                               # empty array size of n_rows x n_nodes
        for j, node_parents in enumerate(parents):                              # for every node in parents...
            if not node_parents:                                                # If doesn't have parents, then
                values[:, j] = rng.normal(0, 1, n_rows)                         # root node: n_rows worth of values from mean 0, std 1 
                continue                                                        # otherwise move on with our lives
            weights = rng.normal(0, 1, len(node_parents))                       # make some weights
            bias = rng.normal(0, 1)                                             # and biases
            name = (activations or {}).get(j) or rng.choice(list(self.activations))  # pick an activation
            out = self.activations[name](values[:, node_parents] @ weights + bias) # Perform the matmul (using the columns from parents) + bias and activation
            out = (out - out.mean()) / (out.std() + 1e-8)                       # keep every node at SD 1
            values[:, j] = out + rng.normal(0, noise_sd, n_rows)                # per-row noise
        return values[:, features], values[:, target]                           # return our feature values and our target values.