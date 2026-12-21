"""Return a random permutation of the input vector."""
import numpy as np


def shuffling(x, *, random_state=None):
    """Randomly permute the flattened values of ``x`` and preserve its shape."""
    values = np.asarray(x)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    return values.reshape(-1)[rng.permutation(values.size)].reshape(values.shape)
