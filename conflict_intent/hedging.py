"""Task 4 (ours): two other ways for MPPI to hedge over the predicted branches.

The kit's cost (mppi.separation_cost) is the expectation over branches:
    sum over intruders j and branches k of  w[j, k] * penalty(d[j, k]).
Both alternatives keep that function and only change the weights w.
"""
import jax
import jax.numpy as jnp

from .mppi import separation_cost

PLAUSIBLE = 0.1      # worst case: branches below this probability are ignored


def most_likely_cost(d, w):
    """All the weight on the most probable branch: no hedging."""
    return separation_cost(d, jax.nn.one_hot(jnp.argmax(w, axis=-1), 3))


def worst_case_cost(d, w):
    """All the weight on the closest plausible branch. The penalty decreases with the
    distance, so the closest branch is the one with the largest penalty."""
    d_plausible = jnp.where(w > PLAUSIBLE, d, jnp.inf)
    return separation_cost(d, jax.nn.one_hot(jnp.argmin(d_plausible, axis=-1), 3))
