"""Normalizing Flow Proposal Distribution (wraps flowjax).

A Normalizing Flow constructs a complex probability distribution by transforming a
simple base distribution (like a standard Normal) through a sequence of invertible,
differentiable mappings (bijections).

Motivation & Math
-----------------
Let $z \sim \mathcal{N}(0, I)$ be a sample from the base distribution. We apply a
bijective function $f_\phi: Z \to X$. The probability density of the transformed
variable $x = f_\phi(z)$ is given by the change of variables formula:
$$ p(x) = p(z) \left| \det \left( \\frac{\partial f_\phi^{-1}(x)}{\partial x} \right) \right| $$

Here we use a Rational-Quadratic Spline (RQS) coupling flow. The spline maps
intervals to intervals monotonically. Because splines act on bounded intervals (e.g., [-5, 5]),
we first standardize the MCMC chain samples (affine whitening) so they fit nicely within
the flow's domain, and then un-standardize on the way out.

Implementation Details
----------------------
``FlowProposal`` bundles the underlying flow with its whitening constants (mean and std).
It exposes only two key methods needed by the MH kernel and the trainer:
1. ``log_prob(y)``: Computes the log-density of a sample $y$.
2. ``sample(key, shape)``: Draws samples from the flow.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import AbstractDistribution, Normal
from flowjax.flows import coupling_flow


def _typed_key(key):
    """flowjax requires new-style typed PRNG keys; accept raw uint32 keys too."""
    if not jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        key = jax.random.wrap_key_data(key)
    return key


def _flow_dtype(flow):
    """Floating-point type of the flow's parameters."""
    return jax.tree_util.tree_leaves(eqx.filter(flow, eqx.is_inexact_array))[0].dtype


_STATIC_PARTS: dict = {}  # architecture -> non-array parts of the first flow built


def _x64_off():
    """Context manager that switches 64-bit types off (name differs across JAX versions)."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(False)
    from jax.experimental import disable_x64

    return disable_x64()


class FlowProposal(eqx.Module):
    """A flow with its whitening constants.

    The flow may hold its parameters in a lower precision than the samples (see
    ``make_flow(dtype=...)``): whitened inputs are cast to the flow's precision and its
    outputs cast back, so callers always see the precision of ``mean``/``std``.
    """

    flow: AbstractDistribution
    mean: jax.Array  # (n_dim,) whitening constants for the training data
    std: jax.Array  # (n_dim,)

    def log_prob(self, y):
        z = ((y - self.mean) / self.std).astype(_flow_dtype(self.flow))
        log_q = flow_log_prob(self.flow, z).astype(self.std.dtype)
        return log_q - jnp.sum(jnp.log(self.std))

    def sample(self, key, shape=()):
        if _flow_dtype(self.flow) == jnp.float32:
            with _x64_off():
                z = self.flow.sample(_typed_key(key), shape)
        else:
            z = self.flow.sample(_typed_key(key), shape)
        return self.mean + self.std * z.astype(self.std.dtype)


def flow_log_prob(flow, z):
    """``flow.log_prob(z)`` evaluated in the flow's own precision.

    For a single-precision flow the call is traced with 64-bit types switched off:
    flowjax creates constants in the JAX default precision while it evaluates, and with
    x64 enabled those promote the whole computation back to double.
    """
    if _flow_dtype(flow) == jnp.float32:
        with _x64_off():
            return flow.log_prob(z)
    return flow.log_prob(z)


def make_flow(
    key,
    n_dim: int,
    flow_layers: int = 8,
    knots: int = 8,
    interval: float = 5.0,
    nn_width: int = 64,
    nn_depth: int = 1,
    dtype=None,
) -> FlowProposal:
    """RQ-spline coupling flow over whitened unconstrained coordinates.

    ``dtype`` sets the precision of the flow's parameters and arithmetic (default: the
    JAX default, double when x64 is enabled). ``"float32"`` makes sampling, density
    evaluation and training run in single precision while the whitening constants and
    everything the caller sees stay in the default precision. The Metropolis-Hastings
    correction uses the density the flow reports, so the only approximation is the
    single-precision round trip between a drawn sample and its re-evaluated density.
    """
    def build():
        return coupling_flow(
            key,
            base_dist=Normal(jnp.zeros(n_dim)),
            transformer=RationalQuadraticSpline(knots=knots, interval=interval),
            flow_layers=flow_layers,
            nn_width=nn_width,
            nn_depth=nn_depth,
        )

    if dtype is None:
        flow = build()
    elif jnp.dtype(dtype) == jnp.float32:
        # Built with 64-bit types switched off, so that every array the flow creates,
        # including the templates flowjax uses to rebuild each layer's spline from the
        # conditioner output, is single precision. Casting the parameters of a flow
        # built in double precision is not enough: those templates promote the
        # arithmetic back to double.
        with _x64_off():
            flow = build()
    else:
        raise ValueError(f"dtype must be None or float32, got {dtype!r}")
    # flowjax stores freshly created functions inside every flow it builds, so two flows
    # of the same architecture differ in their non-array parts and anything compiled for
    # one is recompiled for the other (measured: 6.7 s for the sampler's jump block on
    # every run). The non-array parts of the first flow of each architecture are reused.
    arch = (n_dim, flow_layers, knots, interval, nn_width, nn_depth, str(dtype))
    arrays, static = eqx.partition(flow, eqx.is_array)
    flow = eqx.combine(arrays, _STATIC_PARTS.setdefault(arch, static))
    return FlowProposal(flow=flow, mean=jnp.zeros(n_dim), std=jnp.ones(n_dim))
