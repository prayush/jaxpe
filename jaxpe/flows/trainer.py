r"""Maximum-Likelihood Training for Normalizing Flows.

During the training phase of the Global-Local sampler, we continually update the
Normalizing Flow to match the empirical distribution of the MCMC samples.

Motivation & Math
-----------------
A Normalizing Flow constructs a highly complex probability distribution $q_\phi(\mathbf{x})$
by applying a sequence of invertible, differentiable transformations $f_\phi$ to a simple
base distribution (e.g., a standard multivariate normal $p(\mathbf{z})$). By the change
of variables formula, the density of the flow is:
$$ q_\phi(\mathbf{x}) = p(f_\phi^{-1}(\mathbf{x})) \left| \det \frac{\partial f_\phi^{-1}(\mathbf{x})}{\partial \mathbf{x}} \right| $$

To bridge the isolated modes of a gravitational-wave posterior, we train the flow to
emulate the exact target geometry. We do this by minimizing the Kullback-Leibler (KL)
divergence from the empirical MCMC sample distribution to the flow distribution, which
is mathematically equivalent to maximizing the log-likelihood of the buffered samples:
$$ \mathcal{L}(\phi) = \frac{1}{N} \sum_{i=1}^N \log q_\phi(\mathbf{x}_i) $$

By minimizing this negative log-likelihood loss using stochastic gradient descent
(Adam), the flow learns to place high probability mass exactly where the MCMC chains
have explored, establishing a global, data-driven proposal for Metropolis-Hastings
that satisfies detailed balance.
"""

from functools import lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .interface import flow_log_prob


@lru_cache(maxsize=None)
def _adam(learning_rate: float):
    """One optimizer object per learning rate.

    ``_step`` is compiled per distinct static argument, and a freshly built
    ``optax.adam`` is a new object every time, so building it inside ``fit_flow``
    recompiled it on every call.
    """
    return optax.adam(learning_rate)


def _step_impl(flow_params, flow_static, opt_state, optimizer, loss_sum, batch):
    """One Adam step on a batch of shape (batch_size, n_dim)."""

    def loss_fn(params):
        flow = eqx.combine(params, flow_static)
        return -jnp.mean(jax.vmap(lambda z: flow_log_prob(flow, z))(batch))

    loss, grads = eqx.filter_value_and_grad(loss_fn)(flow_params)
    updates, opt_state = optimizer.update(grads, opt_state, flow_params)
    return eqx.apply_updates(flow_params, updates), opt_state, loss_sum + loss


# Compiled per batch shape, not per number of batches, so a replay buffer that grows
# from one fit to the next does not trigger a recompile.
_step = eqx.filter_jit(_step_impl)


# Number of consecutive Adam steps run inside one compiled call by ``_steps``.
_STEPS_PER_CALL = 16


@eqx.filter_jit
def _steps(flow_params, flow_static, opt_state, optimizer, loss_sum, batches):
    """``_STEPS_PER_CALL`` Adam steps on batches of shape (k, batch_size, n_dim).

    The same updates as ``k`` calls of ``_step``, as one ``lax.scan``: for a small flow
    the cost of a step is dominated by the call into compiled code, not by the
    arithmetic. Compiled per (k, batch shape); ``fit_flow`` always passes the same k and
    runs any remainder through ``_step``, so a growing buffer still never recompiles.
    """

    def body(carry, batch):
        params, state, total = carry
        return _step_impl(params, flow_static, state, optimizer, total, batch), None

    (flow_params, opt_state, loss_sum), _ = jax.lax.scan(
        body, (flow_params, opt_state, loss_sum), batches
    )
    return flow_params, opt_state, loss_sum


def fit_flow(
    key,
    proposal,
    samples,
    n_epochs: int = 8,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
):
    """
    Fit ``proposal`` to ``samples`` of shape (n_samples, n_dim) by maximum likelihood.

    The MCMC samples are used to recompute the affine whitening constants (mean and standard
    deviation). The data is then whitened, batched, and the spline flow's parameters are
    updated using the Adam optimizer to minimize the negative log-likelihood.

    Parameters
    ----------
    key : jax.random.PRNGKey
        PRNG key; seeds the NumPy generator that shuffles the batches.
    proposal : FlowProposal
        The initial un-trained (or partially trained) flow.
    samples : jax.Array
        A buffer of MCMC samples of shape (n_samples, n_dim).
    n_epochs : int, default=8
        Number of full passes over the sample buffer.
    batch_size : int, default=1024
        Batch size for gradient descent.
    learning_rate : float, default=1e-3
        Learning rate for the Adam optimizer.

    Returns
    -------
    tuple[FlowProposal, list]
        The trained flow proposal and a list of the mean loss per epoch.
    """
    # Whitening, shuffling and batching are done on the host with NumPy: as JAX
    # operations each would be recompiled for every new buffer length, which costs far
    # more than the fit while the replay buffer is still filling.
    samples = np.asarray(samples)
    mean = samples.mean(axis=0)
    std = np.maximum(samples.std(axis=0), 1e-8)
    flow_dtype = jax.tree_util.tree_leaves(
        eqx.filter(proposal.flow, eqx.is_inexact_array)
    )[0].dtype
    z = ((samples - mean) / std).astype(flow_dtype)
    proposal = eqx.tree_at(
        lambda p: (p.mean, p.std), proposal, (jnp.asarray(mean), jnp.asarray(std))
    )

    n = z.shape[0]
    batch_size = min(batch_size, n)
    n_batches = n // batch_size

    optimizer = _adam(float(learning_rate))
    flow_params, flow_static = eqx.partition(proposal.flow, eqx.is_inexact_array)
    opt_state = optimizer.init(flow_params)
    rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel())

    losses = []
    for _ in range(n_epochs):
        perm = rng.permutation(n)[: n_batches * batch_size]
        loss_sum = jnp.zeros((), z.dtype)
        batches = z[perm].reshape(n_batches, batch_size, -1)
        n_scanned = (n_batches // _STEPS_PER_CALL) * _STEPS_PER_CALL
        for i in range(0, n_scanned, _STEPS_PER_CALL):
            flow_params, opt_state, loss_sum = _steps(
                flow_params, flow_static, opt_state, optimizer, loss_sum,
                batches[i : i + _STEPS_PER_CALL],
            )
        for batch in batches[n_scanned:]:
            flow_params, opt_state, loss_sum = _step(
                flow_params, flow_static, opt_state, optimizer, loss_sum, batch
            )
        losses.append(float(loss_sum) / n_batches)

    flow = eqx.combine(flow_params, flow_static)
    return eqx.tree_at(lambda p: p.flow, proposal, flow), losses
