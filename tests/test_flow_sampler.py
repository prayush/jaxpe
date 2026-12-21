"""Flow training and global-local sampler tests on multimodal targets.

The acid test: a well-separated Gaussian mixture where a purely local kernel cannot
move between modes, so recovering the correct mode weights requires the flow-driven
global jumps.
"""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpe.core import Gaussian, InferenceProblem, JointPrior, Uniform
from jaxpe.diagnostics import effective_sample_size, split_rhat
from jaxpe.flows import fit_flow, make_flow
from jaxpe.kernels import MALA
from jaxpe.sampler import GlobalLocalConfig, Sampler, laplace_init

SEP = 4.0  # mode separation in units of mode std (modes at +-SEP/2 ... well separated)


def mixture_logp(x):
    """Two isotropic 2-D Gaussians (std 0.5) at (+-2, +-2), weights 0.35 / 0.65."""
    mu = 2.0
    std = 0.5
    log_w = jnp.log(jnp.array([0.35, 0.65]))
    centers = jnp.array([[-mu, -mu], [mu, mu]])
    sq = jnp.sum((x[None, :] - centers) ** 2, axis=-1)
    comps = log_w - sq / (2 * std**2) - 2 * jnp.log(std) - jnp.log(2 * jnp.pi)
    return jax.scipy.special.logsumexp(comps)


def _mode_weight(samples):
    """Fraction of samples in the (+, +) mode."""
    flat = np.asarray(samples).reshape(-1, 2)
    return float(np.mean(flat.sum(axis=1) > 0))


def test_flow_fits_bimodal_data():
    key = jax.random.PRNGKey(0)
    k_data, k_flow, k_fit, k_sample = jax.random.split(key, 4)
    n = 20_000
    comp = jax.random.bernoulli(k_data, 0.65, (n,))
    centers = jnp.where(comp[:, None], 2.0, -2.0) * jnp.ones((n, 2))
    data = centers + 0.5 * jax.random.normal(k_data, (n, 2))

    flow = make_flow(k_flow, 2, flow_layers=6, nn_width=32)
    flow, losses = fit_flow(k_fit, flow, data, n_epochs=12, batch_size=512)
    assert losses[-1] < losses[0], "training did not reduce the loss"

    draws = flow.sample(k_sample, (8000,))
    w = _mode_weight(draws)
    assert 0.5 < w < 0.8, f"flow mode weight {w} (expected ~0.65)"
    # flow density should strongly prefer a mode center over the midpoint
    gap = flow.log_prob(jnp.array([2.0, 2.0])) - flow.log_prob(jnp.array([0.0, 0.0]))
    assert gap > 2.0


def test_global_local_recovers_mixture_weights():
    """MALA alone cannot rebalance chains between modes; the flow moves must."""
    cfg = GlobalLocalConfig(
        n_chains=64,
        n_training_loops=8,
        n_production_loops=6,
        n_local_steps=100,
        n_global_steps=40,
        local_thin=5,
        flow_layers=6,
        nn_width=32,
        n_epochs=6,
        batch_size=512,
    )
    sampler = Sampler(MALA(step_size=0.3), logp_fn=mixture_logp, n_dim=2, config=cfg)
    # start ALL chains in the wrong balance: 90% in the low-weight (-,-) mode
    key = jax.random.PRNGKey(1)
    k0, k1, krun = jax.random.split(key, 3)
    comp = jax.random.bernoulli(k0, 0.1, (cfg.n_chains,))
    x0 = jnp.where(comp[:, None], 2.0, -2.0) + 0.3 * jax.random.normal(
        k1, (cfg.n_chains, 2)
    )

    res = sampler.run(krun, x0=x0)

    w = _mode_weight(res.samples)
    assert abs(w - 0.65) < 0.08, f"mode weight {w}, expected 0.65"
    assert (
        max(res.global_acceptance[-3:]) > 0.2
    ), f"global acceptance too low: {res.global_acceptance}"
    rhat = split_rhat(res.samples)
    assert np.all(rhat < 1.15), f"R-hat {rhat}"
    ess = effective_sample_size(res.samples)
    assert np.all(ess > 200), f"ESS {ess}"

    # moments of the mixture: mean = (0.3*2, 0.3*2) = (0.6, 0.6), var = 0.25 + (1-0.09)*4
    flat = res.flat()
    np.testing.assert_allclose(flat.mean(0), [0.6, 0.6], atol=0.15)
    np.testing.assert_allclose(flat.var(0), 0.25 + 0.91 * 4.0, rtol=0.1)


def test_sampler_with_problem_physical_output():
    """Problem-based path: bounded prior, unimodal likelihood; physical samples in bounds."""
    prior = JointPrior(
        {"a": Uniform(low=0.0, high=10.0), "b": Gaussian(mu=0.0, sigma=2.0)}
    )
    problem = InferenceProblem(
        prior=prior,
        log_likelihood=lambda p: (
            -0.5 * ((p["a"] - 3.0) / 0.2) ** 2 - 0.5 * ((p["b"] - 1.0) / 0.3) ** 2
        ),
    )
    cfg = GlobalLocalConfig(
        n_chains=32,
        n_training_loops=5,
        n_production_loops=3,
        n_local_steps=80,
        n_global_steps=20,
        flow_layers=4,
        nn_width=24,
        n_epochs=5,
        batch_size=512,
    )
    sampler = Sampler(MALA(step_size=0.2), problem=problem, config=cfg)
    res = sampler.run(jax.random.PRNGKey(2))
    phys = sampler.to_physical(res.samples).reshape(-1, 2)

    assert np.all(phys[:, 0] > 0.0) and np.all(phys[:, 0] < 10.0)
    assert abs(phys[:, 0].mean() - 3.0) < 0.1
    assert abs(phys[:, 1].mean() - 1.0) < 0.15


def test_laplace_init_recovers_gaussian_covariance_and_floors_flat_directions():
    """On a Gaussian posterior the returned scale is the Cholesky factor of its covariance;
    a direction with curvature below the floor gets the floor's scale."""
    cov_like = np.array([[0.04, 0.012], [0.012, 0.01]])
    prec = jnp.asarray(np.linalg.inv(cov_like))
    mu = jnp.asarray([0.3, -0.2, 0.0])

    def log_like(p):
        d = jnp.stack([p["a"], p["b"]]) - mu[:2]
        return -0.5 * d @ prec @ d  # no dependence on "c"

    # unit Gaussian priors: unconstrained coordinates equal physical ones, the posterior
    # precision is prec + 1 in (a, b), and "c" has curvature 1 from the prior alone
    problem = InferenceProblem(JointPrior({n: Gaussian(0.0, 1.0) for n in "abc"}), log_like)
    cov_post = np.linalg.inv(np.asarray(prec) + np.eye(2))
    y_ref = jnp.asarray(np.append(cov_post @ np.asarray(prec) @ np.asarray(mu[:2]), 0.0))

    x0, scale = laplace_init(jax.random.PRNGKey(0), problem, 4000, y_ref, inflate=2.0, min_curvature=4.0)
    full = np.asarray(scale @ scale.T)
    np.testing.assert_allclose(full[:2, :2], cov_post, rtol=1e-6)
    np.testing.assert_allclose(full[2, 2], 0.25, rtol=1e-6)  # curvature 1 raised to the floor of 4
    np.testing.assert_allclose(np.triu(np.asarray(scale), 1), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.cov(np.asarray(x0).T)[:2, :2], 4.0 * cov_post, rtol=0.1)
    np.testing.assert_allclose(np.mean(np.asarray(x0), axis=0), y_ref, atol=0.05)


def _step_size_after_warmup(cfg, start=1e-3):
    """Final HMC step size on a 4-D unit Gaussian after an adaptation-only run."""
    from jaxpe.kernels import HMC

    problem = InferenceProblem(
        JointPrior({n: Uniform(-50.0, 50.0) for n in "abcd"}),
        lambda p: -0.5 * sum(p[n] ** 2 for n in "abcd"),
    )
    x0 = jax.vmap(problem.prior.to_unconstrained)(
        jax.random.normal(jax.random.PRNGKey(1), (64, 4))
    )
    sampler = Sampler(HMC(step_size=start, n_leapfrog=5), problem=problem, config=cfg)
    res = sampler.run(jax.random.PRNGKey(0), x0=x0)
    return float(res.kernel.step_size), res


def test_adapt_step_every_converges_where_one_update_per_loop_cannot():
    """Same gradient budget; per-segment updates reach the target acceptance, one update
    per loop cannot grow the step size fast enough (each update is at most a factor e^0.35)."""
    base = dict(
        n_chains=64, n_prelim_loops=4, n_training_loops=0, n_production_loops=1,
        n_local_steps=100, local_thin=5, adapt_scale=False, use_global=False,
    )
    eps_loop, res_loop = _step_size_after_warmup(GlobalLocalConfig(**base))
    eps_seg, res_seg = _step_size_after_warmup(GlobalLocalConfig(adapt_step_every=5, **base))
    assert eps_loop < 1e-3 * np.exp(0.35 * 4) * 1.0001  # bounded by four updates
    assert res_loop.local_acceptance[-1] > 0.95  # still far too small a step
    assert eps_seg > 10 * eps_loop  # the posterior width in unconstrained coordinates is 0.04
    assert 0.45 < res_seg.local_acceptance[-1] < 0.85  # near the 0.65 HMC target
    assert res_seg.samples.shape == res_loop.samples.shape


def test_adapt_step_every_is_validated_and_preset_builds():
    import pytest

    with pytest.raises(ValueError, match="adapt_step_every"):
        GlobalLocalConfig(n_local_steps=100, local_thin=5, adapt_step_every=7)
    with pytest.raises(ValueError, match="adapt_step_every"):
        GlobalLocalConfig(n_local_steps=100, local_thin=5, adapt_step_every=30)
    cfg = GlobalLocalConfig.short_adaptation(n_chains=500)
    assert (cfg.n_prelim_loops, cfg.n_training_loops, cfg.n_local_steps, cfg.n_chains) == (30, 20, 20, 500)
    assert GlobalLocalConfig().adapt_step_every is None  # default behaviour unchanged


def test_global_block_matches_step_by_step_independence_mh():
    """The batched jump block must reproduce the plain step-by-step independence sampler."""
    from jaxpe.sampler.global_local import _global_block

    n_chains, n_dim, n_steps = 64, 2, 7
    k_flow, k_x, k_run = jax.random.split(jax.random.PRNGKey(3), 3)
    flow = make_flow(k_flow, n_dim, flow_layers=2, nn_width=16)
    logp_fn = lambda x: -0.5 * jnp.sum((x - 0.3) ** 2)
    x = jax.random.normal(k_x, (n_chains, n_dim))
    log_prob = jax.vmap(logp_fn)(x)

    x_ref, lp_ref, log_q = x, log_prob, jax.vmap(flow.log_prob)(x)
    xs_ref, n_acc = [], 0.0
    for key in jax.random.split(k_run, n_steps):
        k_prop, k_acc = jax.random.split(key)
        y = flow.sample(k_prop, (n_chains,))
        log_q_y, log_p_y = jax.vmap(flow.log_prob)(y), jax.vmap(logp_fn)(y)
        accept = jnp.log(jax.random.uniform(k_acc, (n_chains,))) < jnp.minimum(
            log_p_y - lp_ref + log_q - log_q_y, 0.0
        )
        x_ref = jnp.where(accept[:, None], y, x_ref)
        lp_ref = jnp.where(accept, log_p_y, lp_ref)
        log_q = jnp.where(accept, log_q_y, log_q)
        xs_ref.append(x_ref)
        n_acc += float(jnp.mean(accept))

    x_new, lp_new, xs, lps, acc = _global_block(flow, k_run, x, log_prob, logp_fn, n_steps)
    assert 0.0 < n_acc / n_steps < 1.0  # the comparison exercises both branches
    np.testing.assert_allclose(xs, jnp.stack(xs_ref), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x_new, x_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lp_new, lp_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(acc), n_acc / n_steps, rtol=1e-6)


def test_single_precision_flow_and_reuse_of_compiled_code():
    """A float32 flow returns default-precision samples and densities, trains, and two
    flows of one architecture share their non-array parts (so compiled code is reused)."""
    import equinox as eqx

    key = jax.random.PRNGKey(0)
    data = np.random.default_rng(0).normal(size=(2048, 2)) * [1.0, 3.0] + [2.0, -1.0]
    flow = make_flow(key, 2, flow_layers=2, nn_width=16, dtype="float32")
    leaves = jax.tree_util.tree_leaves(eqx.filter(flow.flow, eqx.is_inexact_array))
    assert all(leaf.dtype == jnp.float32 for leaf in leaves)

    flow, losses = fit_flow(key, flow, data, n_epochs=8, batch_size=256)
    assert losses[-1] < losses[0]
    y = flow.sample(key, (4000,))
    log_q = jax.vmap(flow.log_prob)(y)
    assert y.dtype == log_q.dtype == flow.std.dtype
    assert bool(jnp.all(jnp.isfinite(log_q)))
    np.testing.assert_allclose(np.asarray(y).mean(0), [2.0, -1.0], atol=0.3)

    other = make_flow(jax.random.PRNGKey(1), 2, flow_layers=2, nn_width=16, dtype="float32")
    static = lambda f: eqx.partition(f.flow, eqx.is_array)[1]
    assert eqx.tree_equal(static(flow), static(other))


def test_reseed_strays_moves_only_chains_far_below_the_median():
    from jaxpe.sampler.global_local import _reseed_strays

    x = jnp.arange(12.0).reshape(6, 2)
    log_prob = jnp.asarray([-1.0, -2.0, -60.0, -1.5, jnp.nan, -0.5])
    x_new, lp_new, n = _reseed_strays(jax.random.PRNGKey(0), x, log_prob, below=30.0)
    assert n == 2
    good = [0, 1, 3, 5]
    np.testing.assert_array_equal(x_new[jnp.asarray(good)], x[jnp.asarray(good)])
    for bad in (2, 4):
        match = [g for g in good if np.array_equal(x_new[bad], x[g])]
        assert len(match) == 1 and float(lp_new[bad]) == float(log_prob[match[0]])
    # nothing to do, and nothing sensible to do when every chain is below
    assert _reseed_strays(jax.random.PRNGKey(0), x, log_prob[jnp.asarray(good + [0, 1])], 30.0)[2] == 0
