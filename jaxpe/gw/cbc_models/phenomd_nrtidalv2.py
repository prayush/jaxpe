r"""IMRPhenomD_NRTidalv2: aligned-spin binary neutron stars.

The binary-black-hole model IMRPhenomD with the NRTidalv2 corrections of Dietrich et al.,
Phys. Rev. D 100, 044003 (2019), arXiv:1905.06011:

$$ h(f) = A_P(f)\,\big[A_{\rm BBH}(f) + A_T(f)\big]\,
   e^{-i[\Psi_{\rm BBH}(f) + \psi_T(f) + \psi_{SS}(f)]} $$

- $\psi_T$: closed-form tidal phase, a Pade approximant in $x = (\pi M f)^{2/3}$ scaled by
  the effective tidal coupling $\kappa^T_{\rm eff}$ (their Eq. 8);
- $A_T$: tidal amplitude correction;
- $\psi_{SS}$: spin-induced quadrupole and octupole phase terms at 2PN, 3PN and 3.5PN, with
  the quadrupole and octupole parameters taken from the tidal deformabilities through
  universal relations (minus their black-hole values, which IMRPhenomD already contains);
- $A_P$: Planck taper that switches the waveform off between the merger frequency and 1.2
  times it.

Ported from ripple (``ripplegw.waveforms.IMRPhenomD_NRTidalv2``, MIT licence, Coogan,
Edwards, Wouters et al.), which follows LALSimulation's ``LALSimNRTunedTides.c`` and
``LALSimUniversalRelations.c``; checked against LALSimulation in the tests. The Planck
taper is from gwfast. Differences from ripple: the universal relations are written with
``where`` and guarded arguments so that gradients stay finite at $\Lambda = 0$, and the
component tidal deformabilities are always the inputs.

Parameters beyond those of :class:`IMRPhenomD`: ``lambda_1``, ``lambda_2`` (dimensionless
tidal deformabilities of the heavier and the lighter star).
"""

import jax
import jax.numpy as jnp

from ..waveform import MPC_SI, MRSUN_SI, MTSUN_SI as MTSUN
from .base import FrequencyDomainModel
from .phenomd import Mc_eta_to_ms, _amp_phase_IMRPhenomD, get_coeffs

PI = jnp.pi


def _universal_relation(coeffs, x):
    """Quartic polynomial with coefficients from the constant term upwards."""
    return coeffs[0] + x * (coeffs[1] + x * (coeffs[2] + x * (coeffs[3] + x * coeffs[4])))


def quadrupole_octupole_parameters(lam):
    """Spin-induced quadrupole and octupole parameters from the tidal deformability.

    Universal relations of LALSimUniversalRelations.c. Below ``lam = 1`` LALSimulation
    replaces the quadrupole relation by a cubic that tends to the black-hole value 1 and
    joins the relation with two continuous derivatives.
    """
    low = lam < 1.0
    quad_low = 1.0 + lam * (
        0.427688866723244 + lam * (-0.324336526985068 + lam * 0.1107439432180572)
    )
    log_lam = jnp.log(jnp.where(low, 1.0, lam))  # guarded: the branch is unused when low
    log_quad_high = _universal_relation(
        (0.1940, 0.09163, 0.04812, -4.283e-3, 1.245e-4), log_lam
    )
    log_quad = jnp.where(low, jnp.log(quad_low), log_quad_high)
    log_oct = _universal_relation((0.003131, 2.071, -0.7152, 0.2458, -0.03309), log_quad)
    return jnp.exp(log_quad), jnp.exp(log_oct)


def effective_tidal_coupling(m1, m2, lambda1, lambda2):
    """kappa^T_eff, Eq. (8) of the NRTidalv2 paper."""
    M = m1 + m2
    X1, X2 = m1 / M, m2 / M
    return (3.0 / 13.0) * (
        (1.0 + 12.0 * X2 / X1) * X1**5 * lambda1
        + (1.0 + 12.0 * X1 / X2) * X2**5 * lambda2
    )


@jax.custom_jvp
def planck_taper(f, f_merger):
    """1 below ``f_merger``, 0 above ``1.2 f_merger``, smooth in between."""
    y, yp = f_merger, 1.2 * f_merger
    inside = (f > y) & (f < yp)
    fs = jnp.where(inside, f, 1.1 * y)  # guarded argument: no division by zero
    mid = 1.0 - 1.0 / (jnp.exp((yp - y) / (fs - y) + (yp - y) / (fs - yp)) + 1.0)
    return jnp.where(f <= y, 1.0, jnp.where(f >= yp, 0.0, mid))


@planck_taper.defjvp
def _planck_taper_jvp(primals, tangents):
    # Derivative with respect to the merger frequency only: frequencies are data.
    f, y = primals
    _, y_dot = tangents
    a = 1.2
    yp = a * y
    inside = (f > y) & (f < yp)
    fs = jnp.where(inside, f, 1.1 * y)
    e = jnp.exp((yp - y) / (fs - y) + (yp - y) / (fs - yp))
    d = (
        e
        * (
            (a - 1.0) / (fs - y)
            + (a - 1.0) / (fs - yp)
            + (yp - y) / (fs - y) ** 2
            + a * (yp - y) / (fs - yp) ** 2
        )
        / (e + 1.0) ** 2
    )
    d = jnp.where(inside, jnp.nan_to_num(d), 0.0)
    return planck_taper(f, y), d * y_dot


def merger_frequency(m1, m2, kappa):
    """Merger frequency in Hz (fit of the NRTidalv2 paper), for m1 >= m2 in solar masses."""
    num = 1.0 + 3.35411203e-2 * kappa + 4.31460284e-5 * kappa**2
    den = 1.0 + 7.54224145e-2 * kappa + 2.23626859e-4 * kappa**2
    m_omega = 0.3586 * jnp.sqrt(m2 / m1) * num / den
    return m_omega / ((m1 + m2) * MTSUN) / (2.0 * PI)


def tidal_phase(x, m1, m2, kappa):
    """NRTidalv2 tidal phase psi_T(x), x = (pi M f)^(2/3)."""
    M = m1 + m2
    X1, X2 = m1 / M, m2 / M
    x32 = x**1.5
    x52 = x**2.5
    num = (
        1.0
        - 12.615214237993088 * x
        + 19.0537346970349 * x32
        - 21.166863146081035 * x**2
        + 90.55082156324926 * x52
        - 60.25357801943598 * x**3
    )
    den = 1.0 - 15.111207827736678 * x + 22.195327350624694 * x32 + 8.064109635305156 * x**2
    return -kappa * 2.4375 / (X1 * X2) * x52 * num / den


def tidal_amplitude(x, m1, m2, kappa, distance_mpc):
    """NRTidalv2 tidal amplitude correction, in the normalisation of IMRPhenomD's amplitude."""
    M = m1 + m2
    poly = (1.0 + 4.157407407407407 * x + 2519.111111111111 * x**2.89) / (
        1.0 + 13477.8073677 * x**4
    )
    amp0 = 2.0 * jnp.sqrt(5.0 / (64.0 * PI)) * M * MRSUN_SI * M * MTSUN / (distance_mpc * MPC_SI)
    return -9.0 * kappa * x**3.25 * poly * amp0 * 2.0 * jnp.sqrt(PI / 5.0)


def spin_induced_phase(x, m1, m2, chi1, chi2, lambda1, lambda2):
    """Spin-induced quadrupole (2PN, 3PN, 3.5PN) and octupole (3.5PN) phase terms."""
    M = m1 + m2
    eta = m1 * m2 / M**2
    X1, X2 = m1 / M, m2 / M
    X1sq, X2sq = X1 * X1, X2 * X2
    c1sq, c2sq = chi1 * chi1, chi2 * chi2
    q1, o1 = quadrupole_octupole_parameters(lambda1)
    q2, o2 = quadrupole_octupole_parameters(lambda2)
    q1, q2, o1, o2 = q1 - 1.0, q2 - 1.0, o1 - 1.0, o2 - 1.0  # black-hole part is in PhenomD

    ss_2 = -50.0 * q1 * c1sq * X1sq - 50.0 * q2 * c2sq * X2sq
    ss_3 = (5.0 / 84.0) * (
        (9407.0 + 8218.0 * X1 - 2016.0 * X1sq) * q1 * X1sq * c1sq
        + (9407.0 + 8218.0 * X2 - 2016.0 * X2sq) * q2 * X2sq * c2sq
    )
    ss_3p5 = -400.0 * PI * (q1 * c1sq * X1sq + q2 * c2sq * X2sq)
    sss_3p5 = (
        10.0 * ((X1sq + 308.0 / 3.0 * X1) * chi1 + (X2sq - 89.0 / 3.0 * X2) * chi2) * q1 * X1sq * c1sq
        + 10.0 * ((X2sq + 308.0 / 3.0 * X2) * chi2 + (X1sq - 89.0 / 3.0 * X1) * chi1) * q2 * X2sq * c2sq
        - 440.0 * o1 * X1 * X1sq * c1sq * chi1
        - 440.0 * o2 * X2 * X2sq * c2sq * chi2
    )
    return 3.0 / (128.0 * eta) * (ss_2 / jnp.sqrt(x) + ss_3 * jnp.sqrt(x) + (ss_3p5 + sss_3p5) * x)


def gen_IMRPhenomD_NRTidalv2(f, params, f_ref: float, taper: bool = True):
    """Face-on strain h0(f). ``params = [Mchirp, eta, chi1, chi2, lambda1, lambda2, D, tc, phic]``."""
    m1, m2 = Mc_eta_to_ms(jnp.stack([params[0], params[1]]))
    chi1, chi2, lambda1, lambda2 = params[2], params[3], params[4], params[5]
    theta_bbh = jnp.stack([m1, m2, chi1, chi2])
    theta_extrinsic = jnp.stack([params[6], params[7], params[8]])
    amp, psi = _amp_phase_IMRPhenomD(f, theta_bbh, theta_extrinsic, get_coeffs(theta_bbh), f_ref)

    x = (PI * (m1 + m2) * MTSUN * f) ** (2.0 / 3.0)
    kappa = effective_tidal_coupling(m1, m2, lambda1, lambda2)
    amp = amp + tidal_amplitude(x, m1, m2, kappa, params[6])
    psi = psi + tidal_phase(x, m1, m2, kappa) + spin_induced_phase(x, m1, m2, chi1, chi2, lambda1, lambda2)
    if taper:
        amp = amp * planck_taper(f, merger_frequency(m1, m2, kappa))
    return amp * jnp.exp(-1j * psi)


class IMRPhenomD_NRTidalv2(FrequencyDomainModel):
    """IMRPhenomD with NRTidalv2 tidal corrections (see the module docstring)."""

    is_fd = True

    def __init__(self, f_ref: float = 20.0, taper: bool = True):
        self.f_ref = f_ref
        self.taper = taper

    def __call__(self, params: dict, freqs: jax.Array):
        q = params["mass_ratio"]
        eta = q / (1.0 + q) ** 2
        arr = jnp.stack(
            [
                params["chirp_mass"],
                eta,
                params.get("spin1z", jnp.zeros(())),
                params.get("spin2z", jnp.zeros(())),
                params["lambda_1"],
                params["lambda_2"],
                params["luminosity_distance"],
                params["geocent_time"],
                params["phase"],
            ]
        )
        safe_freqs = jnp.where(freqs == 0.0, 1e-5, freqs)
        h0 = gen_IMRPhenomD_NRTidalv2(safe_freqs, arr, self.f_ref, taper=self.taper)
        cos_iota = jnp.cos(params["inclination"])
        return h0 * (0.5 * (1.0 + cos_iota**2)), -1j * h0 * cos_iota
