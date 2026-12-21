r"""Sampling-coordinate transformations for compact-binary parameters.

Functional, JAX-traceable forward and inverse maps between coordinates that are
convenient to *sample* and the standard parameters the waveform and detector layers
consume. Each map documents its Jacobian so a prior can be stated in either set.

Detector-pair sky frame
-----------------------
For two detectors the data constrain the arrival-time difference tightly and little
else about the sky, so the posterior in (ra, dec) is a thin ring, curved and strongly
correlated with the geocentric time. In a frame whose polar axis is the baseline
between the detectors the ring is a coordinate line:

- ``cos_zenith`` = cosine of the angle between the source direction and the baseline;
  it alone fixes the arrival-time difference.
- ``azimuth`` runs along the ring.
- ``time_det`` is the arrival time at the first detector, which is measured directly,
  in place of the geocentric time, which is not.

The frame is a rigid rotation of the Earth-fixed frame at a fixed sidereal time, and
``time_det`` is a shift of the geocentric time, so the map has unit Jacobian: an
isotropic sky stays isotropic (``azimuth`` uniform on [0, 2 pi), ``cos_zenith`` uniform
on [-1, 1]) and a uniform time prior stays uniform. Only the *edges* of a uniform time
box move, by at most the light travel time from the geocentre to the detector (about
21 ms); a box placed on ``time_det`` is therefore a slightly different prior support
from the same box on ``geocent_time``.

This choice of coordinates follows the cogwheel parametrisation (Roulet et al. 2022)
as used in Alvey et al., arXiv:2612.28780.
"""

import jax.numpy as jnp
import numpy as np

from .detectors import C_SI, Detector


def detector_pair_frame(det_a: Detector, det_b: Detector) -> np.ndarray:
    """Orthonormal basis (rows ``ex, ey, ez``) of the detector-pair frame, Earth-fixed.

    ``ez`` points from ``det_a`` to ``det_b``; ``ex`` is perpendicular to it and to the
    Earth's rotation axis, which fixes the azimuth origin. Undefined for a baseline
    parallel to the rotation axis.
    """
    base = np.asarray(det_b.location, float) - np.asarray(det_a.location, float)
    ez = base / np.linalg.norm(base)
    ex = np.cross(ez, [0.0, 0.0, 1.0])
    norm = np.linalg.norm(ex)
    if norm < 1e-8:
        raise ValueError("detector baseline is parallel to the Earth's rotation axis")
    ex = ex / norm
    return np.stack([ex, np.cross(ez, ex), ez])


def detector_frame_to_equatorial(azimuth, cos_zenith, time_det, det_a, det_b, gmst):
    """Map (azimuth, cos_zenith, time_det) to (ra, dec, geocent_time).

    ``gmst`` is the Greenwich mean sidereal time (radians) at the reference epoch; the
    frame is held fixed at that epoch. Differentiable; unit Jacobian with respect to
    the solid-angle element and time.
    """
    ex, ey, ez = detector_pair_frame(det_a, det_b)
    sin_zenith = jnp.sqrt(jnp.clip(1.0 - cos_zenith**2, 0.0, 1.0))
    cx, cy = sin_zenith * jnp.cos(azimuth), sin_zenith * jnp.sin(azimuth)
    n = [cx * ex[k] + cy * ey[k] + cos_zenith * ez[k] for k in range(3)]
    dec = jnp.arcsin(jnp.clip(n[2], -1.0, 1.0))
    # Earth-fixed direction is (cos dec cos gha, -cos dec sin gha, sin dec), gha = gmst - ra
    ra = jnp.mod(gmst - jnp.arctan2(-n[1], n[0]), 2.0 * jnp.pi)
    loc = np.asarray(det_a.location, float)
    delay = -(loc[0] * n[0] + loc[1] * n[1] + loc[2] * n[2]) / C_SI
    return ra, dec, time_det - delay


def equatorial_to_detector_frame(ra, dec, geocent_time, det_a, det_b, gmst):
    """Inverse of :func:`detector_frame_to_equatorial`; ``azimuth`` is returned in [0, 2 pi)."""
    ex, ey, ez = detector_pair_frame(det_a, det_b)
    gha = gmst - ra
    n = [jnp.cos(dec) * jnp.cos(gha), -jnp.cos(dec) * jnp.sin(gha), jnp.sin(dec)]
    dot = lambda v: v[0] * n[0] + v[1] * n[1] + v[2] * n[2]  # noqa: E731
    azimuth = jnp.mod(jnp.arctan2(dot(ey), dot(ex)), 2.0 * jnp.pi)
    delay = -dot(np.asarray(det_a.location, float)) / C_SI
    return azimuth, dot(ez), geocent_time + delay


def with_detector_frame_sky(log_likelihood, det_a, det_b, gmst):
    """Wrap a log-likelihood over standard names to take the detector-frame sky instead.

    The returned function reads ``sky_azimuth``, ``sky_cos_zenith`` and ``time_det`` from
    its parameter dictionary, adds ``ra``, ``dec`` and ``geocent_time``, and calls
    ``log_likelihood``. Pair it with a prior over the new names, for example
    ``Uniform(0, 2 pi)``, ``Uniform(-1, 1)`` and a uniform time prior.
    """

    def wrapped(params):
        q = dict(params)
        q["ra"], q["dec"], q["geocent_time"] = detector_frame_to_equatorial(
            params["sky_azimuth"], params["sky_cos_zenith"], params["time_det"], det_a, det_b, gmst
        )
        return log_likelihood(q)

    return wrapped
