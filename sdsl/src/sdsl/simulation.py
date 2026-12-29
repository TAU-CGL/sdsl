"""Simulated lidar scans and start poses: the one place that defines them.

Every simulator (examples/, tests/, validation/, and the ROS / Isaac Sim repos) takes its ray
casting, range noise and random poses from here, so a change to the sensor model is made once.

The model keeps the promise SDSL's predicate relies on ("at least k' of the k rays are within
``error_bound`` of the map"), so the true pose survives at every subdivision depth:

  * noise: Gaussian with sigma = error_bound / 3, redrawn beyond +-error_bound. ``error_bound`` is an
    upper bound on the measurement error, and plain Gaussian noise has none: at a fine enough
    subdivision a ray in the tail misses its wall and takes the true voxel with it.
  * poses: a pose is only used if all its rays hit the map (finite range) and none is so short that
    the noise could make it negative. See ``scan_is_valid``.

Only numpy is needed at import time (no compiled core), so the file also loads inside Isaac Sim's
own Python.
"""
import math
import random

import numpy as np

NOISE_CUTOFF = 3.0   # noise never exceeds this many sigmas
MISS_RANGE = 1e9     # measure_distance returns 1e10 when a ray leaves the map


def noise_sigma(error_bound):
    """Sigma whose cut-off (NOISE_CUTOFF sigmas) is exactly ``error_bound``."""
    return error_bound / NOISE_CUTOFF


def range_noise(sigma, size, rng=np.random):
    """Zero-mean Gaussian noise, redrawn where it exceeds NOISE_CUTOFF * sigma."""
    limit = NOISE_CUTOFF * sigma
    noise = np.atleast_1d(rng.normal(0.0, sigma, size=size))
    while True:
        outside = np.abs(noise) > limit
        if not outside.any():
            return noise
        noise[outside] = rng.normal(0.0, sigma, size=int(outside.sum()))


def corrupt_measurements(dists, kk_prime_ratio, error_bound, factor_range=(0.1, 1.0), rng=np.random):
    """Simulated measurements: outliers on a few rays, bounded sensor noise on all of them.

    round((1 - kk_prime_ratio) * k) - 1 rays are scaled by a random factor in ``factor_range``. The
    default only shortens them: an unmapped obstacle can block a ray, never let it pass a wall. An
    outlier is clamped at 0. kk_prime_ratio >= 1 means a noise-free sensor.
    """
    noisy = np.array(dists, dtype=float)
    if kk_prime_ratio >= 1.0:
        return noisy
    n_corrupt = max(0, round((1 - kk_prime_ratio) * len(noisy)) - 1)
    idx = rng.choice(len(noisy), size=n_corrupt, replace=False)
    noisy[idx] *= rng.uniform(*factor_range, size=n_corrupt)
    noisy += range_noise(noise_sigma(error_bound), len(noisy), rng)
    noisy[idx] = np.maximum(noisy[idx], 0.0)
    return noisy


def cast_rays(env, x, y, theta=0.0, n=16):
    """(global ray angles, exact ranges) of n evenly spaced rays, the first along ``theta``."""
    from . import R3
    angles = np.linspace(theta, 2 * np.pi + theta, n, endpoint=False)
    return angles, np.array([env.measure_distance(R3(x, y, a)) for a in angles])


def scan_is_valid(dists, error_bound, max_range=MISS_RANGE):
    """True if every exact range is finite and no noise within ``error_bound`` can make it negative.

    max_range: the sensor's maximum range, beyond which it reports a miss (default: unlimited).
    """
    d = np.asarray(dists, dtype=float)
    return bool(np.all(np.isfinite(d) & (d > error_bound) & (d < min(max_range, MISS_RANGE))))


def pose_is_valid(env, pose, error_bound, n_rays=16, max_range=MISS_RANGE):
    """scan_is_valid for the exact scan taken at ``pose`` = (x, y, theta)."""
    return scan_is_valid(cast_rays(env, *pose, n=n_rays)[1], error_bound, max_range)


def sample_valid_pose(env, error_bound, n_rays=16, rng=random, accept=None, max_tries=100_000):
    """Random (x, y, theta) in free space whose scan is valid; invalid poses are dropped and redrawn.

    rng: anything with uniform(a, b) (the ``random`` module, a numpy Generator, ...).
    accept: optional extra test ``accept(x, y) -> bool``, e.g. a minimum wall clearance.
    """
    bbox = env.bounding_box()
    from . import R3
    for _ in range(max_tries):
        x = float(rng.uniform(bbox.bottom_left[0], bbox.top_right[0]))
        y = float(rng.uniform(bbox.bottom_left[1], bbox.top_right[1]))
        if not env.contains(R3(x, y, 0.0)) or (accept is not None and not accept(x, y)):
            continue
        pose = (x, y, float(rng.uniform(0.0, 2 * math.pi)))
        if pose_is_valid(env, pose, error_bound, n_rays):
            return pose
    raise RuntimeError(f"no pose with a valid scan found in {max_tries} tries")
