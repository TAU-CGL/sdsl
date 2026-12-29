"""sdsl.simulation: bounded noise, valid poses, and the guarantee they buy (truth never eliminated)."""
import math
import random
from pathlib import Path

import numpy as np
import pytest

import sdsl
from sdsl import simulation as sim
from sdsl.loaders.load_pgm_map import load_pgm_map

SLAM = Path(__file__).parent.parent / "resources/maps/2d/slam"
KK, EB, DEPTH = 0.7, 0.015, 10   # demo_movement.py


def load_env(yaml):
    pgm = load_pgm_map(str(SLAM / yaml))
    return sdsl.Env_2D_PGM(pgm.grid, pgm.resolution, pgm.origin_x, pgm.origin_y, pgm.occupied_thresh, pgm.negate)


@pytest.fixture(scope="module")
def apt():
    return load_env("apt_20250913_1449/my_map.yaml")


def test_noise_is_bounded_and_gaussian():
    n = sim.range_noise(0.005, 200_000, np.random.default_rng(0))
    assert np.abs(n).max() <= 0.015
    assert n.mean() == pytest.approx(0.0, abs=1e-4)
    assert n.std() == pytest.approx(0.005, rel=0.03)
    assert not sim.range_noise(0.0, 5).any()


def test_corrupt_measurements():
    rng = np.random.default_rng(1)
    clean = np.linspace(0.02, 5.0, 16)
    for _ in range(2000):
        m = sim.corrupt_measurements(clean, KK, EB, rng=rng)
        assert (m >= 0).all()
        assert (np.abs(m - clean) > EB).sum() <= 4      # 12 clean rays stay within the error bound
    assert (sim.corrupt_measurements(clean, 1.0, EB) == clean).all()


def test_scan_is_valid():
    ok = [1.0] * 16
    assert sim.scan_is_valid(ok, EB)
    for bad in (1e10, math.inf, math.nan, -1.0, 0.0, EB):
        assert not sim.scan_is_valid(ok[:-1] + [bad], EB)
    assert not sim.scan_is_valid(ok[:-1] + [12.5], EB, max_range=12.0)


def test_sampled_poses_are_valid_and_reproducible(apt):
    assert sim.sample_valid_pose(apt, EB, rng=random.Random(3)) == sim.sample_valid_pose(apt, EB, rng=random.Random(3))
    rng = np.random.default_rng(2)
    for _ in range(200):
        x, y, th = sim.sample_valid_pose(apt, EB, rng=rng)
        assert apt.contains(sdsl.R3(x, y, 0.0))
        d = sim.cast_rays(apt, x, y, th)[1]
        assert d.min() > EB and d.max() < sim.MISS_RANGE


def test_sampling_gives_up(apt):
    with pytest.raises(RuntimeError):
        sim.sample_valid_pose(apt, EB, accept=lambda x, y: False, max_tries=50)


def simulate(env, rng):
    """(true pose, predicate) of one simulated step."""
    x, y, th = sim.sample_valid_pose(env, EB, rng=rng)
    angles, dists = sim.cast_rays(env, x, y, th)
    meas = sim.corrupt_measurements(dists, KK, EB, rng=rng)
    return (x, y, th), sdsl.Predicate_Fwd2D_Arr(env, [sdsl.R3(0, 0, a - th) for a in angles], list(meas), KK, EB)


def test_true_voxel_survives_every_subdivision(apt):
    """The voxels containing the true pose, from the bounding box down 9 subdivisions."""
    rng = np.random.default_rng(5)
    for _ in range(500):
        pose, pred = simulate(apt, rng)
        v = apt.bounding_box()
        for level in range(DEPTH):
            assert pred(v), (pose, level)
            v = next(c for c in v.split() if all(c.bottom_left[i] <= pose[i] <= c.top_right[i] for i in range(3)))


def test_localizer_returns_the_true_pose():
    """The same through localize_omp_forkjoin_3d, on a map where depth 10 is fast."""
    env, rng = load_env("simple_symmetry/square.yaml"), np.random.default_rng(6)
    for _ in range(15):
        pose, pred = simulate(env, rng)
        voxels = sdsl.localize_omp_forkjoin_3d(env.bounding_box(), pred, DEPTH, timeout=0.0, verbose=False)
        assert any(all(v.bottom_left[i] <= pose[i] <= v.top_right[i] for i in range(3)) for v in voxels), pose
