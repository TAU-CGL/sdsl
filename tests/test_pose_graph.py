import math
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from pose_graph import NoveltyConfig, PoseGraph, compose, relative  # noqa: E402
from ChooseMovement import ChooseMovement  # noqa: E402


def _graph(points, **cfg):
    g = PoseGraph(NoveltyConfig(**cfg))
    for p in points:
        g.update((p[0], p[1], 0.0))
    return g


def _sim(angle, entropy=1.0, room=0.0, step=0.3):
    return {'angle': angle, 'step': step, 'distance': step + 0.2,
            'entropy': entropy, 'avg_neighbor_room_distance': room}


@pytest.fixture
def mover():
    return ChooseMovement.__new__(ChooseMovement)  # selection needs no map


# --- SE(2) helpers ---------------------------------------------------------
def test_compose_relative_roundtrip():
    a = (1.0, 2.0, 0.7)
    b = (0.3, -0.4, 1.1)
    c = compose(a, b)
    assert np.allclose(relative(a, c), b)


# --- graph -----------------------------------------------------------------
def test_adds_node_every_step():
    g = PoseGraph()
    for i in range(5):
        g.update((0.05 * i, 0.0, 0.0))
    assert len(g) == 5
    assert len(g.edges) == 4


# --- distances to nodes / edges / path -------------------------------------
def test_nearest_distance_matches_reference():
    rng = np.random.default_rng(1)
    g = _graph(rng.uniform(-10, 10, size=(25, 2)))
    q = rng.uniform(-12, 12, size=(50, 2))
    ref = np.array([min(math.dist(p, n[:2]) for n in g.nodes) for p in q])
    assert np.allclose(g.nearest_distance(q), ref)


def test_empty_graph_distances_are_inf():
    g = PoseGraph()
    assert np.all(np.isinf(g.nearest_distance([(0.0, 0.0)])))
    assert np.all(np.isinf(g.edge_distance([(0.0, 0.0)])))
    assert np.all(np.isinf(g.path_distance([(0.0, 0.0)])))
    g.update((1.0, 0.0, 0.0))                          # one node, no edges yet
    assert np.all(np.isinf(g.edge_distance([(0.0, 0.0)])))
    assert g.path_distance([(0.0, 0.0)])[0] == pytest.approx(1.0)


def test_edge_distance_to_segments():
    # L-shaped path (0,0) -> (2,0) -> (2,2)
    g = _graph([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
    q = [(1.0, 0.5),    # above the middle of the first edge
         (1.0, -0.3),   # below it
         (2.5, 1.0),    # right of the second edge
         (-1.0, 0.0),   # beyond the first edge's start -> distance to the endpoint
         (3.0, 3.0)]    # beyond the last node
    assert np.allclose(g.edge_distance(q), [0.5, 0.3, 0.5, 1.0, math.sqrt(2)])
    # mid-edge the path is closer than any node
    assert g.nearest_distance([(1.0, 0.5)])[0] == pytest.approx(math.hypot(1.0, 0.5))
    assert g.path_distance([(1.0, 0.5)])[0] == pytest.approx(0.5)


def test_zero_length_edge():
    g = _graph([(1.0, 1.0), (1.0, 1.0)])               # robot did not move
    assert g.edge_distance([(1.0, 2.0)])[0] == pytest.approx(1.0)


# --- novelty annotation + selection ---------------------------------------
def test_novelty_is_path_distance_of_step_endpoint(mover):
    # Robot came along +x to (1, 0). Back lands on the path; up is 0.4 m from it;
    # forward is 0.3 m from the current node. All tie on entropy / room distance,
    # so the largest path distance wins.
    g = _graph([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)])
    back, up, fwd = _sim(math.pi), _sim(math.pi / 2, step=0.4), _sim(0.0)
    sims = [back, up, fwd]
    mover.annotate_novelty(sims, g, (1.0, 0.0, 0.0))
    assert [s['novelty'] for s in sims] == pytest.approx([0.0, 0.4, 0.3])
    assert all(s['path_cost'] == s['step'] for s in sims)
    assert mover.select_best_simulation(sims)[0] == 1


def test_novelty_tiebreak_can_be_disabled(mover):
    sims = [_sim(0.0), _sim(1.0)]
    sims[0]['novelty'], sims[1]['novelty'] = 0.1, 0.5
    assert mover.select_best_simulation(sims)[0] == 1
    assert mover.select_best_simulation(sims, use_novelty=False)[0] == 0   # index order


def test_selection_without_novelty_annotation(mover):
    sims = [_sim(0.0, 1.0, 0.5), _sim(1.0, 1.01, 0.2), _sim(2.0, 1.01, 0.2), _sim(3.0, 2.0, 0.0)]
    idx, _ = mover.select_best_simulation(sims, entropy_eps=0.05)
    assert idx == 1


def test_path_cost_only_with_flag(mover):
    sims = [_sim(0.0, step=0.3), _sim(math.pi, step=0.1)]
    for s in sims:
        s['novelty'] = 0.5
        s['path_cost'] = mover.path_cost(s)
    assert mover.select_best_simulation(sims)[0] == 0
    assert mover.select_best_simulation(sims, use_path_cost=True)[0] == 1


def test_room_eps_hands_near_ties_to_novelty(mover):
    sims = [_sim(0.0, room=2.28), _sim(1.0, room=2.35), _sim(2.0, room=2.60)]
    for s, n in zip(sims, (0.0, 0.1, 0.3)):
        s['novelty'] = n
    assert mover.select_best_simulation(sims, room_eps=0.0)[0] == 0
    assert mover.select_best_simulation(sims, room_eps=0.1)[0] == 1   # 2.60 outside window
    assert mover.select_best_simulation(sims, room_eps=0.5)[0] == 2


def test_room_eps_without_novelty_is_noop(mover):
    sims = [_sim(0.0, room=2.35), _sim(1.0, room=2.28), _sim(2.0, room=None)]
    for eps in (0.0, 0.1, 10.0):
        assert mover.select_best_simulation(sims, room_eps=eps)[0] == 1


# --- integration: corridor loop -------------------------------------------
def _run_loop(mover, use_novelty, n_steps):
    """Square corridor loop (perimeter of a 3x3 m square, 0.3 m steps). At every
    step the two corridor directions tie on entropy and room distance; the
    candidate list order alternates, so tie-breaking by index oscillates."""
    side = 3.0
    perim = 4 * side

    def xy(u):
        u %= perim
        seg, t = divmod(u, side)
        return [(t, 0.0), (side, t), (side - t, side), (0.0, side - t)][int(seg)]

    g = PoseGraph()
    u, visited = 0.0, []
    for k in range(n_steps):
        x, y = xy(u)
        visited.append((x, y))
        g.update((x, y, 0.0))
        # candidates encoded as world-frame headings toward u +/- step
        cands = []
        for du in ((0.3, -0.3) if k % 2 == 0 else (-0.3, 0.3)):
            nx_, ny_ = xy(u + du)
            sim = _sim(math.atan2(ny_ - y, nx_ - x), step=math.hypot(nx_ - x, ny_ - y))
            sim['du'] = du
            cands.append(sim)
        mover.annotate_novelty(cands, g, (x, y, 0.0))
        _, best = mover.select_best_simulation(cands, use_novelty=use_novelty)
        u += best['du']
    return visited


def _revisits(visited, tol=0.15, lag=2):
    return sum(
        1 for i, p in enumerate(visited)
        if any(math.dist(p, q) < tol for q in visited[: max(0, i - lag + 1)])
    )


def test_corridor_loop_no_oscillation_with_novelty(mover):
    # 35 steps * 0.3 m = 10.5 m < 12 m perimeter: no lap is completed.
    assert _revisits(_run_loop(mover, use_novelty=True, n_steps=35)) == 0
    assert _revisits(_run_loop(mover, use_novelty=False, n_steps=35)) > 0   # oscillates


# --- lookahead ------------------------------------------------------------
def test_lookahead_sees_visited_path_beyond_step(mover):
    # Path (1, 2) -> (1, -2) -> (0, -2) -> (0, 0): a visited line at x = 1, and the
    # robot arrived at the origin from below. At the 0.3 m step endpoint +x and -x
    # are equally far from the path; along a 1.5 m lookahead +x crosses x = 1.
    path = [(1.0, 2.0), (1.0, -2.0), (0.0, -2.0), (0.0, 0.0)]
    for lookahead in (0.0, 1.5):
        g = _graph(path, lookahead=lookahead)
        sims = [_sim(0.0), _sim(math.pi)]
        for s in sims:
            s['distance'] = 5.0          # open space in both directions
        mover.annotate_novelty(sims, g, (0.0, 0.0, 0.0))
        if lookahead == 0.0:
            assert sims[0]['novelty'] == pytest.approx(sims[1]['novelty'])
        else:
            assert sims[1]['novelty'] > sims[0]['novelty']
            assert mover.select_best_simulation(sims)[0] == 1


def test_lookahead_is_bounded_by_ray_distance(mover):
    # A visited spot at (1.2, 0) behind a wall: with the ray reading 0.5 m the
    # lookahead stops at 0.3 m and must not see it.
    behind_wall = [(1.2, 0.0), (1.2, -2.0), (0.0, -2.0), (0.0, 0.0)]
    baseline = [(0.0, -2.0), (0.0, 0.0)]

    def novelty(path, ray):
        sim = _sim(0.0)
        sim['distance'] = ray
        mover.annotate_novelty([sim], _graph(path, lookahead=1.5), (0.0, 0.0, 0.0))
        return sim['novelty']

    assert novelty(behind_wall, 0.5) == pytest.approx(novelty(baseline, 0.5))
    assert novelty(behind_wall, 5.0) < novelty(baseline, 5.0)   # visible without the wall
