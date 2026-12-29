"""Full localization runs from fixed starts that once went wrong.

Each scenario fixes the map, the start pose and a few noise seeds, runs the
movement planner to the end and checks the outcomes. A single seed is not evidence: any
change of the noise model reshuffles which seeds converge.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import experiment_movement as em  # noqa: E402

SQUARE_YAML = "resources/maps/2d/slam/simple_symmetry/square.yaml"
SQUARE_IMG = "resources/maps/2d/slam/simple_symmetry/square_c.png"


@pytest.fixture(scope="module")
def modules(request):
    cwd = Path.cwd()
    import os
    os.chdir(ROOT)                      # map paths are relative to the repo root
    request.addfinalizer(lambda: os.chdir(cwd))
    return em.load_demo_module(), em.load_pose_graph_module()


def test_square_seed1_start_room_top_converges_with_chance_constraint(modules):
    """square, seed 1, repeat 2 of a 50-repeat run: start in room_top.

    With alpha 1.0 / min_clearance 0 (candidate A) the robot took a move with a
    0.74 collision probability at step 3, ended on a wall pixel and the belief
    drifted to the 90-degree-rotated copy (incorrect after 28 steps, 8.1 m).
    With the chance constraint on (alpha 0.15, min_clearance 0.1) it converges to
    the true pose (about 25 steps, 7.2 m): 18 of 21 noise seeds.
    """
    module, pg_mod = modules
    start = (9.235000417065836, 9.10325465209958, 5.883829736024995)   # x, y, theta (~337 deg)
    cfg = pg_mod.NoveltyConfig(room_eps=0.2)
    outcomes = [em.run_on_map(module, SQUARE_YAML, SQUARE_IMG, start_poses=[start], seed=seed,
                              max_steps=200, visualize=False, random_move=False,
                              alpha=0.15, min_clearance=0.1, novelty_cfg=cfg,
                              survival_weighted=False)[0]["outcome"] for seed in range(1, 6)]
    assert outcomes.count("correct") >= 3, outcomes
