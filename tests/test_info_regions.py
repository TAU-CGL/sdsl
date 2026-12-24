"""High-information regions (map YAML `info_regions`) in ChooseMovement:
rasterisation, geodesic distance fields, visited flags and the info tie window."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from ChooseMovement import ChooseMovement  # noqa: E402

RES = 0.1


def _mover(wall, regions, visit_aware=True):
    """ChooseMovement on a synthetic wall mask (origin 0, RES m/pixel), no files."""
    m = ChooseMovement.__new__(ChooseMovement)
    m.wall_mask = np.asarray(wall, dtype=bool)
    m.resolution = RES
    m.origin = (0.0, 0.0)
    m.img_height = m.wall_mask.shape[0]
    m.room_graph = None
    m._init_info_regions(regions, visit_aware)
    return m


def _walled_box(h=40, w=40, divider_col=None, gap_rows=None):
    """Box with a 1-pixel outer wall; optional vertical divider with a gap."""
    wall = np.zeros((h, w), dtype=bool)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
    if divider_col is not None:
        wall[:, divider_col] = True
        if gap_rows is not None:
            wall[gap_rows[0]:gap_rows[1], divider_col] = False
    return wall


class _Voxel:
    def __init__(self, x, y):
        self._mid = (x, y, 0.0)

    def midpoint(self):
        return self._mid


# --- rasterisation ----------------------------------------------------------
def test_shapes_rasterise_in_world_frame():
    m = _mover(_walled_box(), [
        {'name': 'c', 'shape': 'circle', 'center': [1.0, 3.0], 'radius': 0.3},
        {'name': 'r', 'shape': 'rect', 'min': [2.0, 1.0], 'max': [2.5, 1.5]},
        {'name': 'p', 'shape': 'polygon', 'points': [[3.0, 3.0], [3.6, 3.0], [3.0, 3.6]]},
    ])
    for name, inside, outside in [('c', (1.0, 3.0), (1.0, 2.5)),
                                  ('r', (2.2, 1.2), (2.7, 1.2)),
                                  ('p', (3.1, 3.1), (3.5, 3.5))]:
        mask = m.info_regions[name]['mask']
        assert mask[m.world_to_pixel(inside)], name
        assert not mask[m.world_to_pixel(outside)], name
        assert m._info_fields[name][m.world_to_pixel(inside)] == 0.0


def test_region_on_walls_only_is_rejected():
    with pytest.raises(ValueError, match="covers no free pixel"):
        _mover(_walled_box(), [{'name': 'w', 'shape': 'rect', 'min': [-1.0, -1.0], 'max': [0.0, 0.0]}])


def test_duplicate_names_are_rejected():
    r = {'name': 'a', 'shape': 'circle', 'center': [1.0, 1.0], 'radius': 0.2}
    with pytest.raises(ValueError, match="duplicate"):
        _mover(_walled_box(), [r, dict(r)])


# --- geodesic distance ------------------------------------------------------
def test_open_space_distance_is_close_to_euclidean():
    m = _mover(_walled_box(), [{'name': 'a', 'shape': 'circle', 'center': [1.0, 1.0], 'radius': 0.05}])
    field = m._info_fields['a']
    for q in [(3.0, 1.0), (1.0, 3.0), (3.0, 3.0)]:
        d = field[m.world_to_pixel(q)]
        euclid = math.dist(q, (1.0, 1.0))
        assert euclid - 1e-9 <= d <= euclid * 1.09   # 8-connectivity overestimates by <= ~8%


def test_distance_goes_around_walls_not_through():
    # Divider at column 20 (x = 2.0 m) with a gap only near the top rows.
    wall = _walled_box(divider_col=20, gap_rows=(2, 6))
    m = _mover(wall, [{'name': 'a', 'shape': 'circle', 'center': [2.5, 1.0], 'radius': 0.05}])
    field = m._info_fields['a']
    q = (1.5, 1.0)                        # 1 m away in a straight line, but behind the divider
    d = field[m.world_to_pixel(q)]
    assert d > 4.0                        # detour through the gap at the top
    assert np.isinf(field[wall]).all()


def test_unreachable_pixels_are_inf():
    wall = _walled_box(divider_col=20)    # divider without a gap
    m = _mover(wall, [{'name': 'a', 'shape': 'circle', 'center': [2.5, 1.0], 'radius': 0.05}])
    assert np.isinf(m._info_fields['a'][m.world_to_pixel((1.5, 1.0))])


# --- visited flags / combined field ------------------------------------------
REGIONS = [
    {'name': 'near', 'shape': 'circle', 'center': [1.0, 1.0], 'radius': 0.2},
    {'name': 'far', 'shape': 'circle', 'center': [3.0, 3.0], 'radius': 0.2, 'observe_radius': 0.5},
]


def test_combined_field_is_min_over_unvisited_and_cached():
    m = _mover(_walled_box(), REGIONS)
    capped_far = np.maximum(m._info_fields['far'] - 0.5, 0.0)     # far: observe_radius 0.5
    f = m.unvisited_info_field()
    assert np.array_equal(f, np.minimum(m._info_fields['near'], capped_far))
    assert m.unvisited_info_field() is f
    m.info_visited['near'] = True
    assert np.array_equal(m.unvisited_info_field(), capped_far)
    m.info_visited['far'] = True
    assert m.unvisited_info_field() is None


def test_region_marked_visited_by_belief_mass():
    m = _mover(_walled_box(), REGIONS)
    voxels = [_Voxel(1.0, 1.0), _Voxel(2.0, 2.0)]
    m.mark_info_regions_visited(voxels, [0.01, 0.99], min_belief=0.05)
    assert m.info_visited == {'near': False, 'far': False}     # 1% < 5%
    m.mark_info_regions_visited(voxels, [0.1, 0.9], min_belief=0.05)
    assert m.info_visited == {'near': True, 'far': False}


def test_observe_radius_counts_nearby_belief():
    m = _mover(_walled_box(), REGIONS)
    # 0.4 m from far's centre = 0.2 m beyond its edge, within observe_radius 0.5
    m.mark_info_regions_visited([_Voxel(3.4, 3.0)], [1.0], min_belief=0.05)
    assert m.info_visited['far'] and not m.info_visited['near']


def test_static_mode_never_marks_visited():
    m = _mover(_walled_box(), REGIONS, visit_aware=False)
    m.mark_info_regions_visited([_Voxel(1.0, 1.0)], [1.0], min_belief=0.05)
    assert not any(m.info_visited.values())


def test_reset_visited_flags_clears_info_regions():
    m = _mover(_walled_box(), REGIONS)
    m.room_graph = __import__('networkx').Graph()
    m.info_visited['near'] = True
    m.reset_visited_flags()
    assert not any(m.info_visited.values())


def test_field_is_flat_within_observe_radius():
    m = _mover(_walled_box(), [REGIONS[1]])
    f = m.unvisited_info_field()
    assert f[m.world_to_pixel((3.0, 3.0))] == 0.0
    assert f[m.world_to_pixel((3.6, 3.0))] == 0.0                  # 0.4 m from the edge
    assert f[m.world_to_pixel((3.0, 1.0))] == pytest.approx(1.8 - 0.5, abs=0.1)


# --- aggregation over hypothesis clusters ----------------------------------------
class _Box:
    def __init__(self, x0, y0, x1, y1):
        self.bottom_left = (x0, y0, 0.0)
        self.top_right = (x1, y1, 6.3)


def _agg(mode, xy, d, b, boxes, min_mass=0.1):
    m = ChooseMovement.__new__(ChooseMovement)
    m.info_aggregate = mode
    m.info_min_cluster_mass = min_mass
    return m._aggregate_info_distance(np.asarray(xy, float), np.asarray(d, float), np.asarray(b, float), boxes)


# Two symmetric hypotheses: cluster A near the hotspot (d = 1), cluster B far (d = 5).
XY = [(1.0, 1.0), (1.1, 1.0), (8.0, 8.0), (8.1, 8.0)]
D = [1.0, 1.2, 5.0, 5.2]
B = [0.25, 0.25, 0.25, 0.25]
BOXES = [_Box(0.9, 0.9, 1.2, 1.1), _Box(7.9, 7.9, 8.2, 8.1)]


def test_mean_aggregation_averages_the_symmetric_copies():
    assert _agg('mean', XY, D, B, BOXES) == pytest.approx(3.1)


def test_min_aggregation_takes_the_closest_cluster():
    assert _agg('min', XY, D, B, BOXES) == pytest.approx(1.1)


def test_small_clusters_are_ignored():
    b = [0.02, 0.02, 0.48, 0.48]                 # cluster A holds 4% < 10%
    assert _agg('min', XY, D, b, BOXES) == pytest.approx(5.1, abs=1e-3)


def test_nested_boxes_assign_to_the_smallest():
    boxes = [_Box(0.0, 0.0, 9.0, 9.0), _Box(0.9, 0.9, 1.2, 1.1)]   # big box contains everything
    assert _agg('min', XY, D, B, boxes) == pytest.approx(1.1)


# --- selection ----------------------------------------------------------------
def _sim(angle, entropy=1.0, room=0.0, info=None, novelty=0.0):
    return {'angle': angle, 'step': 0.3, 'distance': 0.5, 'entropy': entropy,
            'avg_neighbor_room_distance': room, 'avg_info_distance': info, 'novelty': novelty}


@pytest.fixture
def sel():
    return ChooseMovement.__new__(ChooseMovement)


def test_info_window_off_by_default(sel):
    sims = [_sim(0, room=1.0, info=0.5), _sim(1, room=0.5, info=3.0)]
    assert sel.select_best_simulation(sims)[0] == 1              # room decides
    assert sel.select_best_simulation(sims, info_eps=0.0)[0] == 0
    assert sel.last_selection['reason'] == 'info_distance'


def test_info_window_comes_after_entropy(sel):
    sims = [_sim(0, entropy=2.0, info=0.1), _sim(1, entropy=1.0, info=3.0)]
    assert sel.select_best_simulation(sims, info_eps=0.0)[0] == 1
    assert sel.last_selection['reason'] == 'entropy'


def test_info_ties_fall_through_to_room_then_novelty(sel):
    sims = [_sim(0, room=2.0, info=1.0), _sim(1, room=1.0, info=1.1), _sim(2, room=1.0, info=1.15, novelty=0.4)]
    assert sel.select_best_simulation(sims, info_eps=0.2)[0] == 2   # novelty among room ties
    assert sel.last_selection['n_info_window'] == 3
    assert sel.select_best_simulation(sims, info_eps=0.12)[0] == 1  # move 2 out of the info window


def test_missing_info_distance_counts_as_inf(sel):
    sims = [_sim(0, info=None, room=0.1), _sim(1, info=2.0, room=5.0)]
    assert sel.select_best_simulation(sims, info_eps=0.0)[0] == 1
    all_none = [_sim(0, room=1.0), _sim(1, room=0.5)]
    assert sel.select_best_simulation(all_none, info_eps=0.0)[0] == 1   # window keeps all


def test_no_room_ablation(sel):
    sims = [_sim(0, room=0.1, novelty=0.0), _sim(1, room=5.0, novelty=0.3)]
    assert sel.select_best_simulation(sims, room_eps=0.0)[0] == 0
    assert sel.select_best_simulation(sims, room_eps=0.0, use_room=False)[0] == 1


# --- real map -------------------------------------------------------------------
def test_loads_from_map_yaml(tmp_path):
    src = ROOT / "resources/maps/2d/slam/simple_symmetry/square.yaml"
    cfg = yaml.safe_load(src.read_text())
    cfg['info_regions'] = [{'name': 'h', 'shape': 'circle', 'center': [6.0, 6.0], 'radius': 0.5}]
    dst = tmp_path / "square_info.yaml"
    dst.write_text(yaml.safe_dump(cfg))
    m = ChooseMovement(None, yaml_path=str(dst),
                       image_path=str(ROOT / "resources/maps/2d/slam/simple_symmetry/square_c.png"))
    field = m.unvisited_info_field()
    assert field is not None and field.shape == m.wall_mask.shape
    assert np.isinf(field[m.wall_mask]).all()
    assert np.isfinite(field[m.info_regions['h']['mask']]).all()
    assert (field[m.info_regions['h']['mask']] == 0).all()
