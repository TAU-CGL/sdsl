"""Room visit state in ChooseMovement: the visited flag (room_visit_mode='flag')
and the per-room visit probability with the expected distance to the nearest
unvisited room (room_visit_mode='soft')."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from ChooseMovement import ChooseMovement  # noqa: E402

RES = 0.1
COLORS = {'A': [255, 0, 0], 'B': [0, 255, 0], 'C': [0, 0, 255]}
# Pixel (row, col) in A, 15 pixels left of B: d_A = 0, d_B = 1.5 m,
# d_C = d_B + gap between A and C (21 pixels) = 3.6 m.
POINT = (10, 5)
D_B, D_C = 1.5, 3.6


@pytest.fixture
def mover(tmp_path):
    """Three rooms in a line, A | B | C, each 20 pixels wide, black wall below."""
    img = np.zeros((21, 60, 3), dtype=np.uint8)
    for i, rgb in enumerate(COLORS.values()):
        img[:20, 20 * i:20 * (i + 1)] = rgb
    Image.fromarray(img).save(tmp_path / "line.png")
    cfg = {
        'resolution': RES, 'origin': [0.0, 0.0, 0.0],
        'rooms': [{'name': n, 'rgb': rgb} for n, rgb in COLORS.items()],
        'graph_edges': [['A', 'B'], ['B', 'C']],
    }
    (tmp_path / "line.yaml").write_text(yaml.safe_dump(cfg))

    def make(mode='soft'):
        return ChooseMovement(None, yaml_path=str(tmp_path / "line.yaml"),
                              image_path=str(tmp_path / "line.png"), room_visit_mode=mode)
    return make


class _Voxel:
    def __init__(self, x, y):
        self._mid = (x, y, 0.0)

    def midpoint(self):
        return self._mid


def _set(m, **probs):
    for room, p in probs.items():
        m.room_graph.nodes[room]['visit_prob'] = p
        m.room_graph.nodes[room]['visited'] = p >= 1.0


def _in_room(m, room):
    """A voxel whose midpoint lies in the middle of the room."""
    col = 20 * list(COLORS).index(room) + 10
    return _Voxel(*m.pixel_to_world((10, col)))


def test_unknown_mode_is_rejected(mover):
    with pytest.raises(ValueError, match="room_visit_mode"):
        mover('fuzzy')


def test_visit_prob_is_running_max_of_belief_share(mover):
    m = mover()
    voxels = [_in_room(m, 'A'), _in_room(m, 'B')]
    m.mark_voxels_visited(voxels, [0.7, 0.3], min_room_belief=0.05)
    m.mark_voxels_visited(voxels, [0.9, 0.1], min_room_belief=0.05)
    probs = {n: m.room_graph.nodes[n]['visit_prob'] for n in COLORS}
    assert probs == pytest.approx({'A': 0.9, 'B': 0.3, 'C': 0.0})
    # the flag is still kept alongside, by its own threshold
    assert [m.room_graph.nodes[n]['visited'] for n in COLORS] == [True, True, False]

    m.reset_visited_flags()
    assert all(m.room_graph.nodes[n]['visit_prob'] == 0.0 for n in COLORS)
    assert not any(m.room_graph.nodes[n]['visited'] for n in COLORS)


def test_relative_visit_prob_is_share_over_top_share(mover):
    m = mover('soft_relative')
    a, b, c = (_in_room(m, n) for n in COLORS)
    rel = lambda: [m.room_graph.nodes[n]['visit_prob_rel'] for n in COLORS]
    m.mark_voxels_visited([a, b, c], [1 / 3, 1 / 3, 1 / 3])      # look-alike rooms
    assert rel() == pytest.approx([1.0, 1.0, 1.0])
    m.reset_visited_flags()
    assert rel() == [0.0, 0.0, 0.0]
    m.mark_voxels_visited([a, b], [0.94, 0.06])                  # stray hypothesis
    assert rel() == pytest.approx([1.0, 0.06 / 0.94, 0.0])
    m.mark_voxels_visited([a, b], [0.6, 0.4])                    # running maximum
    m.mark_voxels_visited([a, b], [0.99, 0.01])
    assert rel() == pytest.approx([1.0, 0.4 / 0.6, 0.0])
    # the raw share is kept alongside
    assert m.room_graph.nodes['B']['visit_prob'] == pytest.approx(0.4)


def test_each_mode_reads_its_own_probability(mover):
    soft, relative = mover('soft'), mover('soft_relative')
    for m in (soft, relative):
        m.mark_voxels_visited([_in_room(m, n) for n in 'AB'], [0.5, 0.5])
    # soft: p = (0.5, 0.5, 0);  relative: p = (1, 1, 0) -> plain distance to C
    assert soft.expected_distance_to_unvisited(POINT, soft.room_graph) == pytest.approx(0.25 * D_B + 0.25 * D_C)
    assert relative.expected_distance_to_unvisited(POINT, relative.room_graph) == pytest.approx(D_C)


def test_distances_to_all_rooms(mover):
    m = mover()
    got = m._room_distances_from(POINT, m.room_graph)
    assert [r for _, r in got] == ['A', 'B', 'C']
    assert [d for d, _ in got] == pytest.approx([0.0, D_B, D_C])
    assert m._room_distances_from(POINT, m.room_graph) is got      # cached


@pytest.mark.parametrize("visited", [
    (), ('A',), ('A', 'B'), ('A', 'C'), ('B',), ('A', 'B', 'C'),
])
def test_certain_visits_match_flag_distance(mover, visited):
    m = mover()
    _set(m, **{n: (1.0 if n in visited else 0.0) for n in COLORS})
    for point in [POINT, (3, 18), (10, 30), (15, 55)]:
        soft = m.expected_distance_to_unvisited(point, m.room_graph)
        flag = m.min_distance_to_neighbor_rooms(point, m.room_graph)
        if flag is None:
            assert soft is None
        else:
            assert soft == pytest.approx(flag)


def test_expected_distance_by_hand(mover):
    m = mover()
    _set(m, A=0.5, B=0.5, C=0.0)
    # A unvisited (0.5): 0;  A visited, B not (0.25): d_B;  A, B visited (0.25): d_C
    assert m.expected_distance_to_unvisited(POINT, m.room_graph) == pytest.approx(0.25 * D_B + 0.25 * D_C)


def test_normalised_by_chance_that_some_room_is_unvisited(mover):
    m = mover()
    _set(m, A=0.5, B=0.5, C=0.5)
    raw = 0.25 * D_B + 0.125 * D_C
    assert m.expected_distance_to_unvisited(POINT, m.room_graph) == pytest.approx(raw / (1 - 0.125))


def test_more_visited_neighbour_is_further(mover):
    m = mover()
    values = []
    for p_b in (0.0, 0.3, 0.6, 0.9, 1.0):
        _set(m, A=1.0, B=p_b, C=0.0)
        values.append(m.expected_distance_to_unvisited(POINT, m.room_graph))
    assert values[0] == pytest.approx(D_B) and values[-1] == pytest.approx(D_C)
    assert values == sorted(values) and len(set(values)) == len(values)


def test_everything_visited_gives_none(mover):
    m = mover()
    _set(m, A=1.0, B=1.0, C=1.0)
    assert m.expected_distance_to_unvisited(POINT, m.room_graph) is None


def test_point_outside_any_room_gives_none(mover):
    m = mover()
    assert m.expected_distance_to_unvisited((20, 5), m.room_graph) is None   # wall row
