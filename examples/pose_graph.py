"""
Odometry pose graph and novelty term for the movement planner.

The robot records the poses it has visited (odometry frame, relative to its start
pose), joined by edges along its path. A candidate move's novelty is the distance
from its endpoint to that path, so moves back onto the trail lose tie-breaks and
the robot does not oscillate between spots it already visited.
"""
from dataclasses import dataclass, fields
import math

import numpy as np


@dataclass
class NoveltyConfig:
    novelty_tiebreak: bool = True  # use novelty as a tie-break after the entropy / room-distance windows
    room_eps: float = 0.0          # room-distance tie window [m]
    use_path_cost: bool = False    # use path cost as the last lexicographic key
    lookahead: float = 0.0         # score novelty along the heading out to this distance [m]; 0 = step endpoint only
    lookahead_samples: int = 8     # points sampled along each heading
    lookahead_margin: float = 0.2  # lookahead stops this far before the measured ray distance [m]

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown NoveltyConfig keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path):
        import yaml
        with open(path, "r") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})


# ---------------------------------------------------------------------------
# SE(2) helpers; poses are (x, y, theta)
# ---------------------------------------------------------------------------
def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def compose(a, b):
    """a ⊕ b: pose b (expressed in a's frame) mapped into a's parent frame."""
    ax, ay, at = a
    bx, by, bt = b
    c, s = math.cos(at), math.sin(at)
    return (ax + c * bx - s * by, ay + s * bx + c * by, wrap_angle(at + bt))


def relative(origin, pose):
    """origin^-1 ⊕ pose: pose expressed in origin's frame."""
    ox, oy, ot = origin
    px, py, pt = pose
    dx, dy = px - ox, py - oy
    c, s = math.cos(ot), math.sin(ot)
    return (c * dx + s * dy, -s * dx + c * dy, wrap_angle(pt - ot))


# ---------------------------------------------------------------------------
# Pose graph
# ---------------------------------------------------------------------------
class PoseGraph:
    """Visited poses (nodes) joined by edges along the robot's path.

    Distance queries are brute force: a run has a few hundred nodes at most.
    """

    def __init__(self, config=None):
        self.cfg = config or NoveltyConfig()
        self._nodes = []      # list of (x, y, theta)
        self.edges = []       # (i, j, relative transform i -> j)

    def __len__(self):
        return len(self._nodes)

    @property
    def nodes(self):
        return np.asarray(self._nodes, dtype=float).reshape(-1, 3)

    def update(self, odom_pose):
        """Add the current pose as a node, with an edge from the previous one."""
        pose = (float(odom_pose[0]), float(odom_pose[1]), wrap_angle(float(odom_pose[2])))
        if self._nodes:
            self.edges.append((len(self._nodes) - 1, len(self._nodes), relative(self._nodes[-1], pose)))
        self._nodes.append(pose)

    def nearest_distance(self, pts):
        """Distance from each point to its nearest node (inf with no nodes)."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        if not self._nodes:
            return np.full(len(pts), np.inf)
        d = pts[:, None, :] - self.nodes[None, :, :2]
        return np.sqrt(np.sum(d * d, axis=2).min(axis=1))

    def edge_distance(self, pts):
        """Distance from each point to the nearest edge, each edge being the straight
        segment between its two nodes (inf with no edges)."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        if not self.edges:
            return np.full(len(pts), np.inf)
        xy = self.nodes[:, :2]
        ij = np.asarray([(i, j) for i, j, _ in self.edges], dtype=int)
        a, b = xy[ij[:, 0]], xy[ij[:, 1]]                       # (E, 2) segment ends
        ab = b - a
        len2 = np.sum(ab * ab, axis=1)                          # (E,)
        ap = pts[:, None, :] - a[None, :, :]                    # (P, E, 2)
        # projection parameter clamped to the segment; zero-length edges -> endpoint a
        t = np.divide(np.sum(ap * ab[None], axis=2), len2[None],
                      out=np.zeros((len(pts), len(ab))), where=len2[None] > 0)
        t = np.clip(t, 0.0, 1.0)
        closest = a[None] + t[..., None] * ab[None]
        return np.sqrt(np.sum((pts[:, None, :] - closest) ** 2, axis=2).min(axis=1))

    def path_distance(self, pts):
        """Novelty of each point: distance [m] to the visited path (nodes and edges),
        inf for an empty graph."""
        return np.minimum(self.nearest_distance(pts), self.edge_distance(pts))
