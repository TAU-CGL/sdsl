# Preprocessing a 2D PNG Map Dataset

This page explains how to turn a folder of 2D floor-plan / occupancy PNGs into
maps that the localization environment (`Env_2D_PGM`) and the active-movement
planner (`examples/ChooseMovement.py`, `tests/experiment_movement.py`) can load.
That means room segmentation, a room connectivity graph and high-information
regions ("hotspots").

The existing maps in `resources/maps/2d/slam/simple_symmetry/` (`plus`,
`square`, `symmetry_2`) are the reference examples. Open `plus.png`,
`plus_c.png` and `plus.yaml` side by side while you read this.

---

## 1. What each map must end up as

Every map is **three files** in its own folder:

```
resources/maps/2d/<dataset>/<map_name>/
├── <map_name>.png      # occupancy image   -> Env_2D_PGM (range measurements)
├── <map_name>_c.png    # room-colour image -> ChooseMovement (rooms, walls, hotspots)
└── <map_name>.yaml     # metadata + rooms + graph_edges + info_regions
```

| File | Read by | Purpose |
|---|---|---|
| `<map_name>.png` | `load_pgm_map()` → `sdsl.Env_2D_PGM` | Which pixels are obstacles, for simulated distance measurements and collision checks |
| `<map_name>_c.png` | `ChooseMovement(image_path=...)` | Which room each free pixel belongs to; also the wall mask used for clearance and geodesic distances |
| `<map_name>.yaml` | both | Resolution and origin, plus room names/colours, the room graph and hotspots |

The two PNGs **must have identical size and identical wall pixels**. The
colour image is the occupancy image with the free space painted by room.

### Pixel conventions (strict)

| Meaning | Occupancy PNG (grayscale) | Colour PNG (RGB) |
|---|---|---|
| Wall / obstacle | `0` | `(0, 0, 0)`, **exactly** |
| Free space inside the building | `255` | the room's RGB from the YAML |
| Outside / unknown | `216` | `(216, 216, 216)` |

Why these rules are strict:

* `ChooseMovement` builds its wall mask with `pixels == (0, 0, 0)`. A wall pixel
  of `(3, 3, 3)` (anti-aliasing, JPEG noise) is treated as **free space**.
* Rooms are looked up by **exact RGB match**. Any pixel whose colour is not
  listed in the YAML gets room `None`.
* `Env_2D_PGM` marks a pixel occupied when `1 - pixel/255 > occupied_thresh`
  (0.65 by default, so pixels below about 89 count as walls). The grey `216`
  value therefore counts as **free** for the environment. If the building's
  outer wall has a gap, simulated rays and robot moves leak into the outside
  area. **The outer boundary must be a closed loop of black pixels.**

---

## 2. Decide scale and origin

For each map you need:

* `resolution`: metres per pixel. Take it from the dataset metadata if it has
  any. Otherwise measure one known length (a door ≈ 0.8–0.9 m, a corridor, the
  stated room size) and compute `resolution = metres / pixels`. The existing
  maps use `0.05`.
* `origin`: world coordinates `[x, y, 0]` of the **bottom-left** pixel corner.
  Use `[0.0, 0.0, 0.0]` unless you need to match another coordinate frame.

World and pixel coordinates are related by (`ChooseMovement.world_to_pixel`):

```
col = (x - origin_x) / resolution
row = image_height - (y - origin_y) / resolution     # row 0 = top of image
```

Hotspots (step 6) are written in **world metres**, so fix the resolution and
origin first.

**Resize** if needed so that the resolution lands near 0.05 m/px and the
narrowest doorway is at least ~10 px wide. Resize with
`Image.NEAREST` **after** binarising (step 3), never with bilinear/bicubic,
or the walls will blur.

Keep maps around 200–600 px per side. Pixel count drives the cost of the
geodesic distance fields (Dijkstra over every free pixel) and of the
distance transforms.

---

## 3. Clean the occupancy image

Goal: a grayscale PNG with **only** the values `0`, `216` and `255`, a closed
outer wall, and no specks.

```python
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

def clean_occupancy(src_png, dst_png, wall_max=100, min_blob_px=4,
                    close_gaps_px=0, scale=1.0):
    g = np.array(Image.open(src_png).convert("L"))

    # 3a. Binarise. Adjust wall_max per dataset; invert first if the dataset
    #     draws walls white on black.
    wall = g <= wall_max

    # 3b. Optional: close small gaps in walls (e.g. drawn door arcs, broken lines).
    if close_gaps_px > 0:
        wall = ndi.binary_closing(wall, iterations=close_gaps_px)

    # 3c. Drop isolated wall specks and tiny free-space holes inside walls.
    lbl, n = ndi.label(wall)
    sizes = ndi.sum(wall, lbl, range(1, n + 1))
    wall = np.isin(lbl, 1 + np.flatnonzero(sizes >= min_blob_px))

    # 3d. Optional resize (nearest only, after binarising).
    if scale != 1.0:
        h, w = wall.shape
        wall = np.array(Image.fromarray(wall.astype(np.uint8) * 255).resize(
            (round(w * scale), round(h * scale)), Image.NEAREST)) > 0

    # 3e. Pad with a 2 px free border so flood fill from the border always works.
    wall = np.pad(wall, 2, constant_values=False)

    # 3f. Outside = free pixels connected to the image border.
    free_lbl, _ = ndi.label(~wall)
    border = np.unique(np.concatenate([free_lbl[0], free_lbl[-1],
                                       free_lbl[:, 0], free_lbl[:, -1]]))
    outside = np.isin(free_lbl, border[border > 0])

    out = np.full(wall.shape, 255, np.uint8)
    out[outside] = 216
    out[wall] = 0
    Image.fromarray(out, "L").save(dst_png)
    return out
```

Then check it by eye:

* **Is anything white left?** If the result has *no* `255` pixels, the
  building's outer wall is open and the whole interior was marked outside.
  Find the gap and close it: draw it in by hand, or raise `close_gaps_px`.
* **Several disconnected white components** usually means an internal door is
  drawn as a closed line. Erase it, or the room behind it is unreachable.
  Interior obstacles (furniture, pillars) are fine as black islands.
* **Doors drawn as arcs/lines** in architectural plans should be erased so the
  doorway is open free space.
* **Text, dimensions, hatching, furniture symbols** you don't want as obstacles
  must be removed before binarising.

**Wall inflation:** leave walls at their true thickness. `Env_2D_PGM` measures
ranges to these pixels, so inflating them biases every measurement. Robot
clearance is handled at run time by `ChooseMovement(min_clearance=...)`.

---

## 4. Segment rooms → `<map_name>_c.png`

Every free (`255`) pixel gets one room colour. Walls stay `(0,0,0)` and outside
stays `(216,216,216)`.

### What counts as a "room"

A room is a node in the room graph, and the planner's exploration bonus works
per room. Follow the existing maps:

* Every enclosed room is its own region.
* **Split corridors and halls into segments at each doorway or junction** (see
  `hall_left`, `hall_top`, … in `plus.yaml`). One giant corridor node makes
  the graph uninformative.
* Draw room boundaries **through doorways** (across the door opening), not in
  the middle of an open area.
* Avoid slivers. A room is marked visited once ≥ 5% of the belief mass
  (`visited_belief_threshold`) lies in it, so very small regions get marked
  visited almost immediately.

### Colour rules

* Each room colour is unique, written as `[R, G, B]` in the YAML.
* Never use `(0,0,0)` or `(216,216,216)`.
* Avoid `(255,255,255)`. Any free pixel you forget to paint would silently join
  that room. (`plus.yaml` uses white for `center_room`, which works only
  because every other free pixel is painted.)
* Save as **PNG** with no anti-aliasing, no colour profile conversion and no
  alpha. JPEG will corrupt the exact colours.
* Near-identical colours are allowed (see `symmetry_2.yaml`:
  `[252,214,214]` vs `[253,214,214]`), as long as they are exact.

### Option A: manual (best quality, small datasets)

Open `<map_name>.png` in GIMP or Krita, convert to RGB, and fill each room
using a **bucket fill with anti-aliasing off and threshold 0**. Use a
1-px pencil (not a brush) to draw the dividing line across each doorway
before filling, then paint that line pixel in one of the two adjacent room
colours. Never paint over black.

### Option B: automatic (large datasets), then review

A standard approach is distance transform + watershed: room centres are far
from walls, doorways are narrow necks.

```python
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

def segment_rooms(occ, resolution, min_room_sep_m=1.0, min_room_area_m2=1.0):
    free = occ == 255
    dist = ndi.distance_transform_edt(free)

    # Seeds = local maxima of clearance, at least min_room_sep_m apart.
    sep_px = max(1, int(min_room_sep_m / resolution))
    peaks = peak_local_max(dist, min_distance=sep_px, labels=free.astype(int),
                           exclude_border=False)
    markers = np.zeros(occ.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)

    labels = watershed(-dist, markers, mask=free)

    # Merge regions smaller than min_room_area_m2 into their largest neighbour.
    min_px = min_room_area_m2 / resolution ** 2
    for lab in np.unique(labels[labels > 0]):
        region = labels == lab
        if region.sum() >= min_px:
            continue
        ring = ndi.binary_dilation(region, iterations=2) & ~region & (labels > 0)
        if ring.any():
            labels[region] = np.bincount(labels[ring]).argmax()
    return labels   # 0 = not free, 1..K = room id


def write_colour_image(occ, labels, dst_png, seed=0):
    rng = np.random.default_rng(seed)
    rgb = np.zeros(occ.shape + (3,), np.uint8)
    rgb[occ == 216] = (216, 216, 216)              # walls stay (0,0,0)
    colours, used = {}, {(0, 0, 0), (216, 216, 216), (255, 255, 255)}
    for k, lab in enumerate(sorted(np.unique(labels[labels > 0]))):
        while True:
            c = tuple(int(v) for v in rng.integers(40, 250, 3))
            if c not in used:
                used.add(c)
                break
        colours[f"room_{k}"] = c
        rgb[labels == lab] = c
    Image.fromarray(rgb, "RGB").save(dst_png)
    return colours   # name -> (r, g, b), goes into the YAML
```

Tune `min_room_sep_m` and `min_room_area_m2` per dataset. Watershed tends to
over-split long corridors and L-shaped rooms and to under-split rooms joined
by wide openings, so **look at every result** and fix it by hand
(re-colour a region, merge two colours, or split one at a doorway). Rename the
auto-generated `room_k` names to something meaningful (`kitchen`, `hall_north`)
if you will read experiment logs.

---

## 5. Build the connectivity graph (`graph_edges`)

Two rooms are connected when the robot can drive from one into the other
directly, i.e. their colour regions **touch** (they share a doorway boundary).
Derive the edges from the colour image instead of writing them by hand:

```python
import itertools
import numpy as np
from PIL import Image

def room_adjacency(colour_png, room_colours, min_contact_px=3):
    """room_colours: {name: (r, g, b)}. Returns sorted [[a, b], ...]."""
    px = np.array(Image.open(colour_png).convert("RGB"))
    label = np.full(px.shape[:2], -1, np.int32)
    names = list(room_colours)
    for i, n in enumerate(names):
        label[np.all(px == room_colours[n], axis=2)] = i

    contact = {}
    # 4-neighbour contacts between differently-labelled free pixels.
    for a, b in ((label[:, :-1], label[:, 1:]), (label[:-1, :], label[1:, :])):
        m = (a >= 0) & (b >= 0) & (a != b)
        for i, j in zip(a[m], b[m]):
            key = (min(i, j), max(i, j))
            contact[key] = contact.get(key, 0) + 1
    return sorted([names[i], names[j]] for (i, j), c in contact.items()
                  if c >= min_contact_px)
```

`min_contact_px` filters out diagonal single-pixel touches through a wall
corner. A real doorway gives a contact as long as the door is wide.

Requirements:

* The graph must be **connected**. A room with no edges is unreachable for
  the planner.
* No self-loops and no duplicate edges.
* Edges only between rooms that actually share a doorway. The planner
  precomputes wall-free room-to-room distances for rooms two hops apart, so a
  wrong edge corrupts those distances.

On the existing maps this function reproduces the `graph_edges` in
`plus.yaml`, `symmetry_2.yaml` and `square.yaml`.

---

## 6. Hotspots (`info_regions`)

Hotspots are places that are **informative for localization**: spots where
the surrounding geometry is distinctive, so standing near them separates
otherwise ambiguous pose hypotheses. Once enough of the belief has observed a
hotspot it stops attracting the planner.

Each entry is in **world metres** (step 2) and has one of three shapes:

```yaml
info_regions:
  - name: "notch_ne"            # unique, required in practice
    shape: circle               # circle | rect | polygon (default: circle)
    center: [5.2, 3.1]
    radius: 0.4
    observe_radius: 0.8         # counts as observed within this many metres of the region edge
  - name: "alcove_west"
    shape: rect
    min: [0.6, 2.0]             # [x_min, y_min]
    max: [1.4, 2.8]             # [x_max, y_max]
    observe_radius: 0.5
  - name: "odd_corner"
    shape: polygon
    points: [[3.0, 3.0], [3.6, 3.0], [3.0, 3.6]]
    observe_radius: 0.5
```

| Key | Meaning |
|---|---|
| `observe_radius` | Distance [m] (walking distance, not through walls) beyond the region edge within which the region counts as observed. Default `0`. Set it to roughly the useful sensing range for that feature. |
| `weight` | Accepted and stored, **not used yet**. |

Validation done at load time (`ChooseMovement._init_info_regions`):

* The region must cover **at least one free pixel inside a room**. Wall pixels
  and outside pixels are removed, and a region with nothing left raises
  `covers no free pixel`.
* Names must be unique, or it raises `duplicate info region name`.

How to choose hotspots:

* **Symmetric layouts** (the main use case): place hotspots at the features
  that *break* the symmetry, such as an extra alcove, a pillar, or a door
  offset from centre. In `plus`, for example, any asymmetric notch in one arm.
* **Non-symmetric layouts**: place them at distinctive corners, junctions and
  irregular wall sections. Avoid the middle of long uniform corridors and
  large empty rooms.
* Keep them few (roughly 1–5 per map) and away from walls by more than the
  run-time `min_clearance`, so the planner can actually reach them.
* Leave `info_regions` out entirely if the map has nothing distinctive. The
  key is optional.

If you have many maps, you can rank candidate points automatically by
simulating a range scan from each free pixel with `Env_2D_PGM` and scoring how
unique that scan is compared with scans elsewhere on the map. The project does
not include that tool; it would be a separate script.

---

## 7. Write the YAML

```yaml
image: my_map.png          # the OCCUPANCY image, path relative to this YAML
resolution: 0.05
origin: [0.0, 0.0, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196

rooms:
  - name: "room_a"
    rgb: [255, 0, 0]
  - name: "hall_1"
    rgb: [116, 55, 55]
  - name: "room_b"
    rgb: [0, 0, 255]

graph_edges:
  - [room_a, hall_1]
  - [hall_1, room_b]

info_regions:              # optional
  - name: "notch"
    shape: circle
    center: [2.5, 4.0]
    radius: 0.3
    observe_radius: 0.6
```

Notes:

* `image:` points to the **occupancy** PNG. The colour PNG is never named in
  the YAML; it is passed separately (`image_path=` / `--images`).
* `negate: 0` matches the convention above (black = wall).
* Room order matters only when two rooms share a colour (the first one wins),
  which the rules above forbid anyway.

---

## 8. Validate every map

Run this on every converted map before using it in experiments:

```python
import sys, yaml, numpy as np, networkx as nx
from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi

def validate(yaml_path, colour_png):
    errs = []
    cfg = yaml.safe_load(open(yaml_path))
    occ = np.array(Image.open(Path(yaml_path).parent / cfg["image"]).convert("L"))
    rgb = np.array(Image.open(colour_png).convert("RGB"))

    if occ.shape != rgb.shape[:2]:
        errs.append(f"size mismatch {occ.shape} vs {rgb.shape[:2]}")
        return errs
    if bad := set(np.unique(occ)) - {0, 216, 255}:
        errs.append(f"occupancy has unexpected values {sorted(bad)[:10]}")
    if not np.array_equal(occ == 0, np.all(rgb == 0, axis=2)):
        errs.append("walls differ between occupancy and colour image")

    colours = {r["name"]: tuple(r["rgb"]) for r in cfg["rooms"]}
    if len(set(colours.values())) != len(colours):
        errs.append("duplicate room colours")
    free = occ == 255
    painted = np.zeros(free.shape, bool)
    for name, c in colours.items():
        m = np.all(rgb == c, axis=2)
        if not m.any():
            errs.append(f"room {name} has no pixels")
        if (m & ~free).any():
            errs.append(f"room {name} paints {(m & ~free).sum()} non-free px")
        painted |= m
    if (free & ~painted).any():
        errs.append(f"{(free & ~painted).sum()} free px have no room colour")

    _, n_free = ndi.label(free)
    if n_free != 1:
        errs.append(f"free space has {n_free} components (expected 1)")
    if (occ == 216).any() and not (occ[[0, -1], :] == 216).any():
        errs.append("outside region does not touch the image border")

    g = nx.Graph()
    g.add_nodes_from(colours)
    for a, b in cfg.get("graph_edges", []):
        if a not in colours or b not in colours:
            errs.append(f"edge [{a}, {b}] names an unknown room")
        g.add_edge(a, b)
    if not nx.is_connected(g):
        errs.append(f"room graph not connected: {list(nx.connected_components(g))}")

    # Hotspots load-test through the real code path.
    sys.path.insert(0, "examples")
    from ChooseMovement import ChooseMovement
    try:
        ChooseMovement(None, yaml_path=yaml_path, image_path=str(colour_png))
    except Exception as e:
        errs.append(f"ChooseMovement failed: {e}")
    return errs
```

Also run one visual experiment on the map:

```bash
python tests/experiment_movement.py \
    --maps   resources/maps/2d/<dataset>/<map_name>/<map_name>.yaml \
    --images resources/maps/2d/<dataset>/<map_name>/<map_name>_c.png \
    --repeats 2 --visualize
```

and check that the robot stays inside the building, moves between rooms, and
heads toward the hotspots.

---

## 9. Pipeline summary

For each `raw/<map>.png`:

1. Pick `resolution` (and `origin`) and resize so doors are ≥ ~10 px wide (§2).
2. `clean_occupancy` → `<map>.png` containing only {0, 216, 255}, with a closed outer wall (§3).
3. Segment rooms, by hand or `segment_rooms`, then review and fix by hand → `<map>_c.png` (§4).
4. `room_adjacency` → `graph_edges`; check that the graph is connected (§5).
5. Add `info_regions` at distinctive spots, in world metres (§6).
6. Write `<map>.yaml` (§7).
7. `validate` and run one visual experiment (§8).
8. Pass the map with `--maps … --images …`, or add it to `DEFAULT_MAP_LIST` /
   `DEFAULT_IMG_LIST` in `tests/experiment_movement.py`.
