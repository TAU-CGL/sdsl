# CLAUDE.md

Guidance for Claude Code when working in this repository. This file is gitignored (local only).

## What this is

**SDSL — Sparse Distance Sampling Localization** (TAU-CGL, `github.com/TAU-CGL/sdsl`, MIT). A header-only C++23 library with nanobind Python bindings that solves the kidnapped-robot problem deterministically: given a known map and a handful of distance measurements (e.g. 16 lidar rays) with their body-frame offsets, it returns every C-space voxel the robot could be in. Based on the ICRA'23 / WAFR'24 / ICRA'25 papers.

On top of the core localizer, the repo has grown a belief layer (odometry fusion, entropy, connected components) and, most recently, an **active-localization / movement-selection** research prototype living in `examples/` (the last ~15 commits). That is where current work happens.

## Layout

| Path | Contents |
|---|---|
| `sdsl/include/sdsl/` | The whole C++ library (header-only, namespace `sdsl`) |
| `sdsl/src/bindings/*.cpp`, `sdsl/src/sdsl_py.cpp` | nanobind bindings, compiled into the `_sdsl` extension |
| `sdsl/src/sdsl/` | Pure-Python part of the package: `__init__.py` (re-exports `_sdsl`), `simulation.py`, `loaders/` |
| `sdsl/setup.py`, `pyproject.toml`, `conanfile.txt` | Packaging via `skbuild-conan` (Conan pulls fmt, CGAL, glm) |
| `examples/` | Interactive matplotlib demos plus the movement-selection prototype |
| `apps/demo_lidar_localization_pgm/` | Standalone C++ demo (`-DSDSL_CPP_ONLY`, synthetic square-room grid) |
| `tests/` | pytest suite against the installed Python package |
| `resources/maps/2d/*.poly` | Polygon maps: one `x y` vertex per line, implicitly closed |
| `resources/maps/2d/slam/` | ROS map_saver style `yaml` + `pgm`/`png` occupancy grids; some have room annotations (see below) |
| `resources/maps/3d/*.ply`, `resources/obstacles/*.pkl` | Large binaries (~140 MB total); not used by the current tests or demos |
| `docs/` | Sphinx + Breathe/Exhale + Doxygen, deployed to GitHub Pages. Tutorials are title-only stubs |
| `benchmarks/split_compiler_optimization/` | Old `Voxel::split` benchmark; its include path points at a `sdsl-minimal/` dir that no longer exists |
| `misc/` | One-off PGM occupancy debugging (`log.txt` is 2.6 MB of pixel dumps) |

## Build, install, test

```bash
brew install libomp            # macOS prerequisite
pip3 install ./sdsl            # builds the extension via skbuild-conan; slow the first time
pytest                         # run from repo root
pytest tests/fusion/test_entropy_se2.py::test_entropy_se2_empty   # single test
SDSL_TEST_N_SAMPLES=10000 pytest tests/localization               # full coverage sweep (default 100)
```

- **There is no editable/dev build.** Any change under `sdsl/include` or `sdsl/src` only takes effect after re-running `pip3 install ./sdsl`. Changes under `examples/` and `tests/` need no rebuild.
- If `sdsl` is not installed, `import sdsl` from the repo root silently resolves to the `sdsl/` source directory as an empty namespace package (you get `AttributeError`, not `ModuleNotFoundError`). That error means "not installed", not "broken bindings".
- Examples use repo-root-relative resource paths: run them as `python examples/<name>.py` from the root.
- `PyYAML` and `networkx` are imported by `examples/ChooseMovement.py` (and `yaml` by the slam demo) but are not in `sdsl/requirements.txt`.
- Pure C++ build (what CI does): `conan install ./sdsl -s build_type=Release --output-folder=. --build=missing -s compiler.cppstd=20`, then `cmake -B build -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release` and `cmake --build build`. The root `CMakeLists.txt` always builds the nanobind module (needs Python + `nanobind` importable); `SDSL_WITH_PYBINDINGS` is declared but not consulted. `SDSL_WITH_APPS` toggles `apps/`.
- Docs: `pip install -r docs/requirements.txt && sphinx-build docs/ docs/_build/html` (needs Doxygen and an installed `sdsl`).
- CI (`.github/workflows`): multi-platform CMake build, pytest + flake8 on Ubuntu/Python 3.10, docs deploy on push to `main`.

## Core architecture (C++)

Everything is templated on C-space dimension `D` and field type `FT`; the Python bindings fix `FT = double` (`pyFT`).

- **`configuration.hpp`** — `Configuration<D,FT>` (point; comparison operators are component-wise, not a total order) and `Voxel<D,FT>` (axis-aligned box with `bottomLeft`/`topRight`). `Voxel::split` emits 2^D children, unrolled at compile time with index sequences.
- **`environment.hpp`** — abstract `Environment<D,FT>` with virtual `intersects(voxel)`, `contains(q)`, `measureDistance(q)`, `collisionDetection(q1,q2)`.
- **`predicate.hpp`** — `Predicate` is a C++20 *concept* (`operator()(Voxel)`, `verify(Voxel)`, `updateIteration(int)`), chosen over virtual dispatch because it is the hot path.
- **`localization/sdsl_omp_forkjoin.hpp`** — `localize_omp_forkjoin(bbox, pred, depth, timeout, verbose)`: breadth-first loop; each iteration filters the current voxels through the predicate in an OpenMP parallel-for, then splits the survivors. Details that matter:
  - It returns the survivors of the last filter pass, **unsplit**, so depth `d` yields voxels of size `bbox / 2^(d-1)` (the AlwaysTrue test asserts `(2^D)^(d-1)` voxels).
  - The final `verify()` pass is computed but discarded (`return localization`, not `cleaned_localization`).
  - `timeout` is checked between iterations only; it prints a thread-count line even when `verbose=False`.
- **`predicates/pred_forward_2d.hpp`** — `Predicate_Fwd2D`, the real predicate for planar `(x, y, θ)`. For each measurement `d` taken at body-frame offset `g = (gx, gy, gθ)`, `forward(d, g, V)` computes the bounding box of where the ray endpoint can land for any pose in `V` (via `maxMinOnTrigRange` in `math_utils.hpp`), expands it by `error_bound`, and asks `env.intersects`. A voxel survives if at least `k' = ceil(k · kk_prime_ratio)` measurements hit — the "k-k′ dynamic gap" that tolerates outliers/dynamic obstacles. Negative measurements are skipped as invalid.
- **Environments** (`environments/`):
  - `Env_R2_Arrangement` — exact polygon map: CGAL `Arrangement_2` + trapezoid point location for ray casting, AABB tree for box intersection.
  - `Env_PCD<Kernel, D>` — point cloud; `D==3` is 2D `(x,y,yaw)`, `D==4` is 3D `(x,y,z,yaw)`. Ray casting is a DDA walk over a uniform grid with a nearest-neighbour-spacing hit threshold. `contains()` is heuristic and unreliable on sparse clouds (the tests sample interiors with the arrangement instead).
  - `Env_PGM<D>` — occupancy grid. `m_occupied` = occupancy > `occupied_thresh`; `m_contains` = occupancy < 0.1 (hard-coded), so **`contains()` means "free, navigable pixel"** (the binding docstring says the opposite). Amanatides–Woo DDA ray casting; `collisionDetection` samples 100 points along the segment. Row/col convention: `row = height-1 - floor((y-origin_y)/res)`. Also holds `PgmLUT` (precomputed scan lookup table with `buildLUT`/`query`/`save`/`load`) which is C++ only, not bound to Python.
- **`fusion/fusion_2d.hpp`** — `fusion_2d(Xt_prev, Bel_prev, Xt, Ut, eps)`: Bayes-filter motion update over voxel sets. Each previous voxel is translated by body-frame odometry `Ut` rotated by its own θ midpoint; weight is a Gaussian of the xy *gap* between boxes (zero if they overlap), gated on θ-interval overlap; log-sum-exp, normalize, then mix in 1% uniform to avoid collapse. O(|Xt|·|Xt_prev|).
- **`fusion/metrics.hpp`** — `entropy_SE2`: sums beliefs of voxels sharing an identical xy box, then `-Σ b·log(b)`. The volume factor in the doc comment is not applied (TODO in code).
- **`cleanup.hpp`** — union-find connected components over voxels (touching/overlapping intervals, optional cyclic dims). `cleanup` returns one bounding-box voxel per component; `connectedComponentsWithBeliefs` also sums beliefs per component.
- **`random_utils.hpp`** — singleton Boost RNG behind `sdsl.seed()`.

## Python API (`import sdsl`)

`R1..R4`, `Voxel_R1..R4` (`bottom_left`, `top_right`, `midpoint()`, `split()`, `diameter()`, `volume()`), `Env_R2_Arrangement(segments Nx4)`, `Env_2D_PCD(points)`, `Env_3D_PCD(points)`, `Env_2D_PGM(grid, resolution, origin_x, origin_y, occupied_thresh, negate)`, `Predicate_Fwd2D_Arr(env, odometry, measurements, kk_prime_ratio, error_bound)`, `Predicate_AlwaysTrue_{1..4}d`, `localize_omp_forkjoin_3d` / `_4d`, `fusion_2d`, `entropy_SE2`, `cleanup_SE2`, `connectedComponentsWithBeliefs(voxels, use3rdDim, beliefs)`, `seed`. Helpers: `sdsl.loaders.load_pgm_map.load_pgm_map(yaml)` → `PgmMap`, `sdsl.loaders.load_poly_as_pcd`, `sdsl.simulation.corrupt_measurements`.

Things the names don't tell you:
- Bindings are instantiated by hand per (algorithm, predicate, D) in `sdsl_bindings_*.cpp`; adding a predicate or dimension means adding a binding and exporting it in `sdsl/src/sdsl/__init__.py`. `Predicate_Fwd2D_Arr` works with any 3-DOF environment despite the `_Arr` suffix.
- `localize_omp_forkjoin_4d` is only bound for `AlwaysTrue`, so 3D (`Env_3D_PCD`) localization is not reachable from Python.
- `cleanup_SE2(voxels, chunk_radius, eps)` currently merges whole connected components (xy adjacency, identical θ interval required) into bounding boxes; `chunk_radius` has no effect because the binding leaves `size_bound=false`. Its docstring describes the older radius-chunking behaviour.
- Typical pipeline: `env.bounding_box()` → cast rays with `env.measure_distance(R3(x, y, θ+dt))` → `odometry = [R3(0, 0, dt), ...]` (body-frame ray directions) → `Predicate_Fwd2D_Arr` → `localize_omp_forkjoin_3d` → `cleanup_SE2` → `fusion_2d` against the previous step's voxels/beliefs.

## Movement-selection prototype (`examples/`)

- **`ChooseMovement.py`** — class `ChooseMovement(env, yaml_path, image_path)`. Needs an *annotated* map: the YAML carries extra `rooms: [{name, rgb}]` and `graph_edges`, and a companion colour image (`*_c.png`) paints each room in its exact RGB with walls pure black. Annotated maps: `simple_symmetry/{square,plus,symmetry_2}`, `apt_20250913_1449/my_map`, `new_fl4`. Pixel points here are `(row, col)`.
  - `simulate_movements(angles, dists, voxels, beliefs, max_step=0.3, alpha=0.05)`: for each of 16 body-relative directions (the `angles` argument is overwritten), step `clamp(dist − 0.15, 0, max_step)` and move every hypothesis voxel along its own heading + angle. Voxels that collide (env `contains`/`collision_detection`, or the wall mask inflated by 10 cm) are dropped; the move is rejected if dropped belief mass exceeds `alpha` (chance constraint). Surviving moves get `entropy` (over θ-aware connected components) and `avg_neighbor_room_distance` (belief-weighted BFS distance over the room graph to the nearest *unvisited* room; rooms containing any current hypothesis are marked visited).
  - `select_best_simulation`: lexicographic — minimum entropy, ties within `entropy_eps` broken by smallest room distance.
- **`demo_movement.py`** — interactive: first click sets the start pose, every later click runs localize → fuse → simulate → apply the best move. Also the module that `experiment_movement.py` loads for `localize`, `visualize`, constants.
- **`experiment_movement.py`** — headless benchmark: per map, `--repeats` random starts, compares chosen moves vs random feasible moves, reports convergence count and mean travelled distance; `--out` writes CSV, `--visualize` animates. A run converges when the top component's belief ≥ `--threshold` (0.55) and the true pose is inside it; it counts as failed if the belief concentrates elsewhere.
- Older demos: `demo_lidar_localization{,_pcd,_pgm,_slam}.py` (click-to-localize per environment type), `demo_lidar_localization_pgm_fusion*.py` (fusion without movement choice).

Known rough edges here (verified in code; check before relying on or "fixing" around them):
- `demo_movement.corrupt_measurements` returns early (debug override), so measurements are currently noise-free even with `KK_PRIME_RATIO = 0.7`.
- `experiment_movement.py` scores moves with `entropy + avg_dist`, not the lexicographic rule the demo uses.
- The experiment reuses one `ChooseMovement` per map and never calls `reset_visited_flags()`, so room-visited state carries across repeats.
- `--out` does `int(r['converged'])`, which fails for runs that hit `max_steps` (`converged` is `None`).
- `ChooseMovement.choose_movement()` reads `best['dx']`/`best['dy']`, which `simulate_movements` never sets; nothing calls it.
- `examples/sdsl_visualization.py` targets a pre-refactor API (`sdsl.load_poly_file`, `localize_R2_dynamic_naive`) and no longer runs.

## Performance / benchmark harness (`benchmarks/active_sdsl/`)

- `run_all.py --host-kind mac|rpi [--variant orig|opt] [--only a,b] [--quick]` runs the Python suite; results land in `results/<host>/<variant>/*.json`, live progress goes to visdom (`python3 -m visdom.server`, envs `sdsl_<host>*`, `sdsl_overview`). The `orig` variant runs `examples/` as of git HEAD (extracted to a temp dir), `opt` the working tree. `run_native.py` builds and benchmarks the unmodified core headers under compiler-flag variants (`cpp/`). `test_equivalence.py` checks that optimized examples are bit-identical to HEAD. `make_report.py` builds `report/index.html`, using hand-written narrative from `report/notes.json`.
- RPi host `sdslrpi`: Raspbian **armhf (32-bit userland)** on a 64-bit kernel, root, NFS root filesystem, 4 GB, no swap. gcc defaults to `-march=armv6+fp`. There is no matplotlib wheel for cp312 armhf (the harness stubs it). The repo is at `~/sdsl` (no rsync; sync with tar over ssh).
- Established facts: the extension is built with `-O3 ... -Os` (nanobind appends `-Os`, and the last flag wins). `Voxel::split` uses an exact-size `reserve`, which makes the fork-join split loop O(N²): it dominates localization whenever survivors exceed a few thousand, and ambiguous apartment-map poses take minutes on the M1 and hours on the RPi. The apartment map can exceed 2M voxels per level at depth 9-10. The working-tree `ChooseMovement` caches room masks, EDTs and a room-label image; HEAD recomputed a full-image EDT per BFS neighbour (~99% of the original active-step time).

## Other gotchas

- Version strings disagree: `_sdsl.__version__` is `1.1.0`, `setup.py` says `1.0.0`. C++ standard also varies: CMake asks for C++23, `setup.py` gives Conan `cppstd=17`, CI uses 20.
- `Predicate_Fwd2D::verify` has an `m_iteration < 2` early return marked "BAD CODE"; the comment in `tests/localization/test_localization_coverage.py` explaining `DEPTH = 3` refers to an older version of that guard. That comment also records that `Env_R2_Arrangement::measureDistance` (CGAL zone + trapezoid point location) is not safe to call concurrently.
- `Env_R2_Arrangement` and `Env_PCD` inherit from `Environment` privately in C++ (`class X : Environment<...>`); the binding hierarchy is a listed TODO.
- `docs/python_api.rst` predates `Env_2D_PGM`, fusion, entropy and cleanup — they are not in the generated API page.
- `test_entropy_se2.py`'s reference multiplies by a volume of 1.0, so it does not pin down the missing volume factor.
- `TODO.md` lists the intended refactors (automatic binding generation, SIMD forward map, mesh environments, particle-filter baseline).
