# Steps where the true voxel is eliminated

SDSL's predicate is meant to never reject a voxel that contains the true pose.
It does, in a small share of localization steps. This folder holds 493 recorded
steps where that happens, with everything needed to replay each one in
milliseconds.

- `cases.json`: the recorded steps (true pose, the 16 measured ranges, predicate
  settings, the level and voxel where the truth dies, a per-ray diagnosis, and a
  cause label).
- `truth_lost.py`: replays the cases (`check`) and regenerates them (`find`).

Map: `resources/maps/2d/slam/apt_20250913_1449/my_map.yaml` (the apartment).

## How a step is tested

A step is one true pose plus one simulated scan: 16 rays, 4 of them shortened by
a random factor, Gaussian noise (σ = 0.0075 m) on all, as in
`examples/demo_movement.py`.

The script does not run the whole localization. It walks the chain of voxels
that contain the true pose, from the bounding box down 10 levels (the same
midpoint splits as `Voxel::split`), and asks the predicate about each one. If
any voxel in the chain fails, `localize_omp_forkjoin_3d` would drop it and never
reach the true pose.

## Predicate settings covered

| Name in `cases.json` | Test per ray | Rays needed | Error bound |
|---|---|---|---|
| `old` | end-point box touches a wall | 12 of 16 | 0.015 m |
| `first_hit_kk70` | end-point test and first-wall check | 12 of 16 | 0.015 m |
| `first_hit_kk65` | end-point test and first-wall check | 11 of 16 | 0.015 m |

The first-wall check is not in the pushed core yet; `old` is the predicate as it
is on the branch today. The first-wall check casts the ray from 15 sample poses of the voxel and accepts
it if any cast lands within `planar_diam + d * dtheta + error_bound` of the
measured range. It runs only on voxels with a planar diameter of 0.25 m or less.

## How often the truth is lost

230 poses, 20 scans each. "Robot fits" means the pose is at least 0.171 m (the
Create 3 radius) from every wall.

| Setting | Robot fits (216 poses, 4,320 steps) | Robot does not fit (14 poses, 280 steps) |
|---|---|---|
| `old` | 131 (3.0%) | 23 (8.2%) |
| `first_hit_kk70` | 226 (5.2%) | 26 (9.3%) |
| `first_hit_kk65` | 75 (1.7%) | 12 (4.3%) |

The 14 poses where the robot does not fit are among the 30 starts that
`tests/experiment_movement.py --seed 1` draws on this map. A real robot cannot
be there, so treat those cases as lower priority.

## The four causes (case labels)

Every case has a `causes` list with one or more of the labels below. A label is
set when a ray that was not corrupted misses for that reason; each such ray also
carries the label and a `why` text in `rays`. Counts are cases.

| Label | Meaning | `old` | `first_hit_kk70` | `first_hit_kk65` | Example id |
|---|---|---|---|---|---|
| `ray_leaves_map` | a clean ray has infinite range | 102 | 104 | 75 | 70 |
| `endpoint_noise` | a clean ray fails the end-point test | 32 | 31 | 0 | 3 |
| `first_wall` | a clean ray fails the first-wall test | n/a | 95 | 0 | 0 |
| `negative_range` | measured range is negative, ray skipped | 23 | 25 | 12 | 11 |

Three cases per setting carry both `ray_leaves_map` and `negative_range`.
`negative_range` only occurs at poses where the robot does not fit;
`endpoint_noise` and `first_wall` only at poses where it fits.

Each case also has `also_lost_with_old_predicate`: whether the same scan loses
the truth under `old`. It is false for 98 of the `first_hit_kk70` cases (94 of
the 95 `first_wall` cases and 4 others), which are the losses the first-wall
check adds.
All 87 `first_hit_kk65` cases are also lost under `old`.

1. **A clean ray leaves the map.** At a few poses a ray escapes through a gap in
   the walls and `measure_distance` returns infinity. That ray can never match,
   so with 4 rays corrupted the pose cannot reach the required count. This is
   the only cause left for valid poses at 11 of 16, and it comes from 4 poses
   (`random_valid_6`, `_26`, `_78`, `_117`), which lose the truth in 16 to 20 of
   their 20 scans.
2. **A clean ray fails the end-point test.** With 4 of 16 rays corrupted and 12
   needed there is no slack: one clean ray whose noise pushes its end point off
   the wall is enough. The error bound is 2σ. Gone at 11 of 16.
3. **A clean ray fails the first-wall test.** The first wall along a ray jumps
   when the ray slips past a corner, so none of the 15 sample casts lands near
   the measured range even though the true pose's ray does. Most common at
   levels 6 and 7 (voxels 0.16 m and 0.08 m wide). Gone at 11 of 16 in this
   sample, but nothing guarantees it.
4. **Negative measured range.** At poses a few centimetres from a wall, a true
   range near zero plus noise goes negative. The predicate treats negative
   ranges as invalid and skips them, so they cannot count as matches.

## Replaying a case

Run from the repository root.

```bash
# every case: prints how many still lose the truth
python validation/truth_lost/truth_lost.py check validation/truth_lost/cases.json

# one case, with the failing level and the rays that miss
python validation/truth_lost/truth_lost.py check validation/truth_lost/cases.json --id 3

# only the cases with one cause
python validation/truth_lost/truth_lost.py check validation/truth_lost/cases.json --label endpoint_noise
```

What runs depends on the installed sdsl core:

- **Core as pushed today (no first-wall check).** `check` replays the 154 `old`
  cases through the real `localize_omp_forkjoin_3d` call and reports whether the
  true pose is in any returned voxel. The 339 first-hit cases are skipped. All
  154 lose the truth on this core.
- **Core with the first-wall check** (`first_hit` argument and `count_matches`;
  not pushed yet). `check` replays all 493 cases with the fast truth-chain test
  and prints the failing level and rays. `--full` forces the real localization
  call. `find --out <file>` regenerates the cases (several minutes).

A fix is working when `check` reports fewer losing cases, without the predicate
keeping far more wrong voxels. The file stores the measurements, so `check`
replays exactly the same scans after a code change. To try different predicate
arguments, edit `config_args` in the case or `CONFIGS` in the script.

To use a case without the script: build `Predicate_Fwd2D_Arr(env, odometry,
measurements, kk, eb)` with `odometry[j] = R3(0, 0, j * 2π/16)` and the case's
`measurements`, `config_args.kk` and `config_args.eb`, run
`localize_omp_forkjoin_3d(env.bounding_box(), pred, 10)`, and look for a voxel
that contains `pose`.

## Fields of a case

| Field | Meaning |
|---|---|
| `pose` | true pose (x, y, θ), metres and radians, map frame |
| `pose_name` | `harness_seed1_repN` (start N of the experiment harness) or `random_valid_N` |
| `clearance`, `robot_fits` | distance to the nearest wall; whether it is at least 0.171 m |
| `measurements` | the 16 ranges given to the predicate; ray j points at θ + j·22.5° |
| `corrupted_rays` | indices of the 4 shortened rays |
| `config`, `config_args` | predicate setting |
| `causes` | cause labels, see above |
| `also_lost_with_old_predicate` | the same scan also loses the truth under `old` |
| `level`, `voxel_bl`, `voxel_tr` | first level whose true voxel fails, and that voxel |
| `matches`, `needed` | rays that matched there, and the number required |
| `rays` | per ray: measured `d`, noise-free `clean_d`, `noise`, `endpoint` result, and for the first-wall check `nearest_cast`, `tol`, `first_hit`; `label` and `why` say why it missed |

## Limits

- One step at a time from a fresh scan. The multi-step harness can also lose the
  truth through belief fusion; that is not covered here.
- Simulated scans only, on one map.
- `rays` is recomputed in Python and mirrors `rayMatches` in
  `sdsl/include/sdsl/predicates/pred_forward_2d.hpp`; `matches` comes from the
  C++ predicate itself.
