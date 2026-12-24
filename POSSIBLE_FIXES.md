# Possible fixes to try

Open ideas that came out of running the movement experiments on the HouseExpo
maps (`validation/symmetric_top20/`). None of these is implemented yet unless
marked **done**. Each entry says what the problem is, where it lives, and what
to check before trusting the change.

---

## 1. `cleanup_SE2` compares every voxel with every other voxel

**Problem.** Cleanup finds touching voxels with an all-pairs loop, so its cost
grows with the square of the voxel count. On an ambiguous pose (robot pressed
against a wall in `he_29e6a683b8`, seed 1, repeat 10):

| Voxels in | `cleanup_SE2` time |
|---|---|
| 93,065 | 7.1 s |
| 319,728 | 87.7 s |

It finishes, but one localization step can take a minute and a half.

**Where.**
- `sdsl/include/sdsl/cleanup.hpp`, `cleanup()`: the double loop over `(i, j)`
  that calls `voxelsAreNeighbors` (the comment above it says "single O(n²·D) pass").
- Same file, `detail::buildConnectedComponents()`: the same all-pairs loop. It
  backs `connectedComponentsWithBeliefs`, which runs every step in
  `ChooseMovement.py` and `experiment_movement.py`. It sees the voxels left
  *after* cleanup, so it is much cheaper today, but it has the same shape.

**Fix to try.** Only test voxels that are near each other:
1. Bucket voxels in a spatial grid over (x, y), with cells at least as large as
   the largest voxel, and handle the θ wrap-around for the cyclic dimension.
2. For each voxel, run `voxelsAreNeighbors` only against voxels in the same and
   adjacent cells.

**Keeping results identical.** The output order depends on the order in which
touching pairs are merged (the union-find root decides the position in the
`unordered_map`). To get bit-identical output:
- collect the neighbouring pairs `(i, j)` with `i < j` from the grid,
- sort them by `(i, j)`,
- apply the unions and fill `adj` in that order, exactly as the current loops do.

**Check.** Run old and new `cleanup` on real voxel sets (small and 100k+) and
compare the returned voxels element by element, for `size_bound` true and false
and `use3rdDim` true and false.

---

## 2. Cap the number of voxels in the localization loop

**Problem.** `TIMEOUT = 0.0` in `examples/demo_movement.py` means every
localization call refines to `RECURSION_DEPTH = 10`, however many voxels
survive. Nothing bounds the work for a pose the measurements cannot pin down.
The quadratic `split` that turned this into multi-hour hangs is fixed (item 5),
but a very ambiguous pose can still produce hundreds of thousands of voxels and
make everything downstream (cleanup, fusion, connected components) slow.

**Where.** `sdsl/include/sdsl/localization/sdsl_omp_forkjoin.hpp`, the main
`for (int i = 0; i < recursionDepth; ++i)` loop.

**Fix to try.** Add a `max_voxels` argument (0 = no cap). Before starting a
level, stop refining if the number of voxels to test exceeds the cap, and
return the survivors of the previous level:

```cpp
if (max_voxels > 0 && voxels.size() > max_voxels) break;
```

**Why a cap and not a timeout.** The existing timeout is only checked between
levels, so it cannot interrupt a slow level, and it makes results depend on
machine speed and load. A cap depends only on the voxel count, so runs stay
reproducible.

**Trade-off.** When the cap fires, the returned voxels are coarser (one or more
levels shallower), which changes the belief for that step. Pick the cap high
enough (for example 1–2 million) that it fires only on pathological poses, log
when it fires, and count how often that happens per experiment.

---

## 3. Compare steps and distance only on runs where both policies succeeded

**Problem.** The summary averages steps and distance over each policy's own
correct runs. Those are different sets of runs, so the averages are not
comparable: a policy that also solves the hard starts gets a worse average for
it.

On the top-20 symmetric maps (seed 1, 600 start poses):

| | Best | Random |
|---|---|---|
| Correct runs | 497 | 482 |
| Avg steps, own correct runs | 3.62 | 3.23 |
| Avg distance, own correct runs | 0.68 m | 0.62 m |
| **Avg steps, both-correct runs (434)** | **2.88** | **2.80** |
| **Avg distance, both-correct runs (434)** | **0.49 m** | **0.50 m** |

Unpaired, best looks slower. Paired, the two are equal. The gap came from the
63 starts only best solved (against 48 only random solved).

**Where.** `tests/experiment_movement.py`, `summarize()` inside `main()`, and
the `*_summary.csv` writer. `validation/analyze_validation.py` if it reports
the same averages.

**Fix to try.**
- For each map, pair the best and random runs by repeat index. For a given
  seed both policies start every repeat from the same pose, so the pairing is
  exact.
- Report average steps and distance over the repeats where **both** outcomes
  are `correct`, alongside the count of such repeats.
- Also report the four-way split: both correct, best only, random only, neither.
- Keep the existing per-policy averages, labelled as unpaired.

**Check.** The paired count can be small on hard maps; print it next to the
averages so a mean over a handful of runs is not over-read.

---

## 4. Smaller clean-ups in the localization loop

Both are in `sdsl/include/sdsl/localization/sdsl_omp_forkjoin.hpp`. Neither
changes results.

- **Skip the split on the last level.** The loop splits the survivors after
  every level, including the last one, where the split output is never used.
- **Drop or use the `verify` pass.** After the loop, `cleaned_localization` is
  built with a serial `predicate.verify` call per survivor, but the function
  returns `localization`. Either return the cleaned list (this changes results
  and needs validation) or remove the pass.

---

## 5. Done: quadratic `Voxel::split`

`Voxel::split` called `output.reserve(output.size() + 8)`. An exact-size
reserve stops the vector from doubling, so the loop that splits every survivor
copied the whole output on each call. Two top-20 runs hung for 30+ minutes at
10–12 GB because of it. The line is removed in
`sdsl/include/sdsl/configuration.hpp`; the stuck call went from never finishing
to 0.2 s with the same voxels.

If the split loop is ever made parallel, do not bring the reserve back. Size
the output once (`voxels.resize(localization.size() << D)`) and let survivor
`i` write slots `8i .. 8i+7`.

---

## 6. Build: `pip install ./sdsl` fails with current `scikit-build`

**Problem.** `scikit-build` 0.19+ rejects
`wheel.expand-macos-universal-tags = true` under the setuptools backend:
`wheel.expand_macos_universal_tags is not supported in setuptools mode`.

**Workaround used.** `PIP_CONSTRAINT=<file with "scikit-build<0.19"> pip install ./sdsl`.

**Fix to try.** In `sdsl/pyproject.toml`, either pin `scikit-build<0.19` in
`requires`, or remove the `wheel.expand-macos-universal-tags` line.
