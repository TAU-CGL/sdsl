"""Find and re-check steps where SDSL's predicate eliminates the TRUE voxel.

    python validation/truth_lost/truth_lost.py find  --out validation/truth_lost/cases.json
    python validation/truth_lost/truth_lost.py check validation/truth_lost/cases.json [--id N]

A case is one localization step: a true pose, the 16 measured ranges (simulated as in
examples/demo_movement.py: 4 rays shortened, Gaussian noise on all) and a predicate
configuration. The truth is lost when a voxel that contains the true pose fails the
predicate at some subdivision level; localize_omp_forkjoin_3d then never refines it.

Instead of running the whole localization, both commands walk the chain of voxels that
contain the true pose, from the bounding box down RECURSION_DEPTH levels (the same
midpoint splits as Voxel::split), and test each one. This takes milliseconds and gives
the level at which the truth dies.

Cores. `check` runs on any sdsl build: without the first-wall check in the core
(Predicate_Fwd2D_Arr(..., first_hit=...) and count_matches) it replays the "old" cases
through the full localize_omp_forkjoin_3d call and skips the first-hit cases. `find`
needs the core with the first-wall check.
"""
import argparse
import json
import math
import random
import sys

import numpy as np
import sdsl
from sdsl.loaders.load_pgm_map import load_pgm_map

MAP_YAML = "resources/maps/2d/slam/apt_20250913_1449/my_map.yaml"
N_RAYS = 16
DEPTH = 10            # demo_movement.RECURSION_DEPTH
NOISE_SIGMA = 0.0075  # demo_movement.NOISE_SIGMA
N_CORRUPT = 4         # demo_movement: round((1 - 0.7) * 16) - 1
ROBOT_RADIUS = 0.171  # Create 3
OFFS = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)

HAS_FIRST_HIT = hasattr(sdsl.Predicate_Fwd2D_Arr, "count_matches")

# Case labels (field "causes"), from the rays that miss although they were not corrupted.
LABELS = {
    "ray_leaves_map": "a clean ray leaves the map: its true range is infinite and can never match",
    "endpoint_noise": "a clean ray fails the end-point test: noise beyond the error bound, no slack left",
    "first_wall": "a clean ray fails the first-wall test: no sample cast lands near the measured range",
    "negative_range": "a measured range is negative (true range near zero plus noise); the predicate skips it",
}

CONFIGS = {
    # the predicate before the first-wall check (end-point test only)
    "old":            dict(kk=0.7,  eb=0.015, first_hit=False),
    # first-wall check, noise allowance unchanged (12 of 16 needed)
    "first_hit_kk70": dict(kk=0.7,  eb=0.015, first_hit=True, tol_factor=1.0, first_hit_max_diam=0.25, first_hit_samples=15),
    # first-wall check, 11 of 16 needed
    "first_hit_kk65": dict(kk=0.65, eb=0.015, first_hit=True, tol_factor=1.0, first_hit_max_diam=0.25, first_hit_samples=15),
}


def load_env():
    pgm = load_pgm_map(MAP_YAML)
    env = sdsl.Env_2D_PGM(pgm.grid, pgm.resolution, pgm.origin_x, pgm.origin_y, pgm.occupied_thresh, pgm.negate)
    return pgm, env


def make_pred(env, meas, cfg):
    odo = [sdsl.R3(0.0, 0.0, float(a)) for a in OFFS]
    kw = {k: v for k, v in cfg.items() if k not in ("kk", "eb", "first_hit")}
    if cfg["first_hit"]:
        return sdsl.Predicate_Fwd2D_Arr(env, odo, [float(m) for m in meas], cfg["kk"], cfg["eb"], first_hit=True, **kw), odo
    return sdsl.Predicate_Fwd2D_Arr(env, odo, [float(m) for m in meas], cfg["kk"], cfg["eb"]), odo


def clearance(env, x, y):
    """Distance to the nearest wall, from 72 ray casts."""
    return min(env.measure_distance(sdsl.R3(x, y, a)) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False))


def truth_chain(env, pose):
    """Voxels (bl, tr) containing the pose, level 0 (bounding box) .. DEPTH - 1."""
    bb = env.bounding_box()
    bl = [bb.bottom_left[i] for i in range(3)]
    tr = [bb.top_right[i] for i in range(3)]
    q = [pose[0], pose[1], pose[2] % (2 * math.pi)]
    chain = []
    for _ in range(DEPTH):
        chain.append((list(bl), list(tr)))
        for i in range(3):
            mid = (bl[i] + tr[i]) * 0.5
            if q[i] < mid:
                tr[i] = mid
            else:
                bl[i] = mid
    return chain


def per_ray(env, pred, odo, meas, cfg, bl, tr):
    """Why each ray matches or not at this voxel (re-implements rayMatches in Python)."""
    v = sdsl.Voxel_R3(sdsl.R3(*bl), sdsl.R3(*tr))
    eb = cfg["eb"]
    diam = math.hypot(tr[0] - bl[0], tr[1] - bl[1])
    dth = tr[2] - bl[2]
    check = cfg["first_hit"] and diam <= cfg.get("first_hit_max_diam", 0.5)
    mx, my, mt = (bl[0] + tr[0]) / 2, (bl[1] + tr[1]) / 2, (bl[2] + tr[2]) / 2
    xy = [(mx, my), (bl[0], bl[1]), (bl[0], tr[1]), (tr[0], bl[1]), (tr[0], tr[1])]
    out = []
    for j in range(N_RAYS):
        d = float(meas[j])
        f = pred.forward(d, odo[j], v)
        b, t = f.bottom_left, f.top_right
        endpoint = bool(env.intersects(sdsl.Voxel_R3(sdsl.R3(b[0] - eb, b[1] - eb, b[2]), sdsl.R3(t[0] + eb, t[1] + eb, t[2]))))
        rec = {"ray": j, "d": round(d, 4), "endpoint": endpoint}
        if check:
            tol = cfg.get("tol_factor", 1.0) * diam + d * dth + eb
            casts = [env.measure_distance(sdsl.R3(x, y, th + OFFS[j])) for (x, y) in xy for th in (mt, bl[2], tr[2])]
            best = min(casts, key=lambda c: abs(c - d))
            rec.update(tol=round(tol, 4), nearest_cast=round(best, 4) if best < 1e9 else None,
                       first_hit=bool(abs(best - d) <= tol))
        rec["match"] = endpoint and rec.get("first_hit", True)
        if d < 0:                       # the predicate skips negative ranges ("invalid measurement")
            rec["match"] = False
            rec["skipped_negative"] = True
        out.append(rec)
    return out


def analyse(env, pose, meas, cfg):
    """None if the truth survives every level, else a dict describing the first failing level."""
    pred, odo = make_pred(env, meas, cfg)
    need = math.ceil(cfg["kk"] * N_RAYS)
    for lvl, (bl, tr) in enumerate(truth_chain(env, pose)):
        m = pred.count_matches(sdsl.Voxel_R3(sdsl.R3(*bl), sdsl.R3(*tr)))
        if m < need:
            return {"level": lvl, "matches": int(m), "needed": need, "voxel_bl": bl, "voxel_tr": tr,
                    "voxel_xy_size": round(tr[0] - bl[0], 4), "voxel_dtheta": round(tr[2] - bl[2], 5),
                    "rays": per_ray(env, pred, odo, meas, cfg, bl, tr)}
    return None


def truth_lost_full(env, pose, meas, cfg):
    """Run the real localization; True if no returned voxel contains the true pose."""
    pred, _ = make_pred(env, meas, cfg)
    voxels = sdsl.localize_omp_forkjoin_3d(env.bounding_box(), pred, DEPTH, timeout=0.0, verbose=False)
    x, y, z = pose[0], pose[1], pose[2] % (2 * math.pi)
    return not any(v.bottom_left[0] <= x <= v.top_right[0] and v.bottom_left[1] <= y <= v.top_right[1]
                   and v.bottom_left[2] <= z <= v.top_right[2] for v in voxels)


def harness_starts(pgm, env, n=30, seed=1):
    """The start poses tests/experiment_movement.py draws for --seed 1 on this map."""
    random.seed(seed)
    xmin, ymin = pgm.origin_x, pgm.origin_y
    xmax, ymax = xmin + pgm.width * pgm.resolution, ymin + pgm.height * pgm.resolution
    starts = []
    for _ in range(n):
        for _ in range(300):
            x0, y0 = random.uniform(xmin, xmax), random.uniform(ymin, ymax)
            if env.contains(sdsl.R3(x0, y0, 0.0)):
                break
        starts.append((x0, y0, random.uniform(0.0, 2 * math.pi)))
    return starts


def find(args):
    if not HAS_FIRST_HIT:
        sys.exit("find needs an sdsl core with the first-wall check (first_hit / count_matches)")
    pgm, env = load_env()
    rng = np.random.default_rng(args.seed)
    poses = [("harness_seed1_rep%d" % i, p) for i, p in enumerate(harness_starts(pgm, env))]
    bb = env.bounding_box()
    while len(poses) < 30 + args.random_poses:      # extra poses where the robot fits
        x = rng.uniform(bb.bottom_left[0], bb.top_right[0])
        y = rng.uniform(bb.bottom_left[1], bb.top_right[1])
        if env.contains(sdsl.R3(x, y, 0.0)) and clearance(env, x, y) >= ROBOT_RADIUS:
            poses.append(("random_valid_%d" % (len(poses) - 30), (x, y, rng.uniform(0, 2 * np.pi))))

    cases, stats = [], {}
    for name, pose in poses:
        clean = np.array([env.measure_distance(sdsl.R3(pose[0], pose[1], pose[2] + a)) for a in OFFS])
        clr = clearance(env, pose[0], pose[1])
        fits = bool(clr >= ROBOT_RADIUS)
        for draw in range(args.draws):
            meas = clean.copy()
            idx = rng.choice(N_RAYS, N_CORRUPT, replace=False)
            meas[idx] *= rng.uniform(0.1, 1.0, N_CORRUPT)
            noise = rng.normal(0.0, NOISE_SIGMA, N_RAYS)
            meas = meas + noise
            for cname, cfg in CONFIGS.items():
                st = stats.setdefault((cname, fits), [0, 0])
                st[1] += 1
                fail = analyse(env, pose, meas, cfg)
                if fail is None:
                    continue
                st[0] += 1
                corrupted = sorted(int(i) for i in idx)
                for r in fail["rays"]:
                    j = r["ray"]
                    r["corrupted"] = j in corrupted
                    r["clean_d"] = round(float(clean[j]), 4) if clean[j] < 1e9 else None
                    r["noise"] = round(float(noise[j]), 4)
                    r["label"] = None
                    if r["match"]:
                        r["why"] = "ok"
                    elif r["corrupted"] and not r.get("skipped_negative") and clean[j] < 1e9:
                        r["why"] = "corrupted (expected miss)"
                    elif r.get("skipped_negative"):
                        r["label"] = "negative_range"
                        r["why"] = "measured range is negative, ray skipped (true range %.4f m + noise)" % clean[j]
                    elif clean[j] > 1e9:
                        r["label"] = "ray_leaves_map"
                        r["why"] = "ray leaves the map (infinite range)"
                    elif not r["endpoint"]:
                        r["label"] = "endpoint_noise"
                        r["why"] = "clean ray fails the end-point test (noise %.4f m vs error bound %.4f m)" % (noise[j], cfg["eb"])
                    else:
                        r["label"] = "first_wall"
                        r["why"] = "clean ray fails the first-wall test"
                causes = sorted({r["label"] for r in fail["rays"] if r["label"]})
                cases.append({"id": len(cases), "pose_name": name, "draw": draw, "config": cname, "config_args": cfg,
                              "pose": [float(pose[0]), float(pose[1]), float(pose[2])],
                              "causes": causes, "clearance": round(float(clr), 3), "robot_fits": fits,
                              "measurements": [float(m) if m < 1e300 else "inf" for m in meas],
                              "corrupted_rays": corrupted, **fail})
    # Same scan under the old predicate: is the loss older than the first-wall check?
    lost_old = {(c["pose_name"], c["draw"]) for c in cases if c["config"] == "old"}
    for c in cases:
        c["also_lost_with_old_predicate"] = (c["pose_name"], c["draw"]) in lost_old
    summary = [{"config": c, "robot_fits": f, "truth_lost": s[0], "steps": s[1]} for (c, f), s in sorted(stats.items())]
    json.dump({"map": MAP_YAML, "n_rays": N_RAYS, "depth": DEPTH, "noise_sigma": NOISE_SIGMA, "n_corrupt": N_CORRUPT,
               "robot_radius": ROBOT_RADIUS, "draws_per_pose": args.draws, "configs": CONFIGS, "labels": LABELS,
               "summary": summary, "cases": cases}, open(args.out, "w"), indent=1)
    for s in summary:
        print(f"{s['config']:<16} robot_fits={s['robot_fits']!s:<5} truth lost {s['truth_lost']}/{s['steps']}")
    print(f"wrote {len(cases)} cases to {args.out}")


def check(args):
    _, env = load_env()
    data = json.load(open(args.cases))
    full = args.full or not HAS_FIRST_HIT
    if not HAS_FIRST_HIT:
        print("this sdsl core has no first-wall check: replaying the 'old' cases with the full localization, "
              "skipping the first-hit cases")
    still = skipped = 0
    cases = [c for c in data["cases"] if (args.id is None or c["id"] == args.id)
             and (args.label is None or args.label in c["causes"])]
    for c in cases:
        if c["config_args"]["first_hit"] and not HAS_FIRST_HIT:
            skipped += 1
            continue
        meas = [float("inf") if m == "inf" else m for m in c["measurements"]]
        show = args.id is not None or args.verbose
        if show:
            print(f"case {c['id']} {c['pose_name']} draw {c['draw']} config {c['config']} causes {c['causes']} "
                  f"pose {[round(p, 3) for p in c['pose']]} clearance {c['clearance']} m")
        if full:
            lost = truth_lost_full(env, c["pose"], meas, c["config_args"])
            still += lost
            if show:
                print("  full localization:", "truth lost" if lost else "truth kept")
            continue
        fail = analyse(env, c["pose"], meas, c["config_args"])
        still += fail is not None
        if not show:
            continue
        if fail is None:
            print("  truth survives all levels now")
            continue
        print(f"  truth lost at level {fail['level']} (voxel {fail['voxel_xy_size']} m, {fail['voxel_dtheta']} rad): "
              f"{fail['matches']} matches, {fail['needed']} needed")
        for r in fail["rays"]:
            if not r["match"]:
                extra = f" nearest cast {r.get('nearest_cast')} tol {r.get('tol')}" if "tol" in r else ""
                tag = " [corrupted]" if r["ray"] in c["corrupted_rays"] else ""
                print(f"    ray {r['ray']:2d}{tag}: d {r['d']} endpoint {r['endpoint']}{extra}")
    print(f"{still}/{len(cases) - skipped} cases still lose the truth" + (f" ({skipped} first-hit cases skipped)" if skipped else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--out", required=True)
    f.add_argument("--draws", type=int, default=20, help="noise draws per pose")
    f.add_argument("--random-poses", type=int, default=200, help="extra random poses where the robot fits")
    f.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("check")
    c.add_argument("cases")
    c.add_argument("--id", type=int, default=None)
    c.add_argument("--label", choices=sorted(LABELS), default=None, help="only cases with this cause")
    c.add_argument("--full", action="store_true", help="replay with the full localization call, not the truth chain")
    c.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    (find if a.cmd == "find" else check)(a)
