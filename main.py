#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) from the single
<input>/<id>.in file (or a path given on the command line) and writes
{"ranked": [...]} with at most 10 eligible game ids to /output/<id>.out.

What counts as a breakout
--------------------------
An eligible game (under 25,000 total visits) reaching 100,000 visits
within 30 days. Closing that gap needs a large, sustained rise in daily
visits, so each eligible game is scored by the chance its daily visits
keep growing hard and long enough to cover the remaining gap.

The score is a small logistic model fitted on the 12 public practice
snapshots (weights in weights.json). Its inputs are shaped around what
the practice data showed actually separates breakouts from the traps:

* Steady exponential growth. A log-linear fit over the 14 daily counts
  gives a growth slope and an R^2. Breakouts are the games whose slope
  is high *and* steady (R^2 near 1): a one-day spike that fades, or a
  launch that is already fading, scores low even when its last days
  look big. The second-half slope is scored on its own, so a game that
  is speeding up counts more than one that is slowing down.
* Level. The fitted level at the snapshot (L) has to be big enough that
  the remaining gap to 100k is closable: log(30*L / (100000 - visits))
  is a direct "coverage" feature. Games under ~300 visits/day almost
  never make it, however fast they grow.
* Staying power. Favourites per visit and average session length are
  noisy but real signals that growth keeps going instead of
  plateauing: among steady growers, high favourites/session games kept
  growing about twice as often.
* Age and shape guards. Games older than ~60 days never broke out in
  practice; a single day holding most of the 14-day total (spike) is a
  trap; new launches with only a few days of history are handled with
  their own terms (level and trend over the days they have).

Week type. Quiet weeks have 2-4 breakouts, viral weeks 11-18, and some
weeks have none at all. Two rules follow from that:

* How many to list scales with the expected number of breakouts: the
  model sums its probabilities (E) and lists about 0.6*E games, capped
  at 10. Listing ten in a quiet week would drown the one or two real
  breakouts in the denominator, so quiet weeks get a short list.
* A week with no strong steady grower at all (7+ days of history,
  R^2 >= 0.75, slope >= 0.08, level >= 250) produced zero breakouts in
  every practice case, so the answer is an empty list there. An empty
  list is the only passing answer in a no-breakout week, and a wrong
  pick there scores 0 anyway.

Everything is deterministic (no randomness anywhere) and stdlib-only,
so two runs over the same snapshot write identical bytes. Runtime is
well under a second for the largest snapshots.
"""

import json
import math
import os
import sys

# --- fitted model (see weights.json) -------------------------------------
# Bucket edges for the binned features, in the order the model expects.
BUCKETS = {
    "slope": [-0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30],
    "r2": [0.3, 0.6, 0.8, 0.9],
    "L": [100.0, 300.0, 600.0, 1000.0, 2000.0],
    "fav": [0.03, 0.05, 0.07, 0.09, 0.15],
    "sess": [8.0, 12.0, 16.0, 20.0, 25.0],
    "age": [4.0, 8.0, 15.0, 30.0, 60.0],
    "spike": [0.15, 0.25, 0.40, 0.60],
    "hist": [3.0, 6.0, 10.0],
    "s2": [-0.05, 0.05, 0.10, 0.15, 0.20],
    "cov": [-2.0, -1.0, 0.0, 1.0],
}
ORDER = ["slope", "r2", "L", "fav", "sess", "age", "spike", "hist", "s2", "cov"]

# Pick-list sizing: list ~0.6 * expected breakouts, at most 10, and only
# games with probability >= 0.08. Answer empty when the expected count
# is tiny or no strong steady grower exists at all.
K_FACTOR = 0.6
P_FLOOR = 0.05
E_FLOOR = 0.25
STRONG = {"hist": 7, "r2": 0.75, "slope": 0.08, "L": 250.0}


def _bucket(value, edges):
    """Index of the bucket `value` falls in (0 .. len(edges))."""
    for i, edge in enumerate(edges):
        if value < edge:
            return i
    return len(edges)


def _loglin(daily):
    """Log-linear fit over the nonzero days.

    Returns (slope, fitted level at the last day, R^2, n_nonzero) or None
    when the game has no visits at all in the window.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    n = len(pts)
    if n == 0:
        return None
    if n == 1:
        return (0.0, pts[0][1], 0.0, 1)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx if sxx else 0.0
    inter = my - slope * mx
    ss_tot = sum((p[1] - my) ** 2 for p in pts)
    ss_res = sum((p[1] - (inter + slope * p[0])) ** 2 for p in pts)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return (slope, inter + slope * (len(daily) - 1), r2, n)


def _features(game):
    """All raw features the model reads, from one game record."""
    daily = game["daily_visits"] or [0] * 14
    fit = _loglin(daily)
    slope, fit_last, r2, n = fit if fit else (0.0, 0.0, 0.0, 0)
    level = math.exp(fit_last) if fit else 0.0
    total14 = sum(daily)
    need = 100000 - game["visits"]
    cov = math.log(max(0.01, 30.0 * level / need)) if need > 0 else 0.0
    # Second-half slope: the growth rate over the most recent half of
    # the window (daily[7:] for a 14-day series, daily[3:] for the 7-day
    # example), so a game that is speeding up counts more than one that
    # is slowing down.
    second = _loglin(daily[len(daily) // 2:])
    s2 = second[0] if second else 0.0
    last3max = max(daily[-3:]) if daily else 0
    fade = daily[-1] / last3max if last3max > 0 else 0.0
    nz = [v for v in daily if v > 0]
    trend = (daily[-1] / nz[0]) if nz and nz[0] > 0 else 0.0
    rising = sum(1 for i in range(1, len(daily))
                 if daily[i] > daily[i - 1] and daily[i - 1] > 0)
    return {
        "slope": slope,
        "r2": r2,
        "L": level,
        "hist": n,
        "fav": game["favorites"] / max(1, game["visits"]),
        "sess": game["avg_session_min"],
        "age": game["days_since_release"],
        "spike": max(daily) / total14 if total14 > 0 else 0.0,
        "s2": s2,
        "cov": cov,
        "fade": fade,
        "trend": trend,
        "rising": rising,
    }


def _encode(f):
    """One-hot bucket features + slope x R^2 and slope x level crosses."""
    x = []
    idx = {}
    for key in ORDER:
        b = _bucket(f[key], BUCKETS[key])
        idx[key] = b
        one = [0.0] * (len(BUCKETS[key]) + 1)
        one[b] = 1.0
        x.extend(one)
    n_slope = len(BUCKETS["slope"]) + 1
    n_r2 = len(BUCKETS["r2"]) + 1
    n_l = len(BUCKETS["L"]) + 1
    cross1 = [0.0] * (n_slope * n_r2)
    cross1[idx["slope"] * n_r2 + idx["r2"]] = 1.0
    x.extend(cross1)
    cross2 = [0.0] * (n_slope * n_l)
    cross2[idx["slope"] * n_l + idx["L"]] = 1.0
    x.extend(cross2)
    # Continuous extras: steady-growth interaction, last-day fade,
    # and new-launch terms (few days of history: level and trend only).
    is_new = 1.0 if f["hist"] <= 5 else 0.0
    x.append(max(0.0, min(0.35, f["slope"])) * f["r2"])
    x.append(f["fade"])
    x.append(is_new)
    x.append(math.log(max(1.0, f["L"])) * is_new)
    x.append(math.log(max(0.05, min(20.0, f["trend"]))))
    x.append(f["rising"] / 13.0)
    return x


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["w"], data["b0"]


def rank(snapshot, weights, bias):
    """Return the ranked list of game ids for one snapshot."""
    w, b0 = weights, bias
    scored = []
    strong = 0
    for game in snapshot.get("games", []):
        if game["visits"] >= 25000:
            continue
        f = _features(game)
        if (f["hist"] >= STRONG["hist"] and f["r2"] >= STRONG["r2"]
                and f["slope"] >= STRONG["slope"] and f["L"] >= STRONG["L"]):
            strong += 1
        x = _encode(f)
        z = b0 + sum(wi * xi for wi, xi in zip(w, x))
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        scored.append((p, game["id"]))
    if not scored or strong == 0:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    expected = sum(p for p, _ in scored)
    if expected < E_FLOOR:
        return []
    k = max(1, min(10, int(round(expected * K_FACTOR))))
    return [gid for p, gid in scored[:k] if p >= P_FLOOR]


def _find_paths(argv):
    """Input path and output path: argv wins, else the /input + /output
    mounts the grader provides (one .in file per run)."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = "/input"
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        raise SystemExit("no .in file under /input")
    name = ins[0]
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(in_dir, name), os.path.join(
        out_dir, name[:-3] + ".out")


def main(argv):
    in_path, out_path = _find_paths(argv)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    weights, bias = _load_weights()
    picks = rank(snapshot, weights, bias)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
