#!/usr/bin/env python3
"""Radar breakout: which small Roblox games will pass 100k visits in 30 days.

Usage: main.py [snapshot.in] [answer.out]
Without arguments it takes the first /input/*.in file and writes the
answer to /output/<same stem>.out. Pure standard library, deterministic,
no network access.

Idea
----
Every game in the snapshot carries 14 days of daily visits plus a few
lifetime stats. A breakout is a game under 25k total visits whose next
30 days push it past 100k. That is mostly a question of momentum: how
high the recent daily level already is, how steadily it climbs, and
whether the climb is real or a one-day spike that will fade.

So each eligible game is turned into a set of signals (recent level,
log-slopes over the whole window and over the last week, acceleration,
favorites ratio, session length, age, spike checks, smoothness of the
climb, a new-launch flag, and the platform drift of the big games),
standardised, and fed to a logistic model fitted offline on the 12
public practice snapshots. Games are ranked by predicted probability;
only games above the pick floor make the list, at most 10.

Two hard-won corrections are baked in:

* New launches are distrusted. A game with five or fewer nonzero days
  has its log-slope estimated from three to five points, so a steep
  rise looks far more certain than it is. A flat -0.5 on the logit
  trims those picks without touching established growers.
* Dead weeks are answered with an empty list. When the platform's big
  games drift down and almost no eligible game grows strongly, nothing
  in that week breaks out; an empty list scores full marks there while
  any pick scores zero. The same applies when the platform drift alone
  falls under 0.90, which catches quiet weeks the product test misses.
"""
import glob
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted logistic model.
#
# Each row: (signal name, weight, mean, standard deviation). The weights
# were fitted offline on the 12 public practice snapshots; the means and
# deviations standardise each signal before it enters the logit. The
# intercept sits apart.
# ---------------------------------------------------------------------------
INTERCEPT = -3.5043

MODEL = [
    ("log_last3",   0.204,   4.7122, 1.5461),
    ("log_last",    0.2806,  4.7275, 1.571),
    ("slope",       0.1692,  0.0153, 0.0869),
    ("slope7",      0.063,   0.0146, 0.1431),
    ("accel",      -0.2174,  0.0082, 0.1498),
    ("fav",         0.1647,  0.0525, 0.0298),
    ("sess",        0.0958, 13.8987, 7.7481),
    ("log_age",    -0.0435,  3.5728, 1.5817),
    ("age_over45", -0.0013,  3.4435, 6.0039),
    ("log_spike",  -0.0395,  0.5406, 0.5169),
    ("spike2",     -0.0288,  0.2758, 0.7598),
    ("nz",          0.017,   0.8523, 0.2877),
    ("log_visits",  0.1491,  8.0603, 1.315),
    ("cons",        0.2478,  0.503,  0.22),
    ("ratio7",     -0.0199,  1.0811, 1.9313),
    ("slope_fav",   0.1999,  0.0085, 0.0519),
    ("slope_sess",  0.1683,  0.0117, 0.0676),
    ("slope_age",  -0.1527,  0.0269, 0.2225),
    ("new",         0.0281,  0.1437, 0.3507),
    ("new_last",    0.0824,  0.8372, 2.0807),
    ("plat",        0.229,   1.0857, 0.1607),
    ("smooth",     -0.2291,  0.3463, 0.2936),
    ("jump",        0.0776,  0.7865, 1.9746),
    ("age60",      -0.1298,  0.3751, 0.4841),
    ("new_growth", -0.0433, -0.0001, 0.0669),
]

# A game needs at least this predicted probability to be picked.
PICK_MIN = 0.15
# Distrust applied to the logit of a new launch (five or fewer nonzero
# days): its slope is noisy, so its probability is pulled down.
NEW_PENALTY = 0.5
# A week is dead when (platform drift) x (strong growers) falls below
# this, or when the platform drift alone falls below PLATFORM_FLOOR.
WEEK_PRODUCT_MIN = 10.0
PLATFORM_FLOOR = 0.90
# What counts as a "strong grower" for the week test: log-slope at least
# this and a recent daily level of at least this many visits.
STRONG_SLOPE = 0.10
STRONG_LEVEL = 300.0
# A game is a new launch when it has this many nonzero days or fewer.
NEW_DAYS = 5
# Only snapshots with at least this many games get the dead-week test;
# the brief's tiny example is too small for the heuristic to mean much.
WEEK_TEST_MIN_GAMES = 100


def ols_slope(xs, ys):
    """Ordinary least-squares slope of ys on xs; 0.0 when degenerate."""
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def window_log_slope(series, start=0, stop=None):
    """Log-slope of daily visits inside series[start:stop].

    Only days with visits > 0 take part; their x is the position inside
    the window (0, 1, 2, ...), their y is the natural log of the visits.
    """
    xs, ys = [], []
    for pos, value in enumerate(series[start:stop]):
        if value > 0:
            xs.append(pos)
            ys.append(math.log(value))
    return ols_slope(xs, ys)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def signals(game, platform):
    """All model signals for one game, as a name -> value dict."""
    daily = game["daily_visits"]
    n = len(daily)
    nonzero = sum(1 for v in daily if v > 0)
    recent3 = mean(daily[-3:])
    recent7 = mean(daily[-7:])
    early7 = mean(daily[:7])
    slope_all = window_log_slope(daily)
    slope_week = window_log_slope(daily, n - 7, n)
    slope_early = window_log_slope(daily, 0, 7)
    # Reference levels just before the last three days, used by the
    # spike checks: four days for the three-day peak, three days for
    # the jump.
    pre_peak = daily[max(0, n - 7):n - 3]
    pre_jump = daily[max(0, n - 7):n - 4]
    base_peak = mean(pre_peak)
    base_jump = mean(pre_jump)
    peak_ratio = max(daily[-3:]) / base_peak if base_peak > 0 else 1.0
    # Day-over-day log changes across the last six transitions; they
    # give both the steadiness (share of up-days) and the roughness
    # (spread of the changes) of the recent climb.
    steps = []
    for i in range(max(1, n - 6), n):
        if daily[i - 1] > 0 and daily[i] > 0:
            steps.append(math.log(daily[i] / daily[i - 1]))
    if steps:
        steadiness = sum(1 for s in steps if s >= 0) / len(steps)
    else:
        steadiness = 0.5
    if len(steps) >= 3:
        step_mean = mean(steps)
        roughness = math.sqrt(
            sum((s - step_mean) ** 2 for s in steps) / len(steps))
    else:
        roughness = 0.5
    fav_ratio = game["favorites"] / game["visits"] if game["visits"] else 0.0
    age = game["days_since_release"]
    over45 = max(0.0, age - 45) / 20.0
    is_new = 1.0 if nonzero <= NEW_DAYS else 0.0
    first_seen = 0
    for v in daily:
        if v > 0:
            first_seen = v
            break
    if nonzero <= NEW_DAYS and first_seen > 0:
        launch_growth = math.log(daily[-1] / first_seen) / max(1, nonzero - 1)
    else:
        launch_growth = 0.0
    return {
        "log_last3": math.log(recent3 + 1),
        "log_last": math.log(daily[-1] + 1),
        "slope": slope_all,
        "slope7": slope_week,
        "accel": slope_week - slope_early,
        "fav": fav_ratio,
        "sess": game["avg_session_min"],
        "log_age": math.log(age),
        "age_over45": over45,
        "log_spike": math.log(max(daily) / recent3) if recent3 > 0 else 0.0,
        "spike2": math.log(peak_ratio),
        "nz": nonzero / 14.0,
        "log_visits": math.log(game["visits"] + 1),
        "cons": steadiness,
        "ratio7": math.log((recent7 + 1) / (early7 + 1)),
        "slope_fav": slope_all * fav_ratio * 10,
        "slope_sess": slope_all * game["avg_session_min"] / 20,
        "slope_age": slope_all * over45,
        "new": is_new,
        "new_last": is_new * math.log(daily[-1] + 1),
        "plat": platform,
        "smooth": roughness,
        "jump": math.log((recent3 + 1) / (base_jump + 1)),
        "age60": 1.0 if age >= 60 else 0.0,
        "new_growth": launch_growth,
    }


def sigmoid(z):
    """Logistic function with the tails clamped to avoid overflow."""
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def breakout_chance(sig):
    """Predicted breakout probability from a signals dict."""
    z = INTERCEPT
    for name, weight, mu, sd in MODEL:
        z += weight * (sig[name] - mu) / sd
    # New launches: noisy slope, so pull the probability down.
    z -= NEW_PENALTY * sig["new"]
    return sigmoid(z)


def platform_drift(games):
    """Last-week vs first-week traffic of the big games (>=25k visits).

    A falling platform means the whole snapshot sits in a quiet spell.
    """
    big = [g for g in games if g["visits"] >= 25000]
    late = sum(sum(g["daily_visits"][-7:]) for g in big)
    early = sum(sum(g["daily_visits"][:7]) for g in big)
    return late / early if early > 0 else 1.0


def choose(snapshot):
    """Ranked list of at most 10 game ids, or [] for a dead week."""
    games = snapshot["games"]
    platform = platform_drift(games)
    scored = []
    strong = 0
    for g in games:
        if g["visits"] >= 25000:
            continue
        daily = g["daily_visits"]
        if window_log_slope(daily) >= STRONG_SLOPE and mean(daily[-3:]) >= STRONG_LEVEL:
            strong += 1
        scored.append((breakout_chance(signals(g, platform)), g["id"]))
    if len(games) >= WEEK_TEST_MIN_GAMES and (
            platform * strong < WEEK_PRODUCT_MIN or platform < PLATFORM_FLOOR):
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in scored if prob >= PICK_MIN][:10]


def resolve_paths():
    """(input path, output path) from argv, else the /input + /output pair."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    ins = sorted(glob.glob("/input/*.in")) or sorted(glob.glob("*.in"))
    if not ins:
        return None, None
    in_path = ins[0]
    stem = os.path.basename(in_path)
    stem = stem[:-3] if stem.endswith(".in") else stem
    return in_path, "/output/" + stem + ".out"


def main():
    in_path, out_path = resolve_paths()
    if in_path is None:
        return
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = choose(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
