#!/usr/bin/env python3
"""Undervisited Radar: spot the small Roblox games about to blow up.

A snapshot lists hundreds of Roblox games with 14 days of daily visits
plus lifetime stats. The job: name up to ten games under 25,000 total
visits that will pass 100,000 visits within the next 30 days, most
likely first. An empty list is a legal answer, and it is the right one
on a dead week, when nothing in the snapshot is going anywhere.

How it works
------------
Each eligible game is reduced to a bundle of measurements: how high
its recent daily traffic already sits, how fast and how steadily it is
climbing, whether the climb is a real trend or a one-day spike, how
sticky the game is (favourites, session length), how old it is, and
how the platform as a whole is moving. The measurements are
standardised and fed to a logistic model fitted offline on the twelve
public practice snapshots. Games are ordered by predicted probability
and only those clearing the floor are kept.

Two lessons from the practice set are built in:

* Brand-new games are not trusted at face value. With five or fewer
  nonzero days their log-slope comes from three to five points, so a
  steep rise looks far more certain than it is. A flat -0.5 on the
  logit pulls those picks back down.
* A dead week gets an empty list. When the big games' traffic drifts
  down and barely any small game is growing strongly, nothing breaks
  out; naming games there only costs points. The same holds when the
  platform drift alone drops under 0.90, which catches quiet weeks
  the product test misses.

Pure standard library, deterministic, no network. Usage:
    main.py [snapshot.in] [answer.out]
With no arguments it reads the first /input/*.in file and writes
/output/<same stem>.out.
"""
import glob
import json
import math
import os
import sys

# Fitted logistic model, one entry per signal: (weight, mean, sd).
# Fitted offline on the 12 public practice snapshots. The intercept is
# separate. These numbers are data from the fit, not code.
BIAS = -3.5043
COEF = {
    "log_last3":  (0.204, 4.7122, 1.5461),
    "log_last":   (0.2806, 4.7275, 1.571),
    "slope":      (0.1692, 0.0153, 0.0869),
    "slope7":     (0.063, 0.0146, 0.1431),
    "accel":      (-0.2174, 0.0082, 0.1498),
    "fav":        (0.1647, 0.0525, 0.0298),
    "sess":       (0.0958, 13.8987, 7.7481),
    "log_age":    (-0.0435, 3.5728, 1.5817),
    "age_over45": (-0.0013, 3.4435, 6.0039),
    "log_spike":  (-0.0395, 0.5406, 0.5169),
    "spike2":     (-0.0288, 0.2758, 0.7598),
    "nz":         (0.017, 0.8523, 0.2877),
    "log_visits": (0.1491, 8.0603, 1.315),
    "cons":       (0.2478, 0.503, 0.22),
    "ratio7":     (-0.0199, 1.0811, 1.9313),
    "slope_fav":  (0.1999, 0.0085, 0.0519),
    "slope_sess": (0.1683, 0.0117, 0.0676),
    "slope_age":  (-0.1527, 0.0269, 0.2225),
    "new":        (0.0281, 0.1437, 0.3507),
    "new_last":   (0.0824, 0.8372, 2.0807),
    "plat":       (0.229, 1.0857, 0.1607),
    "smooth":     (-0.2291, 0.3463, 0.2936),
    "jump":       (0.0776, 0.7865, 1.9746),
    "age60":      (-0.1298, 0.3751, 0.4841),
    "new_growth": (-0.0433, -0.0001, 0.0669),
}

FLOOR = 0.15           # minimum predicted probability to be picked
NEW_PENALTY = 0.5      # logit penalty for a new launch (<= NEW_DAYS nonzero days)
NEW_DAYS = 5
WEEK_MIN = 10.0        # dead week when plat * strong growers < this
PLAT_FLOOR = 0.90      # dead week when platform drift alone < this
STRONG_SLOPE = 0.10    # a strong grower's log-slope is at least this
STRONG_LEVEL = 300.0   # ... and its recent daily level at least this
MIN_GAMES = 100        # dead-week test only applies to full snapshots


def avg(xs):
    """Mean of a list, 0.0 when empty."""
    return sum(xs) / len(xs) if xs else 0.0


def log_trend(series, lo=0, hi=None):
    """OLS slope of log(daily visits) over a window of the series.

    Only days with visits above zero count; x is the position inside
    the window. Accumulated with running sums instead of means.
    Returns 0.0 when fewer than three usable days or no spread in x.
    """
    sx = sy = sxx = sxy = 0.0
    count = 0
    for pos, value in enumerate(series[lo:hi]):
        if value <= 0:
            continue
        y = math.log(value)
        sx += pos
        sy += y
        sxx += pos * pos
        sxy += pos * y
        count += 1
    if count < 3:
        return 0.0
    denom = count * sxx - sx * sx
    if denom == 0:
        return 0.0
    return (count * sxy - sx * sy) / denom


def recent_levels(daily):
    """Recent traffic levels: (last3 mean, last7 mean, first7 mean,
    peak of last 3 days, last day's visits)."""
    return (
        avg(daily[-3:]),
        avg(daily[-7:]),
        avg(daily[:7]),
        max(daily[-3:]),
        daily[-1],
    )


def recent_moves(daily):
    """Steadiness and roughness of the last few day-over-day moves.

    Returns (share of up-moves, spread of the log-changes). Both fall
    back to 0.5 when there is too little to measure.
    """
    n = len(daily)
    ups = 0
    total = 0
    changes = []
    for i in range(max(1, n - 6), n):
        before, after = daily[i - 1], daily[i]
        if before > 0 and after > 0:
            total += 1
            if after >= before:
                ups += 1
            changes.append(math.log(after / before))
    steady = ups / total if total else 0.5
    if len(changes) >= 3:
        mid = avg(changes)
        rough = math.sqrt(sum((c - mid) ** 2 for c in changes) / len(changes))
    else:
        rough = 0.5
    return steady, rough


def describe(game, platform):
    """Every model signal for one game, as a name -> value dict."""
    daily = game["daily_visits"]
    n = len(daily)
    live = sum(1 for v in daily if v > 0)
    last3, last7, first7, peak3, last_day = recent_levels(daily)
    slope_all = log_trend(daily)
    slope_week = log_trend(daily, n - 7, n)
    slope_early = log_trend(daily, 0, 7)
    steady, rough = recent_moves(daily)

    # Baselines for the spike checks: the days just before the recent
    # window, so a jump stands out against what came before it.
    before_peak = daily[max(0, n - 7):n - 3]
    before_jump = daily[max(0, n - 7):n - 4]
    base_peak = avg(before_peak)
    base_jump = avg(before_jump)
    spike = peak3 / base_peak if base_peak > 0 else 1.0

    visits = game["visits"]
    fav = game["favorites"] / visits if visits else 0.0
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    past45 = max(0.0, age - 45) / 20.0
    is_new = 1.0 if live <= NEW_DAYS else 0.0
    first_live = 0
    for v in daily:
        if v > 0:
            first_live = v
            break
    if live <= NEW_DAYS and first_live > 0:
        launch_growth = math.log(last_day / first_live) / max(1, live - 1)
    else:
        launch_growth = 0.0

    return {
        "log_last3": math.log(last3 + 1),
        "log_last": math.log(last_day + 1),
        "slope": slope_all,
        "slope7": slope_week,
        "accel": slope_week - slope_early,
        "fav": fav,
        "sess": sess,
        "log_age": math.log(age),
        "age_over45": past45,
        "log_spike": math.log(max(daily) / last3) if last3 > 0 else 0.0,
        "spike2": math.log(spike),
        "nz": live / 14.0,
        "log_visits": math.log(visits + 1),
        "cons": steady,
        "ratio7": math.log((last7 + 1) / (first7 + 1)),
        "slope_fav": slope_all * fav * 10,
        "slope_sess": slope_all * sess / 20,
        "slope_age": slope_all * past45,
        "new": is_new,
        "new_last": is_new * math.log(last_day + 1),
        "plat": platform,
        "smooth": rough,
        "jump": math.log((last3 + 1) / (base_jump + 1)),
        "age60": 1.0 if age >= 60 else 0.0,
        "new_growth": launch_growth,
    }


def squash(z):
    """Logistic function with the tails clamped to avoid overflow."""
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def score_game(feats):
    """Predicted breakout probability for one game's signals."""
    z = BIAS
    for name, (weight, mu, sd) in COEF.items():
        z += weight * (feats[name] - mu) / sd
    # A new launch's slope is estimated from a handful of points, so
    # its steep rise is less trustworthy than the model thinks.
    z -= NEW_PENALTY * feats["new"]
    return squash(z)


def platform_health(games):
    """Last-week traffic over first-week traffic for the big games.

    The big games (>=25k visits) set the mood of the whole snapshot:
    when their traffic is falling, the snapshot sits in a quiet spell.
    """
    big = [g for g in games if g["visits"] >= 25000]
    late = sum(sum(g["daily_visits"][-7:]) for g in big)
    early = sum(sum(g["daily_visits"][:7]) for g in big)
    return late / early if early > 0 else 1.0


def pick(snapshot):
    """Up to 10 game ids most likely to break out, or [] on a dead week."""
    games = snapshot["games"]
    health = platform_health(games)
    ranked = []
    strong = 0
    for game in games:
        if game["visits"] >= 25000:
            continue
        daily = game["daily_visits"]
        if log_trend(daily) >= STRONG_SLOPE and avg(daily[-3:]) >= STRONG_LEVEL:
            strong += 1
        ranked.append((score_game(describe(game, health)), game["id"]))
    if len(games) >= MIN_GAMES and (
            health * strong < WEEK_MIN or health < PLAT_FLOOR):
        return []
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in ranked if prob >= FLOOR][:10]


def paths():
    """(input, output) paths from argv, else the /input + /output pair."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    found = sorted(glob.glob("/input/*.in")) or sorted(glob.glob("*.in"))
    if not found:
        return None, None
    src = found[0]
    stem = os.path.basename(src)
    stem = stem[:-3] if stem.endswith(".in") else stem
    return src, "/output/" + stem + ".out"


def main():
    src, dst = paths()
    if src is None:
        return
    with open(src, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = pick(snapshot)
    folder = os.path.dirname(dst)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
