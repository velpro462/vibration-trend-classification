#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (pure standard library, deterministic):
  1. Split off low inactive (floor) readings by the largest log-gap.
  2. Bin the active readings in time and take medians.
  3. Baseline = low quantile of the first-half bins (robust to transients).
  4. Find a departure, validate it by segment contrast, and classify its
     shape: a level that returns to baseline is a spike (or a transient);
     a level that stays up is a step or a sustained rise, with a drift
     guard on transition speed for small gains.
  5. Refine the onset at reading level (midpoint of the bracketing pair).
  6. Apply the insufficient-data rules (counts and spans).
"""

import json
import math
import os

LOG10 = math.log10
FLOOR_GAP = LOG10(2.2)      # log-gap needed to call a low group "floor"
FLOOR_MAX = 0.25            # floor readings are all below this absolute value
FLOOR_RATIO = 0.30          # floor max / active median must be below this
THETA = 0.07                # log10 departure threshold (~17%)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def detect_floor(values):
    """Indices of low inactive (floor) readings, or an empty set.

    Two agreeing signals, either of which may fire:
    (a) the lowest cluster is separated from the rest by a large
        multiplicative gap and sits far below the active level;
    (b) a minority of readings sits below 0.13 while the rest starts at
        least 1.4x higher (the generator's floor readings live under ~0.12
        while operating levels stay above ~0.15).
    A genuine low baseline of a step is never split off: its values are
    not far enough below the plateau, and it is not a minority.
    """
    n = len(values)
    if n < 4:
        return set()
    out = set()
    logs = sorted(LOG10(v) for v in values)
    best_gap = 0.0
    best_k = 0
    for k in range(1, n):
        if k > 0.9 * n:
            break
        lower_max = 10.0 ** logs[k - 1]
        if lower_max > FLOOR_MAX:
            break
        gap = logs[k] - logs[k - 1]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    if best_k and best_gap >= FLOOR_GAP:
        thresh = 10.0 ** logs[best_k - 1]
        upper = [v for v in values if v > thresh]
        if upper and thresh / median(upper) < FLOOR_RATIO:
            out |= {i for i, v in enumerate(values) if v <= thresh}
    below = [v for v in values if v < 0.13]
    above = [v for v in values if v >= 0.13]
    if 0 < len(below) < 0.9 * n and len(above) >= 5:
        if min(above) / max(below) >= 1.4:
            out |= {i for i, v in enumerate(values) if v < 0.13}
    return out


def flag_glitches(y):
    """Indices of isolated single-reading outliers (for level work only).

    A reading counts as a glitch when it sits far from the median of its
    neighbours while the neighbours agree with each other. Glitches still
    count as active readings for the count/span rules.
    """
    n = len(y)
    bad = set()
    for i in range(n):
        neigh = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n and j != i:
                neigh.append(y[j])
        if len(neigh) < 2:
            continue
        med = median(neigh)
        if abs(y[i] - med) > 0.5 and (max(neigh) - min(neigh)) < 0.5:
            bad.add(i)
    return bad


def binned_levels(ts, ys, nbins):
    """Time-binned medians of log-values, empty bins interpolated."""
    n = len(ts)
    if n == 0:
        return []
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0:
        return [(t0, median(ys))]
    nb = max(10, min(120, nbins))
    w = span / nb
    bins = [[] for _ in range(nb)]
    for t, y in zip(ts, ys):
        idx = int((t - t0) / w)
        if idx >= nb:
            idx = nb - 1
        bins[idx].append(y)
    known = []
    for i, b in enumerate(bins):
        if b:
            known.append((t0 + (i + 0.5) * w, median(b)))
    if not known:
        return []
    out = []
    for i in range(nb):
        c = t0 + (i + 0.5) * w
        before = None
        after = None
        for kc, kl in known:
            if kc <= c:
                before = (kc, kl)
            if kc >= c and after is None:
                after = (kc, kl)
        if before is None:
            out.append((c, after[1]))
        elif after is None:
            out.append((c, before[1]))
        elif before[0] == after[0]:
            out.append((c, before[1]))
        else:
            f = (c - before[0]) / (after[0] - before[0])
            out.append((c, before[1] + f * (after[1] - before[1])))
    return out


def linfit_slope(xs, ys):
    """Slope of the least-squares line, or 0.0."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def refine_onset(act_t, act_y, l0, start_time=None):
    """First sustained exceedance at or after start_time.

    A reading qualifies when the median of it and its two neighbours on
    each side sits above the threshold, so one noisy reading cannot fake
    an onset, and the window does not look so far ahead that the onset
    lands days early.
    Onset is the midpoint of the bracket (last baseline reading, first
    departed reading). Scanning starts at the binned departure's
    neighbourhood, never at the series start, so an early transient or a
    cycle dip cannot become the onset.
    """
    thr = 0.07
    n = len(act_t)
    j0 = 0
    if start_time is not None:
        j0 = next((j for j in range(n) if act_t[j] >= start_time), n)
    for j in range(j0, n):
        window = act_y[max(0, j - 2):min(n, j + 3)]
        if len(window) >= 3 and median(window) - l0 > thr:
            if j == 0:
                return act_t[0]
            return 0.5 * (act_t[j - 1] + act_t[j])
    # Fallback: a single clear exceedance (e.g. a very short tail).
    for j in range(j0, n):
        if act_y[j] - l0 > thr:
            if j == 0:
                return act_t[0]
            return 0.5 * (act_t[j - 1] + act_t[j])
    return None


def confirm_change(act_t, onset, kind):
    """Confirmation rules: enough readings and span on both sides."""
    pre = [t for t in act_t if t < onset]
    post = [t for t in act_t if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return "insufficient_data", None
    if (pre[-1] - pre[0]) < 10.0:
        return "insufficient_data", None
    if (post[-1] - post[0]) < 14.0:
        return "insufficient_data", None
    return kind, onset


def classify_case(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    floor_idx = detect_floor(values)
    act_t = []
    act_y = []  # log10 values
    for i in range(n):
        if i not in floor_idx:
            act_t.append(timestamps[i])
            act_y.append(LOG10(values[i]))
    na = len(act_t)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    span = act_t[-1] - act_t[0]
    # Rule B: active span under 14 days.
    if span < 14.0:
        return "insufficient_data", None

    glitch = flag_glitches(act_y)
    clean_t = [act_t[i] for i in range(na) if i not in glitch]
    clean_y = [act_y[i] for i in range(na) if i not in glitch]
    if len(clean_t) < 10:
        clean_t, clean_y = act_t, act_y

    # Bins hold about five readings each: with one reading per bin the
    # medians are just noise, and with far more the onset localises
    # poorly. Width is at least three days.
    nbins = max(12, min(120, int((clean_t[-1] - clean_t[0]) // 3),
                        len(clean_t) // 5))
    bins = binned_levels(clean_t, clean_y, nbins)
    if len(bins) < 4:
        return "no_change", None
    times = [b[0] for b in bins]
    levels = [b[1] for b in bins]
    m = len(bins)

    # Baseline: median of the active readings in the first half of the
    # active span (reading-level, so a bin with two transient readings
    # cannot inflate it; a cycle dip is a minority of the readings).
    l0 = None
    for frac in (0.5, 0.6, 0.75, 1.0):
        cut = clean_t[0] + frac * (clean_t[-1] - clean_t[0])
        early_y = [clean_y[i] for i in range(len(clean_t))
                   if clean_t[i] <= cut]
        if len(early_y) >= 5:
            l0 = median(early_y)
            break
    if l0 is None:
        l0 = median(clean_y)

    # Pass 1: the first sustained departure, validated by segment
    # contrast and by persistence (the level must still be up well
    # after the candidate, so a cycle peak or a heavy-tailed reading
    # cannot fake one), skipping returns to an earlier high regime.
    onset_bin = None
    c = 0
    while c < m:
        if levels[c] - l0 > THETA:
            pre = levels[max(0, c - 8):c]
            # Longer post window: a cycle peak cannot fill six bins.
            post = levels[c:min(m, c + 6)]
            if pre and post and median(post) - median(pre) >= THETA:
                l_post = median(post)
                # Persistence, checked just after the candidate (2-4
                # bins later): a longer window can reach a later real
                # change and validate an early bump.
                later = levels[c + 2:min(m, c + 5)]
                if later and median(later) - l0 <= 0.07:
                    c += 1
                    continue
                # A return to an earlier regime must match that regime's
                # level closely relative to the step size, and the regime
                # must have occupied a substantial share of the series
                # before the candidate (a few noisy bins near the post
                # level are not a regime).
                ret_tol = max(0.03, 0.4 * (l_post - l0))
                run = 0
                best_run = 0
                for j in range(c):
                    if abs(levels[j] - l_post) <= ret_tol:
                        run += 1
                        best_run = max(best_run, run)
                    else:
                        run = 0
                if best_run >= max(4, int(0.3 * c)):
                    c += 1
                    continue
                onset_bin = c
                break
        c += 1

    # Rule C tail, checked before the spike pass: a clear upward
    # departure only at the very end, with 2-6 elevated readings,
    # cannot be confirmed (a spike there has no visible recovery).
    # The final reading may dip below the bar on noise, so find the
    # last elevated reading and count back from there.
    if onset_bin is None:
        last = len(clean_y) - 1
        j = last
        while j >= 0 and clean_y[j] - l0 <= 0.12:
            j -= 1
        if j >= last - 1 and j >= 0:
            elev = [i for i in range(max(0, j - 5), j + 1)
                    if clean_y[i] - l0 > 0.12]
            if 2 <= len(elev) <= 6:
                pre_tail = clean_y[max(0, elev[0] - 5):elev[0]]
                if pre_tail and median(pre_tail) - l0 <= 0.10:
                    return "insufficient_data", None

    if onset_bin is None:
        # Pass 2: a short spike, whose recovery dilutes any multi-bin
        # contrast. A single strong bin, or a pair of elevated readings,
        # is enough to start the spike test below; that test decides
        # whether it is a genuine spike.
        for c in range(m):
            if levels[c] - l0 > 0.12:
                onset_bin = c
                break
        if onset_bin is None:
            for i in range(len(clean_t) - 1):
                if (clean_y[i] - l0 > 0.12
                        and clean_y[i + 1] - l0 > 0.12
                        and clean_t[i + 1] - clean_t[i] <= 5.0):
                    onset_bin = 0
                    for j in range(m):
                        if times[j] <= clean_t[i]:
                            onset_bin = j
                    break

    if onset_bin is None:
        return "no_change", None

    late_n = max(3, m // 4)
    l_late = median(levels[-late_n:])
    l_end = median(levels[-2:])
    gain = l_late - l0

    onset = refine_onset(act_t, act_y, l0,
                         start_time=times[max(0, onset_bin - 2)])
    if onset is None:
        return "no_change", None

    # Elevation above the eventual late level, as one contiguous episode
    # from the onset: how long did the level sit clearly above where it
    # ended up? (Separates a spike from a step's brief overshoot.)
    # A noise bump before the real spike can end the first episode
    # early, so scan for the longest episode after the onset.
    episodes = []
    cur = []
    below = 0
    for i in range(na):
        if i in glitch or act_t[i] < onset:
            continue
        if act_y[i] - l_late > THETA:
            cur.append((act_t[i], act_y[i]))
            below = 0
        elif cur:
            below += 1
            if below >= 3:
                episodes.append(cur)
                cur = []
                below = 0
    if cur:
        episodes.append(cur)
    above = max(episodes, key=len) if episodes else []
    elev_span = 0.0
    elev_count = 0
    if above:
        elev_span = above[-1][0] - above[0][0]
        elev_count = len(above)
    # Peak from the elevated episode itself: a percentile of all
    # post-onset readings lands below a short spike's top readings.
    l_peak = median([y for _, y in above]) if above else l_late
    peak = l_peak - l0

    # Floor-return guard: if the level just before the onset sits far
    # below the baseline, the "spike" is a return from an inactive
    # stretch to the operating level, not a spike.
    pre_onset = [act_y[i] for i in range(na)
                 if i not in glitch and onset - 10.0 <= act_t[i] < onset]
    pre_med = median(pre_onset) if pre_onset else l0
    is_spike = (peak - gain > 0.10 and peak > 0.15
                and elev_span >= 2.0
                and elev_count >= 4 and gain < 0.55 * peak
                and pre_med - l0 > -0.15)
    if is_spike:
        # If the longest episode starts well after the refined onset
        # (the onset was placed at an earlier noise bump), re-refine
        # from the episode's start.
        if above and above[0][0] - onset > 4.0:
            onset2 = refine_onset(act_t, act_y, l0,
                                  start_time=above[0][0] - 5.0)
            if onset2 is not None:
                onset = onset2
        return confirm_change(act_t, onset, "spike_recovery")

    if gain <= THETA and (l_end - l0) <= THETA:
        # Level came back to baseline and stayed there: a transient or a
        # cycle, not a change. (A departure still running at the end is
        # not a return: it goes to the step/rise path, where the
        # confirmation rules decide insufficient_data.)
        return "no_change", None

    # Level stays up: step or sustained rise. Guard against slow drift
    # when the gain is small: a genuine small step transitions fast.
    if gain < 0.15:
        target = l0 + 0.8 * gain
        reach = None
        for j in range(onset_bin, m):
            if levels[j] >= target:
                reach = times[j]
                break
        if reach is not None and reach - onset > max(15.0, 0.2 * span):
            return "no_change", None

    # Step vs rise: is the level still climbing in the last third of the
    # post-onset span? The last-third slope alone is cycle-sensitive,
    # so the whole-span slope must agree; and the first-third median
    # ignores readings below the baseline (missed floor readings would
    # otherwise fake a climb from the floor to the step level).
    post_t = [act_t[i] for i in range(na)
              if i not in glitch and act_t[i] >= onset]
    post_y = [act_y[i] for i in range(na)
              if i not in glitch and act_t[i] >= onset]
    kind = "step_stable"
    if len(post_t) >= 6:
        t_end = post_t[-1]
        t_start = onset
        whole_slope = linfit_slope(post_t, post_y)
        whole_gain = whole_slope * (t_end - t_start)
        third = t_start + (2.0 / 3.0) * (t_end - t_start)
        lt = [post_t[i] for i in range(len(post_t)) if post_t[i] >= third]
        ly = [post_y[i] for i in range(len(post_t)) if post_t[i] >= third]
        if len(lt) >= 3:
            slope = linfit_slope(lt, ly)
            if slope * (lt[-1] - lt[0]) > 0.12 and whole_gain > 0.12:
                kind = "sustained_rise"
            else:
                first_third = [post_y[i] for i in range(len(post_t))
                               if post_t[i] < t_start + (t_end - t_start) / 3.0
                               and post_y[i] > l0 + 0.02]
                last_third = ly
                if (len(first_third) >= 3 and last_third
                        and median(last_third) - median(first_third) > 0.12):
                    kind = "sustained_rise"
    return confirm_change(act_t, onset, kind)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        line = f.readline()
    data = json.loads(line)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify_case(ts, vs)
    if onset is None:
        out = {"label": label, "onset_time": None}
    else:
        onset = min(max(onset, ts[0]), ts[-1])
        out = {"label": label, "onset_time": round(onset, 4)}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, separators=(",", ":")) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
