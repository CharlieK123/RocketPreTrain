"""Is a shard's row spacing the time that really passed? The ball in free flight is a clock: it loses 650 uu/s of upward speed every second."""
import numpy as np


def free_flight(a):
    """Ticks between neighbouring rows by gravity and by the dt column, while nothing touches the ball. a [T,70] shard units."""
    p, v = a[:, :3].astype(np.float64), a[:, 3:6].astype(np.float64) / 10
    dv = np.diff(v, axis=0)
    clear = (p[:, 2] > 220) & (p[:, 2] < 1800) & (np.abs(p[:, 0]) < 3800) & (np.abs(p[:, 1]) < 4800)
    # Air drag takes 3% of the speed a second, so sideways speed changes by a few uu/s at most.
    i = np.flatnonzero(clear[1:] & clear[:-1] & (np.abs(dv[:, :2]).max(1) < 12) & (dv[:, 2] < -5) & (dv[:, 2] > -160)
                       & (a[1:, 69] > 0) & (a[1:, 69] < .2))
    drag = -.03 * (v[i, 2] + v[i + 1, 2]) / 2
    return np.stack((-dv[i, 2] / (650 - drag) * 120, a[i + 1, 69].astype(np.float64) * 120), 1)


def report(stored, meta, events=None, replays=150):
    spans = [(r, slice(r["start"], r["start"] + r["length"])) for r in meta["replays"][:replays] if r["length"] > 100]
    t = [free_flight(stored[s].astype(np.float32)) for _, s in spans]
    ratio = np.array([x[:, 0].sum() / x[:, 1].sum() for x in t if len(x) > 50])
    t = np.concatenate(t)
    off = t[:, 0] - t[:, 1]
    print(f"  Time between rows by gravity / by the dt column: {t[:, 0].sum() / t[:, 1].sum():.3f} overall, per replay "
          + " / ".join(f"{v:.3f}" for v in np.percentile(ratio, (5, 50, 95))) + f" ({len(t):,} rows of free flight; 1.000 is right)")
    print("  Gravity minus dt, ticks, 1/5/25/50/75/95/99th percentile: "
          + " / ".join(f"{v:+.1f}" for v in np.percentile(off, (1, 5, 25, 50, 75, 95, 99))))
    d = np.concatenate([stored[s][1:, 69].astype(np.float64) for _, s in spans]) * 120
    common = np.bincount(np.clip(np.rint(d), 0, 30).astype(int), minlength=31) / len(d)
    print("  Row spacing in whole ticks: " + ", ".join(f"{k}: {v:.0%}" for k, v in enumerate(common) if v >= .01))
    keys = [k for k in ("play_seconds", "duration", "native_frames") if all(k in r for r, _ in spans)]
    total = np.array([stored[s][:, 69].astype(np.float64).sum() for _, s in spans])
    for k in keys:
        x = total / np.maximum(np.array([float(r[k] or np.nan) for r, _ in spans]), 1e-9)
        print(f"  Sum of dt / {k}: 5/50/95th percentile " + " / ".join(f"{v:.4f}" for v in np.nanpercentile(x, (5, 50, 95))))
    print("  Dates: " + " to ".join(sorted(str(r.get("date", "?"))[:10] for r, _ in spans)[:: max(1, len(spans) - 1)][:2]), flush=True)
