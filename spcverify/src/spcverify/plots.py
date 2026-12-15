"""
Comparison figures from scores.load() results: attributes (reliability) diagrams and
performance diagrams, one panel per hazard, every product on the same cases.

Probabilities are shown in percent. Reliability points sit at each band's area-weighted mean
probability (the level itself for outlooks under the step reading).
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from . import scores

MARKERS = ["s", "o", "^", "D", "v", "P", "X"]


def _styles(data, styles=None):
    """{name: (color, marker)} in product order."""
    styles = styles or {}
    return {name: styles.get(name, (f"C{i}", MARKERS[i % len(MARKERS)])) for i, name in enumerate(scores.names(data))}


def _hazards(data, hazards):
    first = data[scores.names(data)[0]]
    return [h for h in (hazards or ["torn", "wind", "hail"]) if h in first]


def _subtitle(data):
    s = data.get("_settings", {})
    parts = [f"{s.get('start', '')} to {s.get('end', '')}"]
    if s.get("months"):
        parts.append("months " + ",".join(str(m) for m in s["months"]))
    parts.append(f"reports: filter {s.get('report_filter')}, {s.get('radius_km')} km, {s.get('obs_threshold')}")
    if s.get("common"):
        parts.append("common cases")
    return "; ".join(parts)


def attributes(data, hazards=None, scale="linear", min_prob=0.01, min_days=10, n_boot=1000, ci=90,
               styles=None, title=None, rel=None):
    """
    Attributes diagrams, one panel per hazard.

    scale    : 'linear' (levels >= min_prob, percent axes) or 'log' (every level above 0)
    min_days : levels drawn on fewer days get open markers and no interval
    ci       : bootstrap interval (resampling whole days), in percent
    rel      : a reliability_table() result to reuse (saves recomputing the bootstrap)
    Shading: where a point adds to the Brier skill; dashed: no skill; dotted: climatology.
    Inset: share of the forecast area at each level (log scale).
    Returns (fig, rel).
    """
    st, hz = _styles(data, styles), _hazards(data, hazards)
    if rel is None:
        rel = scores.reliability_table(data, n_boot=n_boot, ci=ci)
    fig, axes = plt.subplots(1, len(hz), figsize=(5 * len(hz), 5.4), layout="constrained", squeeze=False)
    for ax, haz in zip(axes[0], hz):
        r = rel[rel.hazard == haz]
        first = r[r["product"] == scores.names(data)[0]]
        obar = 100 * first.intersect_area_km2.sum() / first.fcst_area_km2.sum()
        shown = r[(r.prob > 0) & ((r.prob >= min_prob) if scale == "linear" else (r.obs_freq > 0))]
        if scale == "linear":
            hi_val = np.nanmax(np.r_[shown.mean_p, shown.hi, shown.obs_freq]) * 100 if len(shown) else 100
            lim = (0.0, min(100.0, 10 * np.ceil(1.05 * hi_val / 10)))
            x = np.linspace(*lim, 400)
        else:
            lim = (5e-3, 100.0)
            x = np.geomspace(*lim, 400)
        no_skill = (x + obar) / 2
        ax.fill_between(x, np.where(x >= obar, no_skill, lim[0]), np.where(x >= obar, lim[1], no_skill),
                        color="0.93", zorder=0, lw=0)
        ax.plot(x, x, color="k", lw=0.9)
        ax.plot(x, no_skill, color="0.5", ls="--", lw=0.9)
        ax.axhline(obar, color="0.5", ls=":", lw=0.9)
        ax.axvline(obar, color="0.5", ls=":", lw=0.9)
        ins = ax.inset_axes([0.60, 0.07, 0.37, 0.28])
        for name, (color, marker) in st.items():
            p = shown[shown["product"] == name]
            big = p.days >= min_days
            bss = scores.prob_scores(r[r["product"] == name]).BSS
            xs, ys = 100 * p.mean_p, 100 * p.obs_freq
            ax.plot(xs[big], ys[big], marker=marker, color=color, ms=5, lw=1.2, label=f"{name}: BSS {bss:.3f}")
            ax.errorbar(xs[big], ys[big], yerr=[(ys - 100 * p.lo).clip(lower=0)[big], (100 * p.hi - ys).clip(lower=0)[big]],
                        fmt="none", ecolor=color, elinewidth=0.9, capsize=2)
            ax.plot(xs[~big], ys[~big], marker=marker, color=color, mfc="none", ms=5, ls="none")
            allp = r[(r["product"] == name) & (r.prob > 0)]
            ins.plot(100 * allp.mean_p, 100 * allp.fcst_area_km2 / r[r["product"] == name].fcst_area_km2.sum(),
                     marker=marker, color=color, ms=3, lw=0.8)
        ins.set_yscale("log")
        ins.yaxis.set_minor_formatter(NullFormatter())
        if scale == "log":
            ins.set_xscale("log")
        ins.tick_params(labelsize=6)
        ins.set_title("% of forecast area", fontsize=7)
        if scale == "log":
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
        n_cases = data[scores.names(data)[0]][haz].day.nunique()
        ax.set_title(f"{scores.HAZ_NAMES.get(haz, haz)}: {n_cases} days, climatology {obar:.2g}%", fontsize=10)
        ax.set_xlabel("forecast probability (%, band mean)")
        ax.set_ylabel("observed frequency (%)")
        ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle((title or "Reliability") + f"\n{_subtitle(data)}; bars: {ci}% interval resampling days; "
                 f"open markers: fewer than {min_days} days", fontsize=10)
    return fig, rel


def performance(data, hazards=None, min_label=0.02, styles=None, title=None):
    """
    Performance diagrams, one panel per hazard: one point per forecast threshold (prob >= level),
    each product at its own levels. Shading: CSI; dashed lines: bias. Labels: thresholds in percent
    from min_label up. Returns (fig, table of contingency rows for every product and hazard).
    """
    st, hz = _styles(data, styles), _hazards(data, hazards)
    sr, pod = np.meshgrid(np.linspace(0.001, 1, 400), np.linspace(0.001, 1, 400))
    fig, axes = plt.subplots(1, len(hz), figsize=(5 * len(hz), 5.2), layout="constrained", squeeze=False)
    tabs = []
    for ax, haz in zip(axes[0], hz):
        filled = ax.contourf(sr, pod, 1 / (1 / sr + 1 / pod - 1), levels=np.arange(0, 1.01, 0.1), cmap="Greys", alpha=0.45)
        lines = ax.contour(sr, pod, pod / sr, levels=[0.25, 0.5, 0.75, 1, 1.33, 2, 4], colors="0.4",
                           linestyles="--", linewidths=0.7)
        ax.clabel(lines, fmt="%g", fontsize=7)
        for name, (color, marker) in st.items():
            ct = scores.contingency(scores.level_table(data[name][haz]))
            tabs.append(ct.assign(product=name, hazard=haz))
            ct = ct[ct.fcst_ge > 0]
            best = ct.loc[ct.CSI.idxmax()] if len(ct) else None
            label = name if best is None else f"{name}: best CSI {best.CSI:.3f} (≥{100 * best.fcst_ge:g}%)"
            ax.plot(ct.SR, ct.POD, marker=marker, color=color, ms=4, lw=1.2, label=label)
            for p, s, d in zip(ct.fcst_ge, ct.SR, ct.POD):
                if p >= min_label:
                    ax.annotate(f"{100 * p:g}", (s, d), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=color)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title(f"{scores.HAZ_NAMES.get(haz, haz)}: {data[scores.names(data)[0]][haz].day.nunique()} days", fontsize=10)
        ax.set_xlabel("success ratio (1 - FAR)")
        ax.set_ylabel("probability of detection")
        ax.legend(loc="upper right", fontsize=7.5)
    fig.colorbar(filled, ax=axes, shrink=0.6, label="CSI")
    fig.suptitle((title or "Performance") + f"\n{_subtitle(data)}; labels: threshold (%)", fontsize=10)
    return fig, pd.concat(tabs, ignore_index=True)
