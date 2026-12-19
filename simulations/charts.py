"""Figures for the Promotions, recovery and ablation experiments."""

import math

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import t

FAMILIES = {
    "gaussian": "Gaussian",
    "student": "Student",
    "vg": "VG",
    "nig": "NIG",
    "beta": "Beta",
    "poisson": "Poisson",
    "nb": "NB",
    "zinb": "ZINB",
}
CONTINUOUS = tuple(FAMILIES)[:5]
COUNTS = tuple(FAMILIES)[5:]
DESIGNS = ("iid", "conditional")
METRICS = ("mse", "mae", "kl", "crps")


def plot(scores, families, stem, OUT):
    fig, axes = plt.subplots(
        len(families),
        4,
        figsize=(10.5, 1.65 * len(families) + 0.7),
        squeeze=False,
        layout="constrained",
    )
    design_style = (("IID", "#2873a3"), ("State-dependent", "#b34f37"))
    for i, family in enumerate(families):
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            for design, (label, color) in zip(DESIGNS, design_style, strict=True):
                panel = scores[
                    (scores.family == family) & (scores.design == design) & (scores.windows <= 256)
                ]
                group = panel.groupby("windows")[metric]
                mean, margin = group.mean(), t.ppf(0.975, 9) * group.sem()
                x = np.arange(len(mean))
                ax.plot(x, mean, color=color, marker="o", markersize=3, label=label)
                ax.fill_between(
                    x, mean - margin, mean + margin, color=color, alpha=0.17, linewidth=0
                )
            if i == 0:
                ax.set_title(metric.upper(), fontsize=9)
            if j == 0:
                ax.set_ylabel(FAMILIES[family], fontsize=9)
            ax.set_xticks(range(4), ("32", "64", "128", "256") if i == len(families) - 1 else ())
            ax.tick_params(labelsize=7)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=9)
    fig.supxlabel("Overlapping training windows", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=240)
    plt.close(fig)


def window_curves(scores, out):
    plot(scores, CONTINUOUS, "known_law_windows_continuous", out)
    plot(scores, COUNTS, "known_law_windows_counts", out)


def rmse_plot(data, HERE):
    families = ["Gaussian", "Student", "VG", "NIG", "Beta", "Poisson", "NB", "ZINB"]
    secondary = ["sigma", "sigma", "sigma", "delta", "phi", None, "theta", "theta"]
    symbols = [
        r"$\sigma$",
        r"$\sigma$",
        r"$\sigma$",
        r"$\delta$",
        r"$\phi$",
        "",
        r"$\vartheta$",
        r"$\vartheta$",
    ]
    blue = "#175988"
    red = "#b44117"
    ink = "#172d3b"
    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "mathtext.fontset": "stix",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 4.45))
    fig.subplots_adjust(left=0.161, right=0.979, bottom=0.204, top=0.815, wspace=0.1)
    for ax, design, title in zip(axes, ["iid", "conditional"], ["i.i.d.", "State-dependent"]):
        ax.set_title(title, fontsize=11, weight="semibold", pad=11)
        ax.set_ylim(7.55, -0.55)
        ax.set_xlim(0, 2)
        ax.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", labelsize=9, length=0, pad=5)
        ax.grid(axis="x", color="#d5dee2", linewidth=0.55)
        ax.axvline(1, color="#485861", lw=1, ls="--")
        for i, (family, param, sy) in enumerate(zip(families, secondary, symbols)):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, fc="#f1f5f7", zorder=-1)
            if design == "iid":
                ax.text(
                    -0.108, i, family, va="center", ha="right", transform=ax.get_yaxis_transform()
                )
                ax.text(
                    -0.045,
                    i,
                    sy,
                    va="center",
                    ha="center",
                    transform=ax.get_yaxis_transform(),
                    color=red,
                    fontsize=13,
                )
            for p, offset, col, marker in [("mean", -0.11, blue, "o"), (param, 0.11, red, "D")]:
                if p is None:
                    continue
                x = data.loc[(design, family.lower(), p)]
                ratio = x.rmse256 / x.rmse32
                ax.set_xlim(0, max(ax.get_xlim()[1], ratio * 1.04))
                y = i + offset if param else i
                ax.plot([1, ratio], [y, y], color=col, lw=1.3, alpha=0.8)
                ax.plot(
                    ratio,
                    y,
                    marker=marker,
                    ms=5.5,
                    markeredgewidth=0.5,
                    markeredgecolor="white",
                    color=col,
                )
        ax.text(1, 7.98, "", ha="center")
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, ls="", ms=6, label=lab)
            for c, m, lab in [
                (blue, "o", "Conditional mean"),
                (red, "D", "Scale or dispersion parameter"),
            ]
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.54, 1.01),
    )
    fig.text(0.57, 0.072, "RMSE with 256 windows / RMSE with 32 windows", ha="center", fontsize=10)
    fig.text(
        0.57,
        0.02,
        "Values below 1 indicate lower estimation error with 256 windows.",
        ha="center",
        fontsize=9,
        color="#3a5462",
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            HERE / f"recovery_rmse_comparison.{ext}", dpi=175, bbox_inches="tight", pad_inches=0.06
        )
    plt.close(fig)


def ablation_plot(records, ROOT):
    FAMILIES = ("Gaussian", "Student", "VG", "NIG", "Beta", "Poisson", "NB", "ZINB")
    CONTRASTS = (
        ("lambda1", r"$\lambda=1$", "o", "#035b92"),
        ("lambda10", r"$\lambda=10$", "s", "#973805"),
        ("ungated0", r"Gate off at $\lambda=0$", "^", "#6d4a91"),
    )

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#17283d",
            "axes.labelcolor": "#23384d",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a2afbf",
            "pdf.fonttype": 42,
        }
    )

    paired = {(r["family"], r["design"], r["variant"]): r for r in records}
    fig, panels = plt.subplots(2, 2, sharey="row", figsize=(10.3, 6.8))
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.12, top=0.88, wspace=0.12, hspace=0.38)
    limits = []
    for row, families in enumerate((FAMILIES[:4], FAMILIES[4:])):
        endpoints = []
        for family in families:
            for design in ("iid", "conditional"):
                for variant, *_ in CONTRASTS:
                    record = paired[(family.lower(), design, variant)]
                    endpoints.extend(
                        100 * abs(record[key]) / record["reference_mse"] for key in ("lo", "hi")
                    )
        step = 5 if row == 0 else 1
        limit = math.ceil(1.08 * max(endpoints) / step) * step
        limits.append(limit)
        for ax, mode, title in zip(panels[row], ("iid", "conditional"), ("IID", "State-dependent")):
            ax.axvline(0.0, lw=1.0, color="#53647a", zorder=1)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#d9e1e9", lw=0.7)
            if row == 0:
                ax.set_title(title, loc="left", pad=10)
            for offset, (variant, label, marker, color) in zip((-0.23, 0.0, 0.23), CONTRASTS):
                select = [paired[(family.lower(), mode, variant)] for family in families]
                point, lo, hi = [
                    np.array([record[key] * 100 / record["reference_mse"] for record in select])
                    for key in ("estimate", "lo", "hi")
                ]
                assert min(lo) > -limit and max(hi) < limit
                ax.errorbar(
                    point,
                    np.arange(len(families)) + offset,
                    xerr=(point - lo, hi - point),
                    fmt=marker,
                    linestyle="none",
                    ms=4.6,
                    elinewidth=1.35,
                    capsize=2,
                    color=color,
                    label=label,
                )
            ax.set_yticks(np.arange(len(families)), families)
            ax.set_ylim(len(families) - 0.46, -0.55)
            ax.set_xlim(-limit, limit)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.tick_params(axis="y", length=0, pad=6)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0.99)
    )
    fig.supxlabel(r"Paired MSE change relative to the gated $\lambda=0$ fit", y=0.022)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"conditional_forecast_ablation.{ext}", dpi=220, facecolor="white")
    plt.close(fig)
    print("Saved paired-ablation figure; symmetric axis limits (%)", limits)


def full_trajectory(y, c, out):
    t = np.arange(len(y))
    assert len(y) == 2560 and np.isfinite(y).all()
    expected = np.zeros(2560)
    spans = [(1130, 1180), (2250, 2290), (2320, 2355)]
    for start, end in spans:
        expected[start:end] = 1
    np.testing.assert_array_equal(c, expected)

    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(11, 4.5))
    promotion_color = "#e5be65"
    for start, end in spans:
        ax.axvspan(start - 0.5, end - 0.5, color=promotion_color, alpha=0.28, lw=0)
    (observed,) = ax.plot(t, y, color="#202b35", lw=0.85, label="Observed series")
    split = ax.axvline(2047.5, color="#427b9b", ls="--", lw=1.3, label="Training/test split")
    ax.text(
        1023.5,
        0.96,
        "Training: 2,048 observations",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=12,
        color="#39434a",
    )
    ax.text(
        2303.5,
        0.96,
        "Test: 512 observations",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=12,
        color="#326b8b",
    )
    ax.set(xlim=(0, 2559), ylim=(0, max(y) * 1.2), xlabel="Time index (t)", ylabel="Value")
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Promotions: complete synthetic trajectory", y=0.98, fontsize=16)
    fig.legend(
        handles=[
            observed,
            Patch(facecolor=promotion_color, alpha=0.4, label="Promotion active"),
            split,
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.78)
    for ext in ["pdf", "png"]:
        output = out / f"promotions_full_trajectory.{ext}"
        fig.savefig(output, dpi=220)
        print(output)
    plt.close(fig)


BLUE, GRAY, INK, MUTED = "#1761a3", "#8a98a8", "#1a2938", "#435160"


def format_axes(ax, labels, values, foreground, *, label_size, numbers_size):
    order = np.arange(len(values))
    ax.barh(order, values, color=np.where(foreground, BLUE, GRAY), height=0.64)
    ax.set_yticks(order, labels=labels, fontsize=label_size)
    ax.invert_yaxis()
    max_value = float(values.max())
    ax.set_xlim(0, 1.44 * max_value)
    for i, value in enumerate(values):
        ax.text(
            value + 0.026 * max_value,
            i,
            f"{value:.2f}",
            va="center",
            fontsize=numbers_size,
            weight="bold" if i == 0 else "normal",
            color=INK,
        )
    ax.grid(axis="x", color="#e5e9ee", linewidth=0.62)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac4cd")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.tick_params(axis="both", length=0, pad=3, labelcolor=MUTED, labelsize=label_size)


ARMS = ((1, False), (1, True), (512, False), (512, True))

FOUNDATION = {"timesfm", "timestral", "chronos3"}
RED = "#ad464d"


def export(fig, stem, OUT):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}_seasonal.{ext}", dpi=240)
    plt.close(fig)


def panels(ax, title, values, metric):
    values = values.sort_values(metric)
    ax.set_title(title, fontsize=9, loc="left", fontweight="semibold", color=INK)
    format_axes(
        ax,
        values.label,
        values[metric].to_numpy(),
        values.model.str.startswith("dynattn"),
        label_size=7.6,
        numbers_size=7.4,
    )
    for model, bar in zip(values.model, ax.patches, strict=True):
        if model in FOUNDATION:
            bar.set_facecolor(RED)


def fit_legend(fig):
    fig.legend(
        [Patch(facecolor=c) for c in (BLUE, RED, GRAY)],
        ["DynAttn", "Foundation models", "TFT and DeepAR"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        fontsize=9,
    )


def promotions_plot(point, lines, y, c, out):
    full_trajectory(y, c, out)
    fig, axes = plt.subplots(2, 4, figsize=(11.9, 5.9), facecolor="white", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.24, rect=(0.018, 0, 0.982, 0.941))
    for j, (h, calendar) in enumerate(ARMS):
        select = point.loc[point.horizon.eq(h) & point.covariates.eq(calendar)]
        name = f"{'With' if calendar else 'No'} calendar"
        assert len(select) == 9
        panels(axes[0, j], f"MSE · H={h}\n{name}", select, "mse")
        panels(axes[1, j], f"MAE · H={h}\n{name}", select, "mae")
    fit_legend(fig)
    export(fig, "promotions_ten_seeds_scores", out)

    actual = pd.DataFrame({"value": y[2048:], "promotion": c[2048:]})
    colors = {
        "Chronos-3": RED,
        "DynAttn": BLUE,
        "Observed": "#222631",
        "TimesFM": "#388272",
        "Timestral": "#616b8a",
        "TFT": "#944bae",
        "DeepAR": "#af762d",
    }
    fig, axes = plt.subplots(
        4, 2, figsize=(10, 10.3), sharex=True, sharey=True, layout="constrained"
    )
    fig.get_layout_engine().set(h_pad=0.09, w_pad=0.11, rect=(0.018, 0, 0.982, 0.949))
    x = np.arange(1, 513)
    active = np.flatnonzero(actual.promotion.to_numpy())
    ranges = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    for j, (key, protocol, heading) in enumerate(
        (("h1", "rolling_H1", "Rolling H=1"), ("fixed", "fixed_H512", "Fixed origin H=512"))
    ):
        h = 1 if key == "h1" else 512
        series = {
            name: lines[h, name] for name in ("DeepAR", "TFT", "TimesFM", "Timestral", "Chronos-3")
        }
        for i, (family, label) in enumerate(
            (f for f in FAMILIES.items() if f[0] in {"gaussian", "student", "vg", "nig"})
        ):
            ax = axes[i, j]
            ax.plot(x, lines[h, family], color=BLUE, lw=1.3, zorder=3)
            for name, forecast in series.items():
                ax.plot(
                    x,
                    forecast,
                    color=colors[name],
                    ls="--" if name == "Chronos-3" else ":",
                    lw=1.32 if name == "Chronos-3" else 0.88,
                    alpha=0.95,
                )
            for r in ranges:
                ax.axvspan(
                    r[0] + 0.5, r[-1] + 1.5, color="#eadfbe", alpha=0.64, linewidth=0, zorder=0
                )
            ax.plot(x, actual.value, color=colors["Observed"], lw=1, zorder=4)
            ax.set_title(
                f"{label} · {heading}", loc="left", fontsize=9, fontweight="semibold", color=INK
            )
            ax.grid(axis="y", color="#dbe2ea", linewidth=0.6)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlim(1, 512)
    fig.legend(
        [
            Line2D(
                [0],
                [0],
                color=c,
                ls="-" if n in ("Observed", "DynAttn") else "--" if n == "Chronos-3" else ":",
            )
            for n, c in colors.items()
        ]
        + [Patch(facecolor="#eadfbe")],
        list(colors) + ["Promotion"],
        ncol=4,
        loc="upper center",
        frameon=False,
        fontsize=8,
    )
    fig.supxlabel("Test step", fontsize=9)
    fig.supylabel("Value", fontsize=9)
    export(fig, "promotions_seed123_lambda10_point_forecasts", out)
