"""Figures of the notebook and of the README."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from smart_charging.data import SLOTS

INK, MUTED, GRID_COLOR = "#191919", "#666666", "#e7e7e7"
COLORS = {"Plug and charge": "#257de0", "Game": "#f47230", "Central optimum": "#00b894"}
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
}


def _clean(ax):
    ax.grid(axis="y", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(length=0)


def plot_loads(cases, path=None):
    """One panel per case ``(title, base load, {name: schedule}, grid)``, loads in GWh per slot."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 3.9), squeeze=False)
        slots = np.arange(SLOTS)
        for ax, (title, base, schedules, grid) in zip(axes[0], cases, strict=True):
            ax.plot(slots, base / 1e6, color="#c2c2c2", lw=5, label="Without the cars")
            for name, schedule in schedules.items():
                dashed = (0, (4, 2)) if name == "Central optimum" else "-"
                total = (base + schedule.sum(axis=0)) / 1e6
                ax.plot(slots, total, color=COLORS[name], lw=2, ls=dashed, label=name)
            clean = grid.capacity[grid.factor == 0].sum() / 1e6
            ax.axhline(clean, color=INK, lw=1, ls=":", label="Emissions start")
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_xticks(range(0, 48, 8), ["12:00", "16:00", "20:00", "00:00", "04:00", "08:00"])
            ax.set_xlim(0, SLOTS - 1)
            ax.set_ylabel("Load (GWh per half hour)")
            _clean(ax)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        if path:
            fig.savefig(path, dpi=180)
    return fig


def plot_times(players, times, path=None):
    """Solving time against the number of players, log scales."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        for (name, seconds), marker in zip(times.items(), "os", strict=True):
            ax.plot(players, seconds, color=COLORS[name], marker=marker, ms=7, lw=2, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Players")
        ax.set_ylabel("Solving time (s)")
        ax.legend(frameon=False)
        _clean(ax)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=180)
    return fig
