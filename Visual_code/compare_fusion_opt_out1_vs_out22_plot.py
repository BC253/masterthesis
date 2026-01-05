#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Visualize & compare two fusion result folders on one figure, and add an RTK reference point.

What it reads (in each folder):
- fused_waterlevel.csv           (must contain: time, WL_fused_m)
- improved_site*.csv (optional)  (must contain: time, WL_obs_m, WL_corrected_m)

Outputs:
- compare_fusion_results.png (saved into OUTPUT_PNG_DIR)

Edit the 3 path constants below, then run in VS Code:
    python compare_fusion_opt_out1_vs_out22_plot.py
"""

from __future__ import annotations
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ======================= EDIT PATHS HERE =======================

DIR_A = r"D:\Amaster\Masterarbeit\codnew\fusion_opt_out1"
DIR_B = r"D:\Amaster\Masterarbeit\codnew\fusion_opt_out2"

OUTPUT_PNG_DIR = r"D:\Amaster\Masterarbeit\codnew"  # where to save the comparison figure

# RTK reference (time-of-day only; date will be taken from the fused series date)
RTK_TIME_STR = "13:09:55"
RTK_WL_M = 290.4202

# Plot options
SHOW_PER_SITE_SCATTER = True          # scatter WL_obs points
SHOW_PER_SITE_CORRECTED = True        # line WL_corrected
MAX_SITES_TO_DRAW = 50                # safety
ALPHA_SCATTER = 0.35
ALPHA_CORRECTED = 0.6
LINEWIDTH_FUSED = 2.5

# Zoom-in around RTK time
ZOOM_ENABLED = True                   # enable zoomed panel
ZOOM_MINUTES_WINDOW = 3              # ±45 minutes around RTK time

# ===============================================================


def read_fused(folder: str) -> pd.DataFrame:
    fp = os.path.join(folder, "fused_waterlevel.csv")
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Missing fused_waterlevel.csv in: {folder}")
    df = pd.read_csv(fp)
    if "time" not in df.columns:
        raise ValueError(f"{fp} missing column: time")
    if "WL_fused_m" not in df.columns:
        # allow legacy name
        cand = [c for c in df.columns if c.lower().startswith("wl") and c.lower().endswith("m")]
        raise ValueError(f"{fp} missing column: WL_fused_m. Found columns: {list(df.columns)}")
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df


def read_sites(folder: str) -> dict[int, pd.DataFrame]:
    """
    Returns {site_id: df} where df has time + WL_obs_m + WL_corrected_m (if present).
    """
    out = {}
    for fp in sorted(glob.glob(os.path.join(folder, "improved_site*.csv"))):
        name = os.path.basename(fp)
        # parse site number from improved_siteX.csv
        digits = "".join([ch for ch in name if ch.isdigit()])
        if not digits:
            continue
        sid = int(digits)
        df = pd.read_csv(fp)
        if "time" not in df.columns:
            continue
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
        out[sid] = df
        if len(out) >= MAX_SITES_TO_DRAW:
            break
    return out


def infer_rtk_datetime(fused_df: pd.DataFrame, time_str: str) -> pd.Timestamp:
    """
    Combine the date from fused_df with the provided time-of-day string (HH:MM:SS).
    Uses the date of the first timestamp in fused_df.
    """
    if fused_df.empty:
        raise ValueError("Fused series is empty; cannot infer RTK date.")
    base_date = fused_df["time"].iloc[0].normalize()  # midnight of that date
    h, m, s = [int(x) for x in time_str.split(":")]
    return base_date + pd.Timedelta(hours=h, minutes=m, seconds=s)


def main():
    os.makedirs(OUTPUT_PNG_DIR, exist_ok=True)

    fused_a = read_fused(DIR_A)
    fused_b = read_fused(DIR_B)

    sites_a = read_sites(DIR_A)
    sites_b = read_sites(DIR_B)

    # RTK timestamp: try to use DIR_B date first (often the "normal" run),
    # fallback to DIR_A date if needed.
    try:
        rtk_t = infer_rtk_datetime(fused_b, RTK_TIME_STR)
    except Exception:
        rtk_t = infer_rtk_datetime(fused_a, RTK_TIME_STR)

    # --------------------------- Plot ---------------------------
    n_rows = 3 if ZOOM_ENABLED else 2
    fig = plt.figure(figsize=(18, 5.5 * n_rows))
    gs = fig.add_gridspec(nrows=n_rows, ncols=1, height_ratios=[1, 1, 1] if ZOOM_ENABLED else [1, 1], hspace=0.50)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    if ZOOM_ENABLED:
        ax_zoom = fig.add_subplot(gs[2, 0])

    # Top panel: Original observations (scatter) + fused lines
    ax1.set_title("Original Observations + Fused Water Level (Comparison)")
    if SHOW_PER_SITE_SCATTER:
        for sid, df in sites_a.items():
            if "WL_obs_m" in df.columns:
                ax1.scatter(df["time"], df["WL_obs_m"], s=12, alpha=ALPHA_SCATTER, label=f"A site{sid} obs")
        for sid, df in sites_b.items():
            if "WL_obs_m" in df.columns:
                ax1.scatter(df["time"], df["WL_obs_m"], s=12, alpha=ALPHA_SCATTER, label=f"B site{sid} obs")

    ax1.plot(fused_a["time"], fused_a["WL_fused_m"], linewidth=LINEWIDTH_FUSED, label="Fused WL LSM")
    ax1.plot(fused_b["time"], fused_b["WL_fused_m"], linewidth=LINEWIDTH_FUSED, label="Fused WL IRLS")

    ax1.scatter([rtk_t], [RTK_WL_M], s=120, marker="X", label="RTK Measurement", color="red", zorder=10)
    ax1.set_ylabel("Water Level (m)")
    ax1.grid(True, alpha=0.3)

    # Reduce legend clutter: keep only unique labels and cap count
    handles, labels = ax1.get_legend_handles_labels()
    # Keep fused + RTK always, drop per-site obs labels (too many)
    keep = []
    for h, l in zip(handles, labels):
        if l.startswith("Fused") or l.startswith("RTK"):
            keep.append((h, l))
    if keep:
        ax1.legend([k[0] for k in keep], [k[1] for k in keep], loc="upper right", frameon=True)

    # Bottom panel: Corrected series + fused lines
    ax2.set_title("Corrected Series (per site) + Fused Water Level (Comparison)")
    if SHOW_PER_SITE_CORRECTED:
        for sid, df in sites_a.items():
            if "WL_corrected_m" in df.columns:
                ax2.plot(df["time"], df["WL_corrected_m"], alpha=ALPHA_CORRECTED, linewidth=1.0, label=f"A site{sid} corrected")
        for sid, df in sites_b.items():
            if "WL_corrected_m" in df.columns:
                ax2.plot(df["time"], df["WL_corrected_m"], alpha=ALPHA_CORRECTED, linewidth=1.0, label=f"B site{sid} corrected")

    ax2.plot(fused_a["time"], fused_a["WL_fused_m"], linewidth=LINEWIDTH_FUSED, label="Fused WL LSM")
    ax2.plot(fused_b["time"], fused_b["WL_fused_m"], linewidth=LINEWIDTH_FUSED, label="Fused WL IRLS")
    ax2.scatter([rtk_t], [RTK_WL_M], s=120, marker="X", label="RTK Measurement", color="red", zorder=10)

    ax2.set_ylabel("Water Level (m)")
    ax2.set_xlabel("Time")
    ax2.grid(True, alpha=0.3)

    # Legend: keep only fused + RTK again
    handles, labels = ax2.get_legend_handles_labels()
    keep = []
    for h, l in zip(handles, labels):
        if l.startswith("Fused") or l.startswith("RTK"):
            keep.append((h, l))
    if keep:
        ax2.legend([k[0] for k in keep], [k[1] for k in keep], loc="upper right", frameon=True)

    # Zoom-in panel: detailed view around RTK time
    if ZOOM_ENABLED:
        time_delta = pd.Timedelta(minutes=ZOOM_MINUTES_WINDOW)
        zoom_start = rtk_t - time_delta
        zoom_end = rtk_t + time_delta

        ax_zoom.set_title(f"Zoomed View around RTK Measurement (±{ZOOM_MINUTES_WINDOW} min at {RTK_TIME_STR})", 
                         fontweight="bold", fontsize=12)

        # Filter data for zoom window
        mask_a = (fused_a["time"] >= zoom_start) & (fused_a["time"] <= zoom_end)
        mask_b = (fused_b["time"] >= zoom_start) & (fused_b["time"] <= zoom_end)

        # Plot scatter points from all sites in zoom window
        for sid, df in sites_a.items():
            if "WL_obs_m" in df.columns:
                mask = (df["time"] >= zoom_start) & (df["time"] <= zoom_end)
                ax_zoom.scatter(df.loc[mask, "time"], df.loc[mask, "WL_obs_m"], 
                              s=25, alpha=0.6, marker="o", edgecolors="black", linewidth=0.3)

        for sid, df in sites_b.items():
            if "WL_obs_m" in df.columns:
                mask = (df["time"] >= zoom_start) & (df["time"] <= zoom_end)
                ax_zoom.scatter(df.loc[mask, "time"], df.loc[mask, "WL_obs_m"], 
                              s=25, alpha=0.6, marker="s", edgecolors="black", linewidth=0.3)

        # Plot fused lines
        ax_zoom.plot(fused_a.loc[mask_a, "time"], fused_a.loc[mask_a, "WL_fused_m"], 
                    linewidth=1.5, label="Fused WL LSM", marker="o", markersize=4, alpha=0.8)
        ax_zoom.plot(fused_b.loc[mask_b, "time"], fused_b.loc[mask_b, "WL_fused_m"], 
                    linewidth=1.5, label="Fused WL IRLS", marker="s", markersize=4, alpha=0.8)

        # Highlight RTK point prominently
        ax_zoom.scatter([rtk_t], [RTK_WL_M], s=250, marker="*", 
                       color="red", edgecolor="darkred", linewidth=2, 
                       label=f"RTK ({RTK_TIME_STR}, {RTK_WL_M}m)", zorder=20)

        # Add vertical line at RTK time
        ax_zoom.axvline(x=rtk_t, color="red", linestyle="--", alpha=0.4, linewidth=2)

        ax_zoom.set_ylabel("Water Level (m)", fontsize=11)
        ax_zoom.set_xlabel("Time", fontsize=11)
        ax_zoom.grid(True, alpha=0.3, linestyle=":")
        ax_zoom.legend(loc="best", fontsize=10, frameon=True, shadow=True)

        # Format x-axis with detailed time
        ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        ax_zoom.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        for tick in ax_zoom.get_xticklabels():
            tick.set_rotation(45)
            tick.set_ha("right")

    # Better time formatting for main plots
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
    for tick in ax2.get_xticklabels():
        tick.set_rotation(30)
        tick.set_ha("right")

    fig.suptitle(f"Fusion Results Comparison\nA: {DIR_A}\nB: {DIR_B}", fontsize=14)
    out_png = os.path.join(OUTPUT_PNG_DIR, "compare_fusion_results.png")
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.show()

    print("Saved:", out_png)


if __name__ == "__main__":
    main()
