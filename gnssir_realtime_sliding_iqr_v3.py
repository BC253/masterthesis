#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Near-real-time ("frame-wise") water level from GNSS SNR data using a sliding window
(GNSS-IR style, outputs one estimate per update step).

This version implements what you requested:

1) Per-group spectrum (PRN+band within the same sliding window), then build a combined spectrum:
   - normalize each group's spectrum by its max
   - multiply (optionally with exponent weights) across groups
2) Compute IQR-like bounds from the combined spectrum (MATLAB calculate_weighted_iqr.m logic):
   - keep region where p_combined > peak*noise_ratio
   - cumulative-sum quantiles: 25% -> left, 75% -> right
   - sigma = (right-left)/2
3) Time series height is computed from the combined spectrum using IQR-style estimator:
   - default: "median" = 50% cumulative-power point inside the valid region
   - (can switch to "peak" if you want)
4) Before combining: drop groups whose peak_h is near H_MIN/H_MAX (edge-hit artifacts).
5) No final fallback smoothing/guard. If a window is "unqualified", output NaN.

Outputs:
- realtime_height_timeseries.csv
- realtime_debug_per_group.csv
- realtime_debug_combined_per_window.csv
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

# ========================= Fixed parameters (edit here) =========================

INPUT_CSV = r"D:\Amaster\Masterarbeit\codnew\site_1_snr_angles.csv"
OUTPUT_DIR = r"D:\Amaster\Masterarbeit\codnew\realtime_out"

WINDOW_SECONDS = 600
UPDATE_SECONDS = 30
MIN_POINTS_PER_GROUP = 80

ELEV_MIN = 5.0
ELEV_MAX = 30.0

USE_AZ_MASK = True
AZ_MIN = 130.0
AZ_MAX = 200.0

H_MIN = 5.0
H_MAX = 12.0
H_STEP = 0.02

DETREND = True
POLY_ORDER = 2

# ---- group QC ----
MIN_PEAK_POWER = 10.0

# Peaks at the grid edges are usually artifacts. Increase if you still see edge saturation.
GROUP_EDGE_MARGIN_M = 0.15

MAX_GROUPS_PER_EPOCH = 50

# ---- combined spectrum + IQR (MATLAB port) ----
USE_COMBINED_IQR = True
MIN_GROUPS_FOR_COMBINED_IQR = 3

# MATLAB style: threshold = peak_value * 0.2
COMBINED_NOISE_RATIO = 0.20

# Time-series estimator from combined spectrum:
# - "median": 50% cumulative-power height within valid region (recommended; always inside [left,right])
# - "peak": max of combined spectrum
COMBINED_ESTIMATOR = "median"  # "median" or "peak"

# Exponent weights (downweight weaker groups so they won't suppress the correct peak too much)
USE_EXPONENT_WEIGHTS = True
EXPONENT_WEIGHT_MIN = 0.25
EXPONENT_WEIGHT_MAX = 1.00

# If combined-IQR cannot be computed, whether to fallback to weighted-median of group peaks.
# If False, output NaN (your request: "不合格就 NaN").
USE_WMED_FALLBACK = False

ENCODING_OUT = "utf-8-sig"

# ============================== Column names ===================================

COL_TIME = "时间"
COL_PRN = "卫星PRN"
COL_BAND = "频段"
COL_SNR = "SNR值"
COL_ELEV = "高度角(°)"
COL_AZ = "方位角(°)"  # optional

REQUIRED_COLS = [COL_TIME, COL_PRN, COL_BAND, COL_SNR, COL_ELEV]

# ============================== Physics ========================================

C = 299792458.0
FREQUENCY_DICT_HZ = {
    "L1_G": 1575.42e6, "L2_G": 1227.60e6, "L5_G": 1176.45e6,
    "L1_E": 1575.42e6, "L5_E": 1176.45e6, "L7_E": 1207.14e6, "L8_E": 1191.795e6, "L6_E": 1278.75e6,
    "L2_C": 1561.098e6, "L7_C": 1207.14e6, "L6_C": 1268.52e6, "L1_C": 1575.42e6,
    "L5_C": 1176.45e6, "L9_C": 1207.14e6, "L8_C": 1191.795e6,
    "L1_R": 1600e6, "L2_R": 1250e6,
}

# ============================== Helpers ========================================

def get_frequency_hz(band: str, system: str):
    return FREQUENCY_DICT_HZ.get(f"{band}_{system}")

def _safe_std(x: np.ndarray, eps: float = 1e-12) -> float:
    s = float(np.std(x))
    return s if s > eps else 0.0

def _az_in_range(az: np.ndarray, az_min: float, az_max: float) -> np.ndarray:
    az = np.asarray(az, dtype=float) % 360.0
    az_min = float(az_min) % 360.0
    az_max = float(az_max) % 360.0
    if az_min <= az_max:
        return (az >= az_min) & (az <= az_max)
    else:
        return (az >= az_min) | (az <= az_max)

def qc_group_peak(peak_h: float, peak_power: float):
    if peak_h <= H_MIN + GROUP_EDGE_MARGIN_M or peak_h >= H_MAX - GROUP_EDGE_MARGIN_M:
        return False, "REJECT:EDGE"
    if peak_power < MIN_PEAK_POWER:
        return False, "REJECT:LOW_POWER"
    return True, "OK"

def lomb_scargle_spectrum(
    elev_deg: np.ndarray,
    snr: np.ndarray,
    band: str,
    system: str,
):
    """
    Returns:
      (h_grid, power, peak_h, peak_power)
    """
    f_hz = get_frequency_hz(band, system)
    if f_hz is None:
        return None

    elev_deg = np.asarray(elev_deg, dtype=float)
    snr = np.asarray(snr, dtype=float)

    m = ~(np.isnan(elev_deg) | np.isnan(snr))
    elev_deg = elev_deg[m]
    snr = snr[m]
    if elev_deg.size < MIN_POINTS_PER_GROUP:
        return None

    cf = C / f_hz / 2.0
    X = np.sin(np.deg2rad(elev_deg)) / cf

    idx = np.argsort(X)
    X = X[idx]
    Y = snr[idx]

    if float(X.max() - X.min()) < 1e-8:
        return None

    Y = Y - float(np.mean(Y))

    if DETREND:
        denom = float(X.max() - X.min())
        if denom > 1e-12:
            Xn = (X - float(np.mean(X))) / denom * 2.0
            try:
                p = np.polyfit(Xn, Y, POLY_ORDER)
                Y = Y - np.polyval(p, Xn)
            except Exception:
                pass

    s = _safe_std(Y)
    if s <= 0:
        return None
    Y = Y / s

    h_grid = np.arange(H_MIN, H_MAX + 1e-12, H_STEP)
    power = np.zeros_like(h_grid)

    for i, h in enumerate(h_grid):
        w = 2.0 * np.pi * h
        sin_2wx = np.sin(2.0 * w * X)
        cos_2wx = np.cos(2.0 * w * X)
        tau = np.arctan2(np.sum(sin_2wx), np.sum(cos_2wx)) / (2.0 * w)

        phase = w * (X - tau)
        c = np.cos(phase)
        s_ = np.sin(phase)

        c_den = np.sum(c*c)
        s_den = np.sum(s_*s_)
        if c_den > 1e-12 and s_den > 1e-12:
            power[i] = 0.5 * ((np.sum(Y*c)**2)/c_den + (np.sum(Y*s_)**2)/s_den)

    pk = int(np.argmax(power))
    return h_grid, power, float(h_grid[pk]), float(power[pk])

def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    idx = np.argsort(values)
    v = values[idx]
    w = weights[idx]
    cw = np.cumsum(w)
    cutoff = 0.5 * np.sum(w)
    return float(v[np.searchsorted(cw, cutoff)])

def combined_spectrum_weighted_iqr(
    h_grid: np.ndarray,
    p_list: list[np.ndarray],
    peak_p_list: np.ndarray | None = None,
    noise_ratio: float = 0.20,
    use_exponent_weights: bool = True,
):
    """
    MATLAB calculate_weighted_iqr.m port:

    - normalize each spectrum by max
    - multiply across spectra (optionally with exponent weights)
    - find combined peak
    - keep values above (peak * noise_ratio)
    - cumulative sum of power -> 25% and 75% quantiles (in cumulative domain)
    - median_h = 50% cumulative-power point
    - sigma = (right-left)/2
    """
    if not p_list:
        return None

    p_list_norm = []
    for p in p_list:
        p = np.asarray(p, dtype=float)
        mx = float(np.max(p))
        if not np.isfinite(mx) or mx <= 0:
            continue
        p_list_norm.append(p / mx)

    if len(p_list_norm) == 0:
        return None

    # exponent weights based on peak powers
    if use_exponent_weights and peak_p_list is not None and len(peak_p_list) == len(p_list_norm):
        pk = np.asarray(peak_p_list, dtype=float)
        pk = np.where(np.isfinite(pk), pk, 0.0)
        pk_max = float(np.max(pk))
        if pk_max > 0:
            wexp = pk / pk_max
            wexp = np.clip(wexp, EXPONENT_WEIGHT_MIN, EXPONENT_WEIGHT_MAX)
        else:
            wexp = np.ones(len(p_list_norm), dtype=float)
    else:
        wexp = np.ones(len(p_list_norm), dtype=float)

    p_combined = None
    for i, p_norm in enumerate(p_list_norm):
        term = np.power(p_norm, wexp[i])
        p_combined = term if p_combined is None else (p_combined * term)

    if p_combined is None or not np.any(np.isfinite(p_combined)):
        return None

    peak_index = int(np.nanargmax(p_combined))
    peak_value = float(p_combined[peak_index])
    peak_h = float(h_grid[peak_index])
    if not np.isfinite(peak_value) or peak_value <= 0:
        return None

    thr = peak_value * float(noise_ratio)
    mask_valid = np.asarray(p_combined > thr)
    if not np.any(mask_valid):
        return None

    f_valid = h_grid[mask_valid]
    p_valid = p_combined[mask_valid]

    consum = np.cumsum(p_valid)
    total = float(consum[-1])
    if not np.isfinite(total) or total <= 0:
        return None

    q25 = np.quantile(consum, 0.25)
    q50 = np.quantile(consum, 0.50)
    q75 = np.quantile(consum, 0.75)

    left_idx = int(np.searchsorted(consum, q25, side="left"))
    med_idx  = int(np.searchsorted(consum, q50, side="left"))
    right_idx= int(np.searchsorted(consum, q75, side="left"))

    left_idx  = int(np.clip(left_idx, 0, len(f_valid) - 1))
    med_idx   = int(np.clip(med_idx, 0, len(f_valid) - 1))
    right_idx = int(np.clip(right_idx, 0, len(f_valid) - 1))

    left = float(f_valid[left_idx])
    median_h = float(f_valid[med_idx])
    right = float(f_valid[right_idx])
    sigma = float((right - left) / 2.0)

    return {
        "peak_h": peak_h,
        "median_h": median_h,
        "peak_value": peak_value,
        "left": left,
        "right": right,
        "sigma": sigma,
        "p_combined": p_combined,
        "mask_valid": mask_valid,
    }

# ============================== Main ===========================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Current columns: {list(df.columns)}")

    df["_t"] = pd.to_datetime(df[COL_TIME], errors="coerce")
    df = df.dropna(subset=["_t"]).sort_values("_t")

    df = df[(df[COL_ELEV] >= ELEV_MIN) & (df[COL_ELEV] <= ELEV_MAX)].copy()

    if USE_AZ_MASK and COL_AZ in df.columns:
        df = df[_az_in_range(df[COL_AZ].to_numpy(), AZ_MIN, AZ_MAX)].copy()
        az_note = f"{AZ_MIN:.1f}-{AZ_MAX:.1f}"
    else:
        az_note = "N/A"

    if df.empty:
        raise RuntimeError("No data left after angle filtering.")

    t_min = df["_t"].iloc[0]
    t_max = df["_t"].iloc[-1]
    update_times = pd.date_range(start=t_min, end=t_max, freq=f"{int(UPDATE_SECONDS)}s")

    out_series = []
    out_debug = []
    out_combined = []

    for t in update_times:
        t0 = t - pd.Timedelta(seconds=int(WINDOW_SECONDS))
        wdf = df[(df["_t"] > t0) & (df["_t"] <= t)]
        if wdf.empty:
            continue

        per_group = []
        for (prn, band), g in wdf.groupby([COL_PRN, COL_BAND]):
            prn_str = str(prn)
            system = prn_str[0] if prn_str else ""
            band_str = str(band)

            res = lomb_scargle_spectrum(
                g[COL_ELEV].to_numpy(),
                g[COL_SNR].to_numpy(),
                band_str, system
            )
            if res is None:
                continue

            h_grid, power, peak_h, peak_p = res
            ok, reason = qc_group_peak(peak_h, peak_p)

            out_debug.append({
                "time": t,
                "window_start": t0,
                "window_end": t,
                "prn": prn_str,
                "band": band_str,
                "peak_h_m": peak_h,
                "peak_power": peak_p,
                "qc": reason,
                "n_points": int(len(g)),
            })

            if ok:
                per_group.append({
                    "prn": prn_str,
                    "band": band_str,
                    "peak_h": peak_h,
                    "peak_p": peak_p,
                    "h_grid": h_grid,
                    "power": power,
                })

        if not per_group:
            out_series.append({
                "time": t,
                "height_m": np.nan,
                "sigma_m": np.nan,
                "iqr_left_m": np.nan,
                "iqr_right_m": np.nan,
                "n_used": 0,
                "notes": "NO_VALID_GROUPS",
                "window_seconds": WINDOW_SECONDS,
                "update_seconds": UPDATE_SECONDS,
                "elev_range": f"{ELEV_MIN:.1f}-{ELEV_MAX:.1f}",
                "az_range": az_note,
            })
            continue

        # strongest first; limit count
        per_group.sort(key=lambda d: d["peak_p"], reverse=True)
        per_group = per_group[:MAX_GROUPS_PER_EPOCH]

        hs = np.array([d["peak_h"] for d in per_group], dtype=float)
        ps = np.array([d["peak_p"] for d in per_group], dtype=float)

        # Extra safety: drop groups near edges BEFORE combining (to avoid polluting the combined spectrum)
        keep = (hs > H_MIN + GROUP_EDGE_MARGIN_M) & (hs < H_MAX - GROUP_EDGE_MARGIN_M)
        if np.sum(keep) >= MIN_GROUPS_FOR_COMBINED_IQR and np.sum(keep) < len(per_group):
            per_group = [d for d, k in zip(per_group, keep) if k]
            hs = np.array([d["peak_h"] for d in per_group], dtype=float)
            ps = np.array([d["peak_p"] for d in per_group], dtype=float)

        # default output: NaN unless fallback enabled
        h_wmed = weighted_median(hs, ps)
        h_est = (h_wmed if USE_WMED_FALLBACK else np.nan)
        sigma = np.nan
        left = np.nan
        right = np.nan
        note = ("WMED_FALLBACK" if USE_WMED_FALLBACK else "NAN_NO_COMBINED")

        if USE_COMBINED_IQR and len(per_group) >= MIN_GROUPS_FOR_COMBINED_IQR:
            h_grid0 = per_group[0]["h_grid"]
            comb = combined_spectrum_weighted_iqr(
                h_grid=h_grid0,
                p_list=[d["power"] for d in per_group],
                peak_p_list=np.array([d["peak_p"] for d in per_group], dtype=float),
                noise_ratio=COMBINED_NOISE_RATIO,
                use_exponent_weights=USE_EXPONENT_WEIGHTS,
            )
            if comb is not None:
                if COMBINED_ESTIMATOR.lower() == "peak":
                    h_est = comb["peak_h"]
                else:
                    h_est = comb["median_h"]
                sigma = comb["sigma"]
                left = comb["left"]
                right = comb["right"]
                note = f"COMBINED_IQR_{COMBINED_ESTIMATOR.lower()}"

                out_combined.append({
                    "time": t,
                    "window_start": t0,
                    "window_end": t,
                    "n_groups_ok": int(len(per_group)),
                    "height_m": h_est,
                    "sigma_m": sigma,
                    "iqr_left_m": left,
                    "iqr_right_m": right,
                    "method": note,
                })

        out_series.append({
            "time": t,
            "height_m": h_est,
            "sigma_m": sigma,
            "iqr_left_m": left,
            "iqr_right_m": right,
            "n_used": int(len(per_group)),
            "notes": note,
            "window_seconds": WINDOW_SECONDS,
            "update_seconds": UPDATE_SECONDS,
            "elev_range": f"{ELEV_MIN:.1f}-{ELEV_MAX:.1f}",
            "az_range": az_note,
        })

    series_df = pd.DataFrame(out_series)
    debug_df = pd.DataFrame(out_debug)
    comb_df = pd.DataFrame(out_combined)

    out_series_path = os.path.join(OUTPUT_DIR, "realtime_height_timeseries4.csv")
    out_debug_path = os.path.join(OUTPUT_DIR, "realtime_debug_per_group4.csv")
    out_comb_path = os.path.join(OUTPUT_DIR, "realtime_debug_combined_per_window4.csv")

    series_df.to_csv(out_series_path, index=False, encoding=ENCODING_OUT)
    debug_df.to_csv(out_debug_path, index=False, encoding=ENCODING_OUT)
    comb_df.to_csv(out_comb_path, index=False, encoding=ENCODING_OUT)

    print("Done.")
    print("Timeseries:", out_series_path)
    print("Debug     :", out_debug_path)
    print("Combined  :", out_comb_path)

if __name__ == "__main__":
    main()
