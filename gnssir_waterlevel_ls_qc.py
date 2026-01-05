#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
GNSS-R / GNSS-IR Water Level Estimation via Lomb–Scargle (Height-domain)
VS Code "run directly" version with fixed parameters at the top.

Outputs:
1) per-band result: each satellite (PRN) × each band peak height
2) fusion result: per-satellite multi-band fusion with QC and outlier rejection

Key physics (IMPORTANT):
Let cf = λ/2, X = sin(elev) / cf = 2*sin(elev)/λ.
Then the multipath oscillation is approximately cos(2π * h * X + φ).
So, in this X-domain, the Lomb–Scargle frequency IS height h (meters).
=> We scan h directly (NOT 1/h).

QC added:
- Reject bands whose peak height is too close to search bounds (EDGE)
- Reject bands with too-low peak power (LOW_POWER)
- Consensus filtering: keep bands within CONSENSUS_TOL_M of median peak height
- Require >=2 good bands for fusion; otherwise output NO_FUSION with reasons

Azimuth filter:
- Keep only azimuth in [AZ_MIN, AZ_MAX] degrees (wrap-safe).
  If azimuth column is missing, the script will warn and skip azimuth filtering.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

# ----------------------------- Fixed parameters -----------------------------

# Input / output
INPUT_CSV = r"D:\Amaster\Masterarbeit\codnew\site_4_snr_angles.csv"
OUTPUT_DIR = r"D:\Amaster\Masterarbeit\codnew\GNSS-IR_waterlevel_out_qc"

# Angle filters
ELEV_MIN = 5.0
ELEV_MAX = 30.0

# Your azimuth sector (degrees)
AZ_MIN = 130.0
AZ_MAX = 200.0

# Height search (meters)
H_MIN = 5.0
H_MAX = 15.0
H_STEP = 0.01  # 1 cm

# Detrend (direct signal trend removal)
DETREND = True
POLY_ORDER = 2

# Time segmentation (seconds). None means no segmentation.
TIME_GAP_SECONDS = 120

# Fusion method: "none" / "multiply" / "sum"
FUSION_METHOD = "multiply"

# Output encoding (Windows Excel recommended: utf-8-sig)
ENCODING_OUT = "utf-8-sig"

# ----------------------------- QC parameters --------------------------------

EDGE_MARGIN_M = 0.10          # if peak height within 0.10m of bounds -> reject
MIN_PEAK_POWER = 10.0         # reject a band if peak power is too low
CONSENSUS_TOL_M = 1.0         # keep bands within 1m of median peak height

# --------------------------- Physical constants -----------------------------

C = 299792458.0  # speed of light (m/s)

FREQUENCY_DICT_HZ = {
    # GPS
    "L1_G": 1575.42e6,
    "L2_G": 1227.60e6,
    "L5_G": 1176.45e6,
    # Galileo
    "L1_E": 1575.42e6,
    "L5_E": 1176.45e6,
    "L7_E": 1207.14e6,
    "L8_E": 1191.795e6,
    "L6_E": 1278.75e6,
    # BDS
    "L2_C": 1561.098e6,
    "L7_C": 1207.14e6,
    "L6_C": 1268.52e6,
    "L1_C": 1575.42e6,
    "L5_C": 1176.45e6,
    "L9_C": 1207.14e6,
    "L8_C": 1191.795e6,
    # GLONASS (approx; true FDMA depends on channel)
    "L1_R": 1600e6,
    "L2_R": 1250e6,
}

# ----------------------------- Column names ---------------------------------

# Adjust these if your CSV uses different names.
COL_TIME = "时间"
COL_PRN = "卫星PRN"
COL_BAND = "频段"
COL_SNR = "SNR值"
COL_ELEV = "高度角(°)"
COL_AZ = "方位角(°)"  # if missing, azimuth filter will be skipped

REQUIRED_COLS = [COL_TIME, COL_PRN, COL_BAND, COL_SNR, COL_ELEV]

# ---------------------------------------------------------------------------


def get_frequency_hz(band: str, system: str):
    return FREQUENCY_DICT_HZ.get(f"{band}_{system}")


def get_wavelength_m(band: str, system: str):
    f = get_frequency_hz(band, system)
    if f is None:
        return None
    return C / f


def _safe_std(x: np.ndarray, eps: float = 1e-12) -> float:
    s = float(np.std(x))
    return s if s > eps else 0.0


def _az_in_range(az: np.ndarray, az_min: float, az_max: float) -> np.ndarray:
    """Wrap-safe azimuth filter. Works even if range crosses 0."""
    az = np.asarray(az, dtype=float) % 360.0
    az_min = float(az_min) % 360.0
    az_max = float(az_max) % 360.0
    if az_min <= az_max:
        return (az >= az_min) & (az <= az_max)
    else:
        return (az >= az_min) | (az <= az_max)


def _split_by_time_gap(g: pd.DataFrame, gap_seconds):
    if gap_seconds is None:
        return [g]

    gg = g.copy()
    t = pd.to_datetime(gg[COL_TIME], errors="coerce")
    gg["_t"] = t
    gg = gg.sort_values("_t")
    dt = gg["_t"].diff().dt.total_seconds()

    seg_id = (dt > gap_seconds).cumsum()
    out = []
    for _, seg in gg.groupby(seg_id):
        out.append(seg.drop(columns=["_t"]))
    return out


def lomb_scargle_height(
    elev_deg: np.ndarray,
    snr: np.ndarray,
    band: str,
    system: str,
    h_min: float,
    h_max: float,
    h_step: float,
    detrend: bool = True,
    poly_order: int = 2,
):
    """Return (h_grid, power, peak_h, peak_power)."""
    f_hz = get_frequency_hz(band, system)
    if f_hz is None:
        return None

    elev_deg = np.asarray(elev_deg, dtype=float)
    snr = np.asarray(snr, dtype=float)

    m = ~(np.isnan(elev_deg) | np.isnan(snr))
    elev_deg = elev_deg[m]
    snr = snr[m]
    if elev_deg.size < 10:
        return None

    cf = C / f_hz / 2.0
    X = np.sin(np.deg2rad(elev_deg)) / cf

    idx = np.argsort(X)
    X = X[idx]
    Y = snr[idx]

    T = float(X.max() - X.min())
    if T < 1e-8:
        return None

    Y = Y - float(np.mean(Y))

    if detrend:
        denom = float(X.max() - X.min())
        if denom > 1e-12:
            Xn = (X - float(np.mean(X))) / denom * 2.0
            try:
                p = np.polyfit(Xn, Y, poly_order)
                Y = Y - np.polyval(p, Xn)
            except Exception:
                pass

    s = _safe_std(Y)
    if s <= 0:
        return None
    Y = Y / s

    h_grid = np.arange(h_min, h_max + 1e-12, h_step)
    power = np.zeros_like(h_grid)

    for i, h in enumerate(h_grid):
        w = 2.0 * np.pi * h

        sin_2wx = np.sin(2.0 * w * X)
        cos_2wx = np.cos(2.0 * w * X)
        tau = np.arctan2(np.sum(sin_2wx), np.sum(cos_2wx)) / (2.0 * w)

        phase = w * (X - tau)
        c = np.cos(phase)
        s_ = np.sin(phase)

        c_den = np.sum(c * c)
        s_den = np.sum(s_ * s_)
        if c_den > 1e-12 and s_den > 1e-12:
            power[i] = 0.5 * ((np.sum(Y * c) ** 2) / c_den + (np.sum(Y * s_) ** 2) / s_den)

    if power.size == 0:
        return None

    pk = int(np.argmax(power))
    return h_grid, power, float(h_grid[pk]), float(power[pk])


def qc_band(peak_h: float, peak_power: float, h_min: float, h_max: float):
    """Return (ok, reason)."""
    if peak_h <= h_min + EDGE_MARGIN_M or peak_h >= h_max - EDGE_MARGIN_M:
        return False, "REJECT:EDGE"
    if peak_power < MIN_PEAK_POWER:
        return False, "REJECT:LOW_POWER"
    return True, "OK"


def process_file(csv_path: str, out_dir: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Current columns: {list(df.columns)}")

    # Elevation filter
    df = df[(df[COL_ELEV] >= ELEV_MIN) & (df[COL_ELEV] <= ELEV_MAX)].copy()

    # Azimuth filter (if column exists)
    if COL_AZ in df.columns:
        az_mask = _az_in_range(df[COL_AZ].to_numpy(), AZ_MIN, AZ_MAX)
        df = df[az_mask].copy()
        az_note = f"{AZ_MIN:.1f}-{AZ_MAX:.1f}"
    else:
        az_note = "N/A (az column missing)"
        print(f"[WARN] Column '{COL_AZ}' not found. Azimuth filter skipped.")

    # ---------------- per-band ----------------
    per_band_rows = []
    per_band_best = {}  # (prn, band) -> info

    for (prn, band), g0 in df.groupby([COL_PRN, COL_BAND]):
        prn_str = str(prn)
        system = prn_str[0] if prn_str else ""

        segments = _split_by_time_gap(g0, TIME_GAP_SECONDS)

        best = None  # (peak_p, peak_h, nobs, t0, t1, h_grid, power)
        for seg in segments:
            elev = seg[COL_ELEV].to_numpy()
            snr = seg[COL_SNR].to_numpy()

            res = lomb_scargle_height(
                elev, snr, str(band), system,
                h_min=H_MIN, h_max=H_MAX, h_step=H_STEP,
                detrend=DETREND, poly_order=POLY_ORDER
            )
            if res is None:
                continue
            h_grid, power, peak_h, peak_p = res

            if best is None or peak_p > best[0]:
                t0 = seg[COL_TIME].iloc[0]
                t1 = seg[COL_TIME].iloc[-1]
                best = (peak_p, peak_h, int(len(seg)), t0, t1, h_grid, power)

        if best is None:
            continue

        peak_p, peak_h, nobs, t0, t1, h_grid, power = best
        ok, reason = qc_band(peak_h, peak_p, H_MIN, H_MAX)

        pmax = float(np.max(power)) if power.size else 0.0
        power_norm = (power / pmax) if pmax > 0 else power

        per_band_best[(prn_str, str(band))] = {
            "system": system,
            "band": str(band),
            "peak_h": float(peak_h),
            "peak_p": float(peak_p),
            "h_grid": h_grid,
            "power_norm": power_norm,
            "qc_ok": ok,
            "qc_reason": reason,
            "t0": t0,
            "t1": t1,
            "nobs": nobs,
        }

        per_band_rows.append({
            "时间_start": t0,
            "时间_end": t1,
            "卫星PRN": prn_str,
            "系统": system,
            "频段": str(band),
            "波长(m)": get_wavelength_m(str(band), system),
            "观测点数": nobs,
            "仰角范围(°)": f"{ELEV_MIN:.1f}-{ELEV_MAX:.1f}",
            "方位角范围(°)": az_note,
            "峰值高度(m)": f"{peak_h:.4f}",
            "峰值功率": f"{peak_p:.6f}",
            "QC": reason,
            "detrend": DETREND,
            "poly_order": POLY_ORDER if DETREND else "",
        })

    per_band_df = pd.DataFrame(per_band_rows)
    per_band_out = os.path.join(out_dir, os.path.splitext(os.path.basename(csv_path))[0] + "_per_band_qc.csv")
    per_band_df.to_csv(per_band_out, index=False, encoding=ENCODING_OUT)

    # ---------------- fusion ----------------
    fusion_rows = []

    if FUSION_METHOD == "none":
        fusion_out = os.path.join(out_dir, os.path.splitext(os.path.basename(csv_path))[0] + "_fusion_qc.csv")
        pd.DataFrame([]).to_csv(fusion_out, index=False, encoding=ENCODING_OUT)
        return per_band_out, fusion_out

    h_grid_ref = np.arange(H_MIN, H_MAX + 1e-12, H_STEP)

    for prn, g_prn in df.groupby(COL_PRN):
        prn_str = str(prn)
        system = prn_str[0] if prn_str else ""
        bands = sorted([str(b) for b in g_prn[COL_BAND].unique()])

        cand = []
        rejected = []

        for band in bands:
            key = (prn_str, band)
            if key not in per_band_best:
                rejected.append(f"{band}:NO_RESULT")
                continue

            info = per_band_best[key]
            if not info["qc_ok"]:
                rejected.append(f"{band}:{info['qc_reason']}")
                continue

            p = info["power_norm"]
            hg = info["h_grid"]
            if not np.allclose(hg, h_grid_ref):
                p = np.interp(h_grid_ref, hg, p)

            cand.append({
                "band": band,
                "peak_h": info["peak_h"],
                "peak_p": info["peak_p"],
                "power_norm": p,
                "nobs": info["nobs"],
            })

        if len(cand) < 2:
            fusion_rows.append({
                "卫星PRN": prn_str,
                "系统": system,
                "融合方法": FUSION_METHOD,
                "融合频段_used": ",".join([c["band"] for c in cand]),
                "融合频段_rejected": ",".join(rejected),
                "观测点数(累计)": int(sum(c["nobs"] for c in cand)),
                "仰角范围(°)": f"{ELEV_MIN:.1f}-{ELEV_MAX:.1f}",
                "方位角范围(°)": az_note,
                "融合峰值高度(m)": "",
                "融合峰值功率": "",
                "QC": "NO_FUSION:INSUFFICIENT_GOOD_BANDS",
            })
            continue

        # consensus filter by median peak height
        hs = np.array([c["peak_h"] for c in cand], dtype=float)
        med = float(np.median(hs))

        keep = []
        outlier = []
        for c in cand:
            if abs(c["peak_h"] - med) <= CONSENSUS_TOL_M:
                keep.append(c)
            else:
                outlier.append(f"{c['band']}:REJECT:OUTLIER({c['peak_h']:.2f}m)")

        rejected_all = rejected + outlier

        if len(keep) < 2:
            fusion_rows.append({
                "卫星PRN": prn_str,
                "系统": system,
                "融合方法": FUSION_METHOD,
                "融合频段_used": ",".join([c["band"] for c in keep]),
                "融合频段_rejected": ",".join(rejected_all),
                "观测点数(累计)": int(sum(c["nobs"] for c in keep)),
                "仰角范围(°)": f"{ELEV_MIN:.1f}-{ELEV_MAX:.1f}",
                "方位角范围(°)": az_note,
                "融合峰值高度(m)": "",
                "融合峰值功率": "",
                "QC": "NO_FUSION:CONSENSUS_FAIL",
                "median_peak_h(m)": f"{med:.4f}",
            })
            continue

        # fuse spectra
        P = np.vstack([c["power_norm"] for c in keep])
        if FUSION_METHOD == "multiply":
            p_fused = np.prod(P, axis=0)
        elif FUSION_METHOD == "sum":
            p_fused = np.sum(P, axis=0)
        else:
            raise ValueError("FUSION_METHOD must be 'none', 'multiply', or 'sum'")

        pk = int(np.argmax(p_fused))
        fused_h = float(h_grid_ref[pk])
        fused_p = float(p_fused[pk])

        # fused QC (boundary check)
        ok_fused, reason_fused = qc_band(fused_h, max(fused_p, MIN_PEAK_POWER), H_MIN, H_MAX)
        fused_qc = "OK" if ok_fused else f"REJECTED:{reason_fused}"

        fusion_rows.append({
            "卫星PRN": prn_str,
            "系统": system,
            "融合方法": FUSION_METHOD,
            "融合频段_used": ",".join([c["band"] for c in keep]),
            "融合频段_rejected": ",".join(rejected_all),
            "观测点数(累计)": int(sum(c["nobs"] for c in keep)),
            "仰角范围(°)": f"{ELEV_MIN:.1f}-{ELEV_MAX:.1f}",
            "方位角范围(°)": az_note,
            "融合峰值高度(m)": f"{fused_h:.4f}",
            "融合峰值功率": f"{fused_p:.6f}",
            "QC": fused_qc,
            "median_peak_h(m)": f"{med:.4f}",
        })

    fusion_df = pd.DataFrame(fusion_rows)
    fusion_out = os.path.join(out_dir, os.path.splitext(os.path.basename(csv_path))[0] + "_fusion_qc.csv")
    fusion_df.to_csv(fusion_out, index=False, encoding=ENCODING_OUT)

    return per_band_out, fusion_out


def main():
    print("=" * 72)
    print("GNSS-R Water Level Estimation (LS + Azimuth filter + QC fusion)")
    print("=" * 72)
    print("INPUT_CSV :", INPUT_CSV)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print(f"ELEV: {ELEV_MIN:.1f}–{ELEV_MAX:.1f} deg")
    print(f"AZ  : {AZ_MIN:.1f}–{AZ_MAX:.1f} deg")
    print(f"HEIGHT: {H_MIN:.2f}–{H_MAX:.2f} m (step {H_STEP:.3f})")
    print("DETREND:", DETREND, f"(poly_order={POLY_ORDER})")
    print("TIME_GAP_SECONDS:", TIME_GAP_SECONDS)
    print("FUSION_METHOD:", FUSION_METHOD)
    print("QC: EDGE_MARGIN_M =", EDGE_MARGIN_M,
          "| MIN_PEAK_POWER =", MIN_PEAK_POWER,
          "| CONSENSUS_TOL_M =", CONSENSUS_TOL_M)

    per_band_out, fusion_out = process_file(INPUT_CSV, OUTPUT_DIR)

    print("\nDone.")
    print("Per-band CSV:", per_band_out)
    print("Fusion   CSV:", fusion_out)
    print("=" * 72)


if __name__ == "__main__":
    main()
