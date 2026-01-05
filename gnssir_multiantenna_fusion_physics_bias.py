#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
GNSS-IR multi-antenna fusion with STRONG physical constraints (reflector height -> water level)

You confirmed:
- The per-antenna time series "height_m" is REFLECTOR HEIGHT RH(t): antenna-to-water distance (meters).

Physics:
- If antenna height above datum is H_i (meters), then water level WL(t) (same datum) satisfies:
    WL(t) = H_i - RH_i(t)
- But your measured H_i (from ruler) has cm-level uncertainty -> leads to per-antenna small bias.

Strategy:
1) Convert each antenna's RH to an observed water level:
    WL_obs_i(t) = H_i_meas - RH_i(t)
2) Fuse all antennas to a common WL(t) with:
    WL_obs_i(t) = WL(t) + b_i + noise
   where b_i is a SMALL per-antenna bias (cm-level), with strong prior:
    b_i ~ N(0, sigma_bias^2)
   (b1 fixed to 0 by default)
3) Robust IRLS (Huber) + temporal smoothing on WL(t):
    lambda * sum (WL[t]-WL[t-1])^2
4) Output:
   - fused_waterlevel.csv (WL)
   - improved_site{i}.csv (obs/model/corrected WL and RH for each antenna)
   - summary_metrics.csv (estimated biases and stats)

Why this fixes your "site1-site2 only 1 cm" issue:
- Biases are now constrained to be small (cm) around 0, because WL_obs already uses measured H_i.
- The large physical height differences (12.7 cm etc.) are already handled in WL_obs via H_i.
- Bias now represents only your measurement error + small antenna/system offsets.

Run:
- Edit PATHS + ANTENNA_HEIGHTS below, then run in VS Code.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

# =============================================================================
# PATHS (EDIT)
# =============================================================================

SITE_TS_FILES = {
    1: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_height_timeseries.csv",
    2: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_height_timeseries2.csv",
    3: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_height_timeseries3.csv",
    4: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_height_timeseries4.csv",
}

SITE_DBG_FILES = {
    1: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_debug_per_group.csv",
    2: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_debug_per_group2.csv",
    3: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_debug_per_group3.csv",
    4: r"D:\Amaster\Masterarbeit\codnew\realtime_out\realtime_debug_per_group4.csv",
}

OUT_DIR = r"D:\Amaster\Masterarbeit\codnew\realtime_out\fusion_opt_out2"

# =============================================================================
# ANTENNA HEIGHTS (EDIT)  meters, same datum as your measurement
# These are the values you sent earlier (ellipsoidal height / approx).
# =============================================================================

ANTENNA_HEIGHTS = {
    1: 299.741,
    2: 299.614,
    3: 299.446,
    4: 299.291,
}

# =============================================================================
# MODEL SETTINGS
# =============================================================================

# Temporal smoothness on WL(t): lambda * Σ (WL[t]-WL[t-1])^2
LAMBDA_SMOOTH = 60.0   # try 20~150 (bigger => smoother)

# Robust IRLS (Huber)
IRLS_ITERS = 12
HUBER_K = 1.5

# Bias prior (strong physical constraint): b_i ~ N(0, sigma_bias^2)
SIGMA_BIAS_M = 0.03     # 3 cm prior std; if your ruler is worse, use 0.05
BIAS_CLIP_M = 0.20      # absolute safety bound (won't bind if sigma is small)

# Improve each antenna series
FILL_GAPS = True
REPLACE_OUTLIERS = True
OUTLIER_TOL_M = 0.50     # for WL_obs residuals (meters). Start 0.3~0.8.

# Weighting from quality
N_USED_SOFTCAP = 10.0
MIN_BASE_WEIGHT = 0.05
MIN_WEIGHT = 0.0

# =============================================================================
# Helpers
# =============================================================================

def mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad + 1e-12

def huber_weight(r: np.ndarray, sigma: float, k: float) -> np.ndarray:
    if (not np.isfinite(sigma)) or sigma <= 0:
        return np.ones_like(r, float)
    c = k * sigma
    a = np.abs(r)
    w = np.ones_like(r, float)
    m = a > c
    w[m] = c / (a[m] + 1e-12)
    return w

def base_weight_from_ts(df: pd.DataFrame) -> np.ndarray:
    n = pd.to_numeric(df.get("n_used", np.nan), errors="coerce").to_numpy(float)
    w = np.clip(n / N_USED_SOFTCAP, 0.0, 1.0)

    if "notes" in df.columns:
        s = df["notes"].astype(str).str.upper()
        low = s.str.contains("NO_VALID") | s.str.contains("HOLD") | s.str.contains("REJECT") | s.str.contains("LOW")
        w[low.values] *= 0.2

    return np.clip(w, MIN_BASE_WEIGHT, 1.0)

def quality_from_debug(debug_path: str) -> pd.DataFrame:
    """
    Per-epoch q_power in [0.05, 1], based on sum of peak_power over OK groups.
    """
    d = pd.read_csv(debug_path)
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    d = d.dropna(subset=["time"])
    ok = d[d["qc"].astype(str).str.upper().eq("OK")].copy()
    if ok.empty:
        return pd.DataFrame({"time": pd.to_datetime([]), "q_power": []})

    agg = ok.groupby("time").agg(
        ok_groups=("peak_power", "size"),
        sum_power=("peak_power", "sum"),
    ).reset_index()

    sp = agg["sum_power"].to_numpy(float)
    sp_log = np.log1p(np.maximum(sp, 0.0))
    scale = np.nanmedian(sp_log) if np.isfinite(sp_log).any() else 1.0
    scale = scale if scale > 1e-12 else 1.0

    q = sp_log / (3.0 * scale)
    q = np.clip(q, 0.05, 1.0)
    agg["q_power"] = q
    return agg[["time", "q_power", "ok_groups", "sum_power"]]

def solve_tridiagonal(a, b, c, d):
    """
    Thomas algorithm for tri-diagonal system:
      a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]
    with a[0]=0, c[-1]=0.
    """
    n = len(b)
    cp = np.zeros(n, float)
    dp = np.zeros(n, float)
    x  = np.zeros(n, float)

    denom0 = b[0] + 1e-12
    cp[0] = c[0] / denom0 if n > 1 else 0.0
    dp[0] = d[0] / denom0

    for i in range(1, n):
        denom = b[i] - a[i] * cp[i-1]
        denom = denom + 1e-12
        cp[i] = (c[i] / denom) if i < n-1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i-1]) / denom

    x[-1] = dp[-1]
    for i in range(n-2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i+1]
    return x

# =============================================================================
# Main
# =============================================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load
    ts = {}
    qtab = {}
    for ant in [1,2,3,4]:
        if ant not in ANTENNA_HEIGHTS:
            raise ValueError(f"Missing ANTENNA_HEIGHTS for site{ant}")

        df = pd.read_csv(SITE_TS_FILES[ant])
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

        # Your per-antenna series is reflector height RH (antenna-to-water distance)
        df["RH_obs_m"] = pd.to_numeric(df["height_m"], errors="coerce")
        ts[ant] = df

        qtab[ant] = quality_from_debug(SITE_DBG_FILES[ant])

    # Union time grid
    times = np.sort(pd.concat([ts[a][["time"]] for a in ts]).time.unique())
    T = len(times)
    t2i = {t:i for i,t in enumerate(times)}

    # Build observation vectors: WL_obs = H_meas - RH_obs
    ti_list=[]; ant_list=[]; wlobs_list=[]; w0_list=[]
    for ant in [1,2,3,4]:
        H = float(ANTENNA_HEIGHTS[ant])
        df = ts[ant].copy()
        df["ti"] = df["time"].map(t2i).astype(int)

        WL_obs = H - df["RH_obs_m"].to_numpy(float)  # water level from this antenna
        df["WL_obs_m"] = WL_obs

        w_base = base_weight_from_ts(df)

        if not qtab[ant].empty:
            df = df.merge(qtab[ant][["time","q_power"]], on="time", how="left")
            qp = df["q_power"].to_numpy(float)
            qp = np.where(np.isfinite(qp), qp, 0.2)
        else:
            qp = np.full(len(df), 0.2, float)

        w0 = np.clip(w_base * qp, 0.02, 1.0)

        ti_list.append(df["ti"].to_numpy(int))
        ant_list.append(np.full(len(df), ant, int))
        wlobs_list.append(df["WL_obs_m"].to_numpy(float))
        w0_list.append(w0)

    ti = np.concatenate(ti_list)
    ant = np.concatenate(ant_list)
    wl_obs = np.concatenate(wlobs_list)
    w0 = np.concatenate(w0_list)

    # Initialize WL(t) as weighted median per epoch
    WL = np.full(T, np.nan, float)
    tmp = pd.DataFrame({"ti":ti, "y":wl_obs, "w":w0})
    for t in range(T):
        g = tmp[tmp["ti"]==t]
        vv = g["y"].to_numpy(float)
        ww = g["w"].to_numpy(float)
        m = np.isfinite(vv)
        if np.any(m):
            vv = vv[m]; ww = ww[m]
            idx = np.argsort(vv)
            vv = vv[idx]; ww = ww[idx]
            cw = np.cumsum(ww)
            WL[t] = vv[np.searchsorted(cw, 0.5*np.sum(ww))]
    WL[np.isnan(WL)] = np.nanmedian(WL) if np.isfinite(WL).any() else 0.0

    # Biases: b1=0 fixed; others small (cm) with strong prior
    biases = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

    # IRLS loop
    w = w0.copy()
    inv_sig2 = 1.0 / (SIGMA_BIAS_M**2 + 1e-12)

    for it in range(IRLS_ITERS):
        # --- update biases (given WL) with prior ---
        for a in [2,3,4]:
            m = (ant == a) & np.isfinite(wl_obs) & (w > 0)
            if not np.any(m):
                continue
            r = wl_obs[m] - WL[ti[m]]
            num = float(np.sum(w[m] * r))
            den = float(np.sum(w[m]) + inv_sig2)
            b = num / (den + 1e-12)
            b = float(np.clip(b, -BIAS_CLIP_M, BIAS_CLIP_M))
            biases[a] = b
        biases[1] = 0.0

        # --- solve WL (given biases) with smoothing ---
        Sw = np.zeros(T, float)
        Sy = np.zeros(T, float)
        for tk, ak, yk, wk in zip(ti, ant, wl_obs, w):
            if (not np.isfinite(yk)) or wk <= 0:
                continue
            Sw[tk] += wk
            Sy[tk] += wk * (yk - biases[int(ak)])

        lam = float(LAMBDA_SMOOTH)
        a_diag = np.zeros(T, float)   # lower
        b_diag = np.zeros(T, float)   # main
        c_diag = np.zeros(T, float)   # upper
        rhs = Sy.copy()

        for t in range(T):
            b_diag[t] = Sw[t]
            if t > 0:
                a_diag[t] = -lam
                b_diag[t] += lam
            if t < T-1:
                c_diag[t] = -lam
                b_diag[t] += lam

        WL = solve_tridiagonal(a_diag, b_diag, c_diag, rhs)

        # --- robust weights update ---
        yhat = WL[ti] + np.array([biases[int(a)] for a in ant], float)
        resid = wl_obs - yhat
        sig = mad_sigma(resid)
        w = np.clip(w0 * huber_weight(resid, sig, HUBER_K), MIN_WEIGHT, 1.0)

        print(f"IRLS {it+1}/{IRLS_ITERS} | sigma(MAD)={sig:.4f} m | "
              f"b2={biases[2]:+.4f} b3={biases[3]:+.4f} b4={biases[4]:+.4f}")

    # Output fused WL
    fused = pd.DataFrame({"time": times, "WL_fused_m": WL})
    fused.to_csv(os.path.join(OUT_DIR, "fused_waterlevel.csv"), index=False, encoding="utf-8-sig")

    # Per-antenna improved series
    summaries = []
    for a in [1,2,3,4]:
        H = float(ANTENNA_HEIGHTS[a])
        df = ts[a][["time", "RH_obs_m"]].copy()

        df2 = pd.DataFrame({"time": times})
        df2 = df2.merge(df, on="time", how="left")

        RH_obs = df2["RH_obs_m"].to_numpy(float)
        WL_obs = H - RH_obs

        WL_model = WL + biases[a]
        RH_model = H - WL_model

        resid = WL_obs - WL_model

        WL_corr = WL_obs.copy()
        RH_corr = RH_obs.copy()
        repl = np.zeros(T, bool)

        if FILL_GAPS:
            m = ~np.isfinite(WL_corr)
            WL_corr[m] = WL_model[m]
            RH_corr[m] = RH_model[m]
            repl[m] = True

        if REPLACE_OUTLIERS:
            m = np.isfinite(WL_obs) & (np.abs(resid) > OUTLIER_TOL_M)
            WL_corr[m] = WL_model[m]
            RH_corr[m] = RH_model[m]
            repl[m] = True

        overlap = np.isfinite(WL_obs)
        rmse_before = float(np.sqrt(np.mean((WL_obs[overlap]-WL_model[overlap])**2))) if np.any(overlap) else np.nan
        mae_before  = float(np.mean(np.abs(WL_obs[overlap]-WL_model[overlap]))) if np.any(overlap) else np.nan

        rmse_after = float(np.sqrt(np.mean((WL_corr-WL_model)**2)))
        mae_after  = float(np.mean(np.abs(WL_corr-WL_model)))

        summaries.append({
            "antenna": a,
            "H_meas_m": H,
            "bias_m": biases[a],
            "sigma_bias_prior_m": SIGMA_BIAS_M,
            "rmse_WLobs_minus_model_m": rmse_before,
            "mae_WLobs_minus_model_m": mae_before,
            "rmse_corrected_minus_model_m": rmse_after,
            "mae_corrected_minus_model_m": mae_after,
            "n_times": int(T),
            "n_obs": int(np.sum(overlap)),
            "n_filled_or_replaced": int(np.sum(repl)),
        })

        out = pd.DataFrame({
            "time": times,
            "RH_obs_m": RH_obs,
            "WL_obs_m": WL_obs,
            "WL_model_m": WL_model,
            "RH_model_m": RH_model,
            "WL_corrected_m": WL_corr,
            "RH_corrected_m": RH_corr,
            "WL_residual_m": resid,
            "is_filled_or_replaced": repl.astype(int),
        })
        out.to_csv(os.path.join(OUT_DIR, f"improved_site{a}.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame(summaries).to_csv(os.path.join(OUT_DIR, "summary_metrics.csv"), index=False, encoding="utf-8-sig")

    print("\nDONE ->", OUT_DIR)
    print("Key outputs:")
    print(" - fused_waterlevel.csv")
    print(" - improved_site1..4.csv")
    print(" - summary_metrics.csv")

if __name__ == "__main__":
    main()
