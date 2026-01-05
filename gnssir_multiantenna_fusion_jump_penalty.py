#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
GNSS-IR multi-antenna fusion with PHYSICAL constraints + JUMP PENALTY

New Feature: Jump Penalty
- 计算每个天线观测序列的跳跃程度（相邻时刻的差分）
- 跳跃大的观测降低权重，稳定的天线（如4号）权重提升
- 使用自适应惩罚：基于每个天线的局部稳定性调整权重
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

OUT_DIR = r"D:\Amaster\Masterarbeit\codnew\fusion_opt_out2"
# =============================================================================
# ANTENNA HEIGHTS (EDIT)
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

# Temporal smoothness on WL(t)
LAMBDA_SMOOTH = 60.0

# Robust IRLS (Huber)
IRLS_ITERS = 12
HUBER_K = 1.5

# Bias prior
SIGMA_BIAS_M = 0.03
BIAS_CLIP_M = 0.20

# Improve each antenna series
FILL_GAPS = True
REPLACE_OUTLIERS = True
OUTLIER_TOL_M = 0.50

# Weighting from quality
N_USED_SOFTCAP = 10.0
MIN_BASE_WEIGHT = 0.05
MIN_WEIGHT = 0.0

# =============================================================================
# JUMP PENALTY SETTINGS (NEW)
# =============================================================================

# 跳峰惩罚参数
ENABLE_JUMP_PENALTY = True

# 窗口大小：用于计算局部跳跃程度（时刻数）
JUMP_WINDOW = 5

# 跳跃阈值（米）：超过此值的跳跃开始受到惩罚
JUMP_THRESHOLD_M = 0.10

# 惩罚强度：跳跃惩罚的衰减系数（0=无惩罚，1=严格惩罚）
# 建议范围 0.3-0.7，越大惩罚越强
JUMP_PENALTY_ALPHA = 0.7

# 稳定性奖励：给整体最稳定的天线额外加权（1.0=无额外奖励）
STABILITY_BONUS = 1.2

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
# JUMP PENALTY FUNCTIONS (NEW)
# =============================================================================

def compute_jump_weights(wl_obs: np.ndarray, times_idx: np.ndarray, 
                        window: int = 5, threshold_m: float = 0.15,
                        alpha: float = 0.5) -> np.ndarray:
    """
    计算跳峰惩罚权重
    
    Args:
        wl_obs: 观测的水位序列
        times_idx: 对应的时间索引
        window: 计算局部跳跃的窗口大小
        threshold_m: 跳跃阈值（米）
        alpha: 惩罚强度 (0-1)
    
    Returns:
        jump_weights: 每个观测的跳峰权重 [0,1]
    """
    n = len(wl_obs)
    if n == 0:
        return np.ones(0, float)
    
    # 计算相邻点的差分（跳跃大小）
    df = pd.DataFrame({'idx': times_idx, 'wl': wl_obs})
    df = df.sort_values('idx').reset_index(drop=True)
    
    # 差分
    df['jump'] = df['wl'].diff().abs()
    
    # 计算局部跳跃程度（滑动窗口内的平均跳跃）
    df['local_jump'] = df['jump'].rolling(window=window, center=True, min_periods=1).mean()
    
    # 跳峰惩罚权重：超过阈值的部分进行指数衰减
    excess_jump = np.maximum(df['local_jump'].values - threshold_m, 0)
    jump_penalty = np.exp(-alpha * excess_jump / (threshold_m + 1e-6))
    
    # 映射回原始顺序
    result_map = dict(zip(df.index, jump_penalty))
    original_order = np.argsort(np.argsort(times_idx))
    
    return jump_penalty

def compute_antenna_stability(wl_obs_dict: dict, times_idx_dict: dict) -> dict:
    """
    计算每个天线的整体稳定性评分
    
    Returns:
        stability_scores: {antenna: score}, score越高越稳定
    """
    stability_scores = {}
    
    for ant in wl_obs_dict:
        wl = wl_obs_dict[ant]
        ti = times_idx_dict[ant]
        
        if len(wl) < 2:
            stability_scores[ant] = 0.5
            continue
        
        # 排序后计算差分
        df = pd.DataFrame({'idx': ti, 'wl': wl})
        df = df[np.isfinite(df['wl'])].sort_values('idx')
        
        if len(df) < 2:
            stability_scores[ant] = 0.5
            continue
        
        # 使用差分的MAD作为稳定性指标
        diffs = df['wl'].diff().dropna()
        if len(diffs) == 0:
            stability_scores[ant] = 0.5
            continue
        
        mad = np.median(np.abs(diffs - np.median(diffs)))
        stability_scores[ant] = float(mad)
    
    # 归一化：最稳定的得分为1，其他按比例
    if len(stability_scores) > 0:
        min_mad = min(stability_scores.values())
        if min_mad > 1e-9:
            for ant in stability_scores:
                # 反转：MAD小的（稳定）得分高
                stability_scores[ant] = min_mad / (stability_scores[ant] + 1e-9)
        else:
            # 如果最小MAD接近0，说明该天线非常稳定
            for ant in stability_scores:
                if stability_scores[ant] < 1e-9:
                    stability_scores[ant] = 1.0
                else:
                    stability_scores[ant] = 0.01 / (stability_scores[ant] + 1e-9)
    
    return stability_scores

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
        df["RH_obs_m"] = pd.to_numeric(df["height_m"], errors="coerce")
        ts[ant] = df

        qtab[ant] = quality_from_debug(SITE_DBG_FILES[ant])

    # Union time grid
    times = np.sort(pd.concat([ts[a][["time"]] for a in ts]).time.unique())
    T = len(times)
    t2i = {t:i for i,t in enumerate(times)}

    # Build observation vectors
    ti_list=[]; ant_list=[]; wlobs_list=[]; w0_list=[]
    wl_obs_by_ant = {a: [] for a in [1,2,3,4]}
    ti_by_ant = {a: [] for a in [1,2,3,4]}
    
    for ant in [1,2,3,4]:
        H = float(ANTENNA_HEIGHTS[ant])
        df = ts[ant].copy()
        df["ti"] = df["time"].map(t2i).astype(int)

        WL_obs = H - df["RH_obs_m"].to_numpy(float)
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
        
        # 保存每个天线的观测用于计算跳峰惩罚
        wl_obs_by_ant[ant] = df["WL_obs_m"].to_numpy(float)
        ti_by_ant[ant] = df["ti"].to_numpy(int)

    ti = np.concatenate(ti_list)
    ant = np.concatenate(ant_list)
    wl_obs = np.concatenate(wlobs_list)
    w0 = np.concatenate(w0_list)

    # === 计算跳峰惩罚权重 (NEW) ===
    jump_weights = np.ones_like(w0, float)
    
    if ENABLE_JUMP_PENALTY:
        print("\n=== 计算跳峰惩罚 ===")
        
        # 1. 计算每个天线的整体稳定性
        stability_scores = compute_antenna_stability(wl_obs_by_ant, ti_by_ant)
        print("天线稳定性评分 (1.0=最稳定):")
        for ant_id in [1,2,3,4]:
            print(f"  天线{ant_id}: {stability_scores[ant_id]:.4f}")
        
        # 2. 为每个天线的观测计算跳峰权重
        jump_weights_by_ant = {}
        offset = 0
        for i, ant_id in enumerate([1,2,3,4]):
            n_obs = len(ti_list[i])
            
            jw = compute_jump_weights(
                wl_obs_by_ant[ant_id],
                ti_by_ant[ant_id],
                window=JUMP_WINDOW,
                threshold_m=JUMP_THRESHOLD_M,
                alpha=JUMP_PENALTY_ALPHA
            )
            
            # 应用稳定性奖励：最稳定的天线获得额外加权
            if stability_scores[ant_id] > 0.95:  # 接近最稳定
                jw = jw * STABILITY_BONUS
                print(f"  天线{ant_id}获得稳定性奖励 {STABILITY_BONUS}x")
            
            jump_weights_by_ant[ant_id] = jw
            jump_weights[offset:offset+n_obs] = jw
            offset += n_obs
            
            avg_jw = float(np.mean(jw[np.isfinite(jw)]))
            print(f"  天线{ant_id}平均跳峰权重: {avg_jw:.4f}")
        
        # 3. 最终权重 = 基础权重 × 跳峰权重
        w0 = np.clip(w0 * jump_weights, MIN_WEIGHT, 1.0)
        print("跳峰惩罚已应用到观测权重")

    # Initialize WL(t)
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

    # Biases
    biases = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

    # IRLS loop
    w = w0.copy()
    inv_sig2 = 1.0 / (SIGMA_BIAS_M**2 + 1e-12)

    print("\n=== IRLS迭代 ===")
    for it in range(IRLS_ITERS):
        # update biases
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

        # solve WL with smoothing
        Sw = np.zeros(T, float)
        Sy = np.zeros(T, float)
        for tk, ak, yk, wk in zip(ti, ant, wl_obs, w):
            if (not np.isfinite(yk)) or wk <= 0:
                continue
            Sw[tk] += wk
            Sy[tk] += wk * (yk - biases[int(ak)])

        lam = float(LAMBDA_SMOOTH)
        a_diag = np.zeros(T, float)
        b_diag = np.zeros(T, float)
        c_diag = np.zeros(T, float)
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

        # robust weights update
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
            "stability_score": stability_scores.get(a, np.nan) if ENABLE_JUMP_PENALTY else np.nan,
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

    print("\n=== 完成 ===")
    print(f"输出目录: {OUT_DIR}")
    print("主要输出文件:")
    print(" - fused_waterlevel.csv (融合后的水位)")
    print(" - improved_site1..4.csv (各天线改进后的序列)")
    print(" - summary_metrics.csv (包含稳定性评分和偏差)")

if __name__ == "__main__":
    main()
