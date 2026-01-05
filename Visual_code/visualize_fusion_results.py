#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
可视化多天线GNSS-IR融合结果
显示原始数据、修正后数据和融合水位
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 输入目录
INPUT_DIR = r"D:\Amaster\Masterarbeit\codnew\fusion_opt_out2"

# 输出图片路径
OUTPUT_IMG = os.path.join(INPUT_DIR, "fusion_comparison.png")

def load_data():
    """加载所有数据文件"""
    # 融合水位
    fused = pd.read_csv(os.path.join(INPUT_DIR, "fused_waterlevel.csv"))
    fused['time'] = pd.to_datetime(fused['time'])
    
    # 检测并统一列名（支持 WL_m 或 WL_fused_m）
    if 'WL_fused_m' in fused.columns:
        fused['WL_m'] = fused['WL_fused_m']
    elif 'WL_m' not in fused.columns:
        raise ValueError(f"未找到水位列！可用列: {fused.columns.tolist()}")
    
    # 各站点数据
    sites = {}
    for i in [1, 2, 3, 4]:
        df = pd.read_csv(os.path.join(INPUT_DIR, f"improved_site{i}.csv"))
        df['time'] = pd.to_datetime(df['time'])
        
        # 统一列名（支持两种格式）
        # 格式1: obs_height_m, model_height_m, corrected_height_m
        # 格式2: WL_obs_m/RH_obs_m, WL_model_m/RH_model_m, WL_corrected_m/RH_corrected_m
        if 'WL_obs_m' in df.columns:
            df['obs_height_m'] = df['WL_obs_m']
            df['model_height_m'] = df['WL_model_m']
            df['corrected_height_m'] = df['WL_corrected_m']
            df['residual_m'] = df.get('WL_residual_m', df.get('residual_m', None))
        
        sites[i] = df
    
    # 汇总指标
    summary = pd.read_csv(os.path.join(INPUT_DIR, "summary_metrics.csv"))
    
    return fused, sites, summary

def plot_comparison(fused, sites, summary):
    """绘制对比图"""
    fig, axes = plt.subplots(5, 1, figsize=(16, 20))
    fig.suptitle('Multi-Antenna GNSS-IR Fusion Results Comparison', fontsize=16, fontweight='bold')
    
    # 颜色方案
    colors = {
        1: '#1f77b4',  # 蓝色
        2: '#ff7f0e',  # 橙色
        3: '#2ca02c',  # 绿色
        4: '#d62728',  # 红色
    }
    
    # 第一个子图：融合水位
    ax0 = axes[0]
    ax0.plot(fused['time'], fused['WL_m'], 'k-', linewidth=2, label='Fused Water Level')
    ax0.set_ylabel('Water Level (m)', fontsize=11)
    ax0.set_title('Fused Water Level Time Series', fontsize=12, fontweight='bold')
    ax0.legend(loc='best')
    ax0.grid(True, alpha=0.3)
    ax0.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    
    # 子图2-5：各个站点的对比
    for idx, ant in enumerate([1, 2, 3, 4], start=1):
        ax = axes[idx]
        df = sites[ant]
        color = colors[ant]
        
        # 获取该站点的偏差值（兼容不同列名）
        site_row = summary[summary['antenna'] == ant]
        bias = site_row['bias_m'].values[0]
        
        # 兼容不同的RMSE列名
        if 'rmse_WLobs_minus_model_m' in summary.columns:
            rmse_before = site_row['rmse_WLobs_minus_model_m'].values[0]
        else:
            rmse_before = site_row['rmse_obs_minus_model_m'].values[0]
        
        rmse_after = site_row['rmse_corrected_minus_model_m'].values[0]
        n_filled = site_row['n_filled_or_replaced'].values[0]
        
        # 绘制原始观测数据（有缺失）
        mask_obs = df['obs_height_m'].notna()
        ax.scatter(df.loc[mask_obs, 'time'], df.loc[mask_obs, 'obs_height_m'], 
                  s=20, alpha=0.6, color=color, label=f'Original Obs', zorder=2)
        
        # 绘制修正后的数据（填补了缺失）
        ax.plot(df['time'], df['corrected_height_m'], 
               linewidth=1.5, color=color, alpha=0.8, label='Corrected Data', zorder=3)
        
        # 标记填补/替换的点
        mask_filled = df['is_filled_or_replaced'] == 1
        if mask_filled.any():
            ax.scatter(df.loc[mask_filled, 'time'], df.loc[mask_filled, 'corrected_height_m'],
                      s=50, marker='x', color='red', alpha=0.7, label='Filled/Replaced', zorder=4)
        
        # 绘制模型预测（融合水位+偏差）
        ax.plot(df['time'], df['model_height_m'], 
               '--', linewidth=1, color='gray', alpha=0.7, label='Model (WL+bias)', zorder=1)
        
        ax.set_ylabel('Height (m)', fontsize=11)
        ax.set_title(f'Site {ant} - Bias: {bias:.4f}m | RMSE before: {rmse_before:.4f}m → after: {rmse_after:.4f}m | Filled: {n_filled}', 
                    fontsize=11)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        
        if idx < 4:  # 除了最后一个子图，其他隐藏x轴标签
            ax.set_xticklabels([])
    
    # 设置最后一个子图的x轴标签
    axes[-1].set_xlabel('Time', fontsize=11)
    
    # 旋转x轴标签
    for ax in axes:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300, bbox_inches='tight')
    print(f"✓ 图表已保存到: {OUTPUT_IMG}")
    plt.show()

def plot_all_sites_overlay(fused, sites):
    """绘制所有站点叠加对比图"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle('All Sites Data Comparison', fontsize=16, fontweight='bold')
    
    colors = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c', 4: '#d62728'}
    
    # 上图：原始观测数据
    ax1.set_title('Original Observations (All Sites)', fontsize=12, fontweight='bold')
    for ant in [1, 2, 3, 4]:
        df = sites[ant]
        mask = df['obs_height_m'].notna()
        ax1.scatter(df.loc[mask, 'time'], df.loc[mask, 'obs_height_m'],
                   s=15, alpha=0.6, color=colors[ant], label=f'Site {ant}')
    
    # 添加融合水位
    ax1.plot(fused['time'], fused['WL_m'], 'k-', linewidth=2, alpha=0.7, label='Fused WL')
    ax1.set_ylabel('Height (m)', fontsize=11)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    
    # 下图：修正后数据
    ax2.set_title('Corrected Data (All Sites)', fontsize=12, fontweight='bold')
    for ant in [1, 2, 3, 4]:
        df = sites[ant]
        ax2.plot(df['time'], df['corrected_height_m'],
                linewidth=1.5, alpha=0.7, color=colors[ant], label=f'Site {ant}')
    
    # 添加融合水位
    ax2.plot(fused['time'], fused['WL_m'], 'k-', linewidth=2, alpha=0.7, label='Fused WL')
    ax2.set_ylabel('Height (m)', fontsize=11)
    ax2.set_xlabel('Time', fontsize=11)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    
    for ax in [ax1, ax2]:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    overlay_img = os.path.join(INPUT_DIR, "all_sites_overlay.png")
    plt.savefig(overlay_img, dpi=300, bbox_inches='tight')
    print(f"✓ 叠加对比图已保存到: {overlay_img}")
    plt.show()

def print_summary(summary):
    """打印汇总信息"""
    print("\n" + "="*80)
    print("融合结果汇总统计")
    print("="*80)
    print(summary.to_string(index=False))
    print("="*80 + "\n")

def main():
    print("正在加载数据...")
    fused, sites, summary = load_data()
    
    print_summary(summary)
    
    print("正在生成对比图...")
    plot_comparison(fused, sites, summary)
    
    print("正在生成叠加对比图...")
    plot_all_sites_overlay(fused, sites)
    
    print("\n✓ 所有图表生成完成！")

if __name__ == "__main__":
    main()

