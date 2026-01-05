import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from pathlib import Path

# 读取 CSV 文件
script_dir = Path(__file__).parent
csv_file = script_dir.parent / 'realtime_out' / 'realtime_height_timeseries.csv'
df = pd.read_csv(csv_file)

# 转换时间列为 datetime 格式
df['time'] = pd.to_datetime(df['time'])

# 移除 height_m 为空的行
df_clean = df.dropna(subset=['height_m'])

# 创建图表
plt.figure(figsize=(14, 6))

# 绘制散点图
plt.scatter(df_clean['time'], df_clean['height_m'], alpha=0.6, s=30, label='Water Height')

# 连接散点的线
plt.plot(df_clean['time'], df_clean['height_m'], 'b-', alpha=0.3, linewidth=1)

# 绘制 IQR 范围线（如果存在这两列）
if 'iqr_left_m' in df.columns and 'iqr_right_m' in df.columns:
    df_iqr = df.dropna(subset=['iqr_left_m', 'iqr_right_m'])
    if not df_iqr.empty:
        plt.plot(df_iqr['time'], df_iqr['iqr_left_m'], 'r--', alpha=0.5, linewidth=1, label='IQR Left')
        plt.plot(df_iqr['time'], df_iqr['iqr_right_m'], 'g--', alpha=0.5, linewidth=1, label='IQR Right')

# 设置标签和标题
plt.xlabel('Time', fontsize=12)
plt.ylabel('Height (m)', fontsize=12)
plt.title('Real-time Water Height Time Series', fontsize=14, fontweight='bold')

# 格式化 x 轴日期显示
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
plt.gca().xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
plt.xticks(rotation=45, ha='right')

# 添加网格
plt.grid(True, alpha=0.3)

# 添加图例
plt.legend()

# 调整布局以防止标签被切掉
plt.tight_layout()

# 保存图表
output_file = script_dir.parent / 'realtime_out' / 'realtime_height_plot.png'
output_file.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(str(output_file), dpi=300, bbox_inches='tight')
print(f"图表已保存到: {output_file}")

# 显示统计信息
print(f"\n统计信息:")
print(f"总数据点: {len(df)}")
print(f"有效数据点 (非空值): {len(df_clean)}")
print(f"水位高度范围: {df_clean['height_m'].min():.2f} m - {df_clean['height_m'].max():.2f} m")
print(f"平均水位: {df_clean['height_m'].mean():.2f} m")
print(f"标准差: {df_clean['height_m'].std():.2f} m")

# 显示图表
plt.show()
