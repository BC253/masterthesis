import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# 读取 CSV 文件
script_dir = Path(__file__).parent
csv_file = script_dir.parent / 'realtime_out' / 'realtime_debug_per_group.csv'
df = pd.read_csv(csv_file)

# 转换时间列为 datetime 格式
df['time'] = pd.to_datetime(df['time'])

# 创建图表
fig, ax = plt.subplots(figsize=(16, 8))

# 获取所有卫星和波段的组合
groups = df.groupby(['prn', 'band'])

# 定义颜色映射 - 根据卫星编号和波段创建唯一颜色
prns = sorted(df['prn'].unique())
bands = sorted(df['band'].unique())

# 创建颜色映射
colors = {}
markers = {}
color_list = plt.cm.tab20(range(len(prns)))
marker_list = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', '+', 'x']

for i, prn in enumerate(prns):
    color = color_list[i % len(color_list)]
    for j, band in enumerate(bands):
        marker = marker_list[j % len(marker_list)]
        colors[(prn, band)] = color
        markers[(prn, band)] = marker

# 绘制每个组的散点
for (prn, band), group in groups:
    ax.scatter(
        group['time'], 
        group['peak_h_m'],
        color=colors[(prn, band)],
        marker=markers[(prn, band)],
        s=60,
        alpha=0.7,
        label=f'{prn}-{band}',
        edgecolors='black',
        linewidth=0.5
    )

# 设置标签和标题
ax.set_xlabel('Time', fontsize=12, fontweight='bold')
ax.set_ylabel('Peak Height (m)', fontsize=12, fontweight='bold')
ax.set_title('Real-time Water Height by Satellite and Band (Scatter Plot)', 
             fontsize=14, fontweight='bold')

# 格式化 x 轴日期显示
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=10))
plt.xticks(rotation=45, ha='right')

# 添加网格
ax.grid(True, alpha=0.3, linestyle='--')

# 添加图例（分多列显示）
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=1)

# 调整布局以防止标签被切掉
plt.tight_layout()

# 创建输出目录并保存图表
output_file = script_dir.parent / 'realtime_out' / 'realtime_debug_per_group_plot.png'
output_file.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(str(output_file), dpi=300, bbox_inches='tight')
print(f"图表已保存到: {output_file}")

# 显示统计信息
print(f"\n统计信息:")
print(f"总数据点: {len(df)}")
print(f"卫星数: {len(prns)}")
print(f"波段数: {len(bands)}")
print(f"卫星列表: {', '.join(prns)}")
print(f"波段列表: {', '.join(bands)}")
print(f"\n各卫星-波段组合的数据点数:")
for (prn, band), group in groups:
    print(f"  {prn}-{band}: {len(group)} 个点, 高度范围: {group['peak_h_m'].min():.2f} - {group['peak_h_m'].max():.2f} m")

# 显示图表
plt.show()
