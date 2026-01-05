#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""处理RINEX文件并计算角度和SNR - 集成版本"""

import os
import csv
import sys
import time
import math
from datetime import datetime, timedelta

# 导入自定义模块
from gps_io import rinex, sp3
from geometry import angles

# 文件路径配置
rinex_files = {
    1: r"D:\Amaster\Masterarbeit\data2025.08.04\1\SEPT2160.25O",
    2: r"D:\Amaster\Masterarbeit\data2025.08.04\2\SEPT2160.25O",
    3: r"D:\Amaster\Masterarbeit\data2025.08.04\3\SEPT2160.25O",
    4: r"D:\Amaster\Masterarbeit\data2025.08.04\4\SEPT2160.25O"
}

# SP3精密轨道文件
sp3_file = r"D:\Amaster\Masterarbeit\data2025.08.04\GFZ0MGXRAP_20252160000_01D_05M_ORB.SP3"

# 天线坐标 (纬度, 经度, 高程)
antenna_coords = {
    1: (48.721041302, 9.342573625, 299.741),
    2: (48.721041302, 9.342573625, 299.614),
    3: (48.721041302, 9.342573625, 299.446),
    4: (48.721041302, 9.342573625, 299.291)
}

# 方位角过滤范围 (度)
# 设置为None时不过滤，设置为(min_az, max_az)时只保留该范围内的数据
AZ_RANGE = (130, 200)

# 输出文件夹
output_dir = os.path.dirname(os.path.abspath(__file__))

# 地球自转角速度 (rad/s)
OMEGA_EARTH = 7.292115e-5
# 光速 (m/s)
C = 299792458.0

def freq_map(snr_code):
    """将SNR代码映射到频段"""
    if snr_code[1] == '1':
        return 'L1'
    elif snr_code[1] == '2':
        return 'L2'
    elif snr_code[1] == '5':
        return 'L5'
    elif snr_code[1] == '6':
        return 'L6'
    elif snr_code[1] == '7':
        return 'L7'
    elif snr_code[1] == '8':
        return 'L8'
    else:
        return snr_code[1]

def find_closest_sp3_epoch(obs_time_str, sp3_data):
    """找到最接近观测时间的SP3历元"""
    try:
        # 解析观测时间
        obs_dt = datetime.strptime(obs_time_str, "%Y-%m-%d %H:%M:%S.%f")
    except:
        try:
            obs_dt = datetime.strptime(obs_time_str, "%Y-%m-%d %H:%M:%S")
        except:
            return None
    
    # 找到最接近的SP3历元
    closest_epoch = None
    min_diff = float('inf')
    
    for sp3_epoch in sp3_data.keys():
        diff = abs((sp3_epoch - obs_dt).total_seconds())
        if diff < min_diff:
            min_diff = diff
            closest_epoch = sp3_epoch
    
    return closest_epoch

def parse_rinex_obs_with_angles(file_path, antenna_coord, sp3_data):
    """
    解析RINEX并计算角度
    返回: [(时间, PRN, 频段, SNR类型, SNR值, 方位角, 高度角), ...]
    """
    observations = []
    
    # 获取天线的ECEF坐标
    lat, lon, h = antenna_coord
    receiver_ecef = angles.llh2xyz(lat, lon, h)
    print(f"  天线坐标: 纬度={lat:.4f}°, 经度={lon:.4f}°, 高程={h:.1f}m")
    print(f"  ECEF坐标: X={receiver_ecef[0]:.2f}m, Y={receiver_ecef[1]:.2f}m, Z={receiver_ecef[2]:.2f}m")
    
    # 调试：打印第一个SP3历元中的卫星列表
    if sp3_data:
        first_sp3_epoch = list(sp3_data.keys())[0]
        first_sp3_sats = list(sp3_data[first_sp3_epoch].keys())
        print(f"  SP3卫星样本: {first_sp3_sats[:15]}")
        debug_count = 0
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        # 读取头部，找到SNR类型
        snr_indices = {}
        
        for line in f:
            if "SYS / # / OBS TYPES" in line:
                sys = line[0]
                count = int(line[4:6])
                obs_codes = line[6:60].split()[:count]
                
                sys_snr = {}
                for idx, code in enumerate(obs_codes):
                    if code.startswith('S'):
                        sys_snr[code] = idx
                
                if sys_snr:
                    snr_indices[sys] = sys_snr
            
            if "END OF HEADER" in line:
                break
        
        if not snr_indices:
            return observations
        
        # 解析数据部分
        epoch_time = None
        line_num = 0
        last_report = time.time()
        
        for line in f:
            line_num += 1
            now = time.time()
            if now - last_report > 2.0:
                print(f"  处理中... {line_num:,} 行, {len(observations):,} 条观测数据", flush=True)
                last_report = now
            
            # 历元标记行
            if line.startswith('>'):
                parts = line.split()
                if len(parts) >= 7:
                    year, month, day = int(parts[1]), int(parts[2]), int(parts[3])
                    hour, minute = int(parts[4]), int(parts[5])
                    sec = float(parts[6])
                    epoch_time = f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{sec:05.2f}"
                continue
            
            if not epoch_time or len(line) < 4:
                continue
            
            # 卫星数据行
            prn = line[0:3].strip()
            if not prn:
                continue
                
            sys = prn[0]
            if sys not in snr_indices:
                continue
            
            data = line[3:]
            
            # 每个观测值16个字符宽度
            for snr_code, idx in snr_indices[sys].items():
                start = idx * 16
                end = start + 16
                if start < len(data):
                    snr_str = data[start:end].strip()
                    if snr_str and snr_str != '':
                        try:
                            snr_value = float(snr_str)
                            freq = freq_map(snr_code)
                            
                            # 解析观测时间并使用插值获取卫星位置
                            try:
                                obs_dt = datetime.strptime(epoch_time, "%Y-%m-%d %H:%M:%S.%f")
                            except:
                                obs_dt = datetime.strptime(epoch_time, "%Y-%m-%d %H:%M:%S")
                            
                            sat_ecef = sp3.get_satellite_position_interpolated(sp3_data, prn, obs_dt)
                            az = None
                            el = None
                            
                            if sat_ecef is not None:
                                debug_count += 1
                                if debug_count <= 3:
                                    print(f"    [DEBUG] Interpolated {prn} at {obs_dt}")
                                
                                # 应用地球自转修正
                                distance = math.sqrt(
                                    (sat_ecef[0] - receiver_ecef[0])**2 +
                                    (sat_ecef[1] - receiver_ecef[1])**2 +
                                    (sat_ecef[2] - receiver_ecef[2])**2
                                )
                                signal_travel_time = distance / C
                                rotation_angle = -OMEGA_EARTH * signal_travel_time
                                
                                # 应用旋转矩阵
                                x_new = sat_ecef[0] * math.cos(rotation_angle) - sat_ecef[1] * math.sin(rotation_angle)
                                y_new = sat_ecef[0] * math.sin(rotation_angle) + sat_ecef[1] * math.cos(rotation_angle)
                                z_new = sat_ecef[2]
                                
                                sat_ecef_corrected = [x_new, y_new, z_new]
                                
                                # 计算方位角和高度角
                                az, el = angles.ecef_to_enuAzEl(lat, lon, receiver_ecef, sat_ecef_corrected)
                            
                            # 应用方位角过滤
                            if az is not None and AZ_RANGE is not None:
                                az_min, az_max = AZ_RANGE
                                if not (az_min <= az <= az_max):
                                    # 方位角不在范围内，跳过此观测
                                    continue
                            
                            observations.append((
                                epoch_time, prn, freq, snr_code, 
                                snr_value, az, el
                            ))
                        except ValueError:
                            pass
        
        print(f"  处理完成，共读取 {line_num:,} 行")
    
    return observations

def parse_rinex_obs_fast(file_path):
    """
    快速RINEX解析器，仅提取SNR数据
    返回: [(时间, PRN, 频段, SNR类型, SNR值), ...]
    """
    observations = []
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        # 读取头部，找到SNR类型
        snr_indices = {}
        
        for line in f:
            if "SYS / # / OBS TYPES" in line:
                sys = line[0]
                count = int(line[4:6])
                obs_codes = line[6:60].split()[:count]
                
                sys_snr = {}
                for idx, code in enumerate(obs_codes):
                    if code.startswith('S'):
                        sys_snr[code] = idx
                
                if sys_snr:
                    snr_indices[sys] = sys_snr
            
            if "END OF HEADER" in line:
                break
        
        if not snr_indices:
            return observations
        
        # 解析数据部分
        epoch_time = None
        line_num = 0
        last_report = time.time()
        
        for line in f:
            line_num += 1
            now = time.time()
            if now - last_report > 2.0:
                print(f"  处理中... {line_num:,} 行, {len(observations):,} 条观测数据", flush=True)
                last_report = now
            
            # 历元标记行
            if line.startswith('>'):
                parts = line.split()
                if len(parts) >= 7:
                    year, month, day = int(parts[1]), int(parts[2]), int(parts[3])
                    hour, minute = int(parts[4]), int(parts[5])
                    sec = float(parts[6])
                    epoch_time = f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{sec:05.2f}"
                continue
            
            if not epoch_time or len(line) < 4:
                continue
            
            # 卫星数据行
            prn = line[0:3].strip()
            if not prn:
                continue
                
            sys = prn[0]
            if sys not in snr_indices:
                continue
            
            data = line[3:]
            
            # 每个观测值16个字符宽度
            for snr_code, idx in snr_indices[sys].items():
                start = idx * 16
                end = start + 16
                if start < len(data):
                    snr_str = data[start:end].strip()
                    if snr_str and snr_str != '':
                        try:
                            snr_value = float(snr_str)
                            freq = freq_map(snr_code)
                            observations.append((epoch_time, prn, freq, snr_code, snr_value))
                        except ValueError:
                            pass
        
        print(f"  处理完成，共读取 {line_num:,} 行")
    
    return observations

def main():
    """主处理函数"""
    # 自动选择模式2（计算方位角和高度角+SNR）
    mode = '2'
    
    # 如果选择模式2，读取SP3文件
    sp3_data = None
    if mode == '2':
        if not os.path.exists(sp3_file):
            print(f"[ERROR] SP3文件不存在: {sp3_file}")
            print(f"将使用模式1（仅SNR）")
            mode = '1'
        else:
            print(f"[*] 读取SP3精密轨道文件...")
            try:
                sp3_data = sp3.read_sp3(sp3_file)
                print(f"[OK] SP3文件读取成功，包含 {len(sp3_data)} 个历元")
            except Exception as e:
                print(f"[ERROR] 读取SP3文件失败: {e}")
                print(f"将使用模式1（仅SNR）")
                mode = '1'
    
    for site_id, file_path in rinex_files.items():
        print(f"\n{'='*70}")
        print(f"处理站点 {site_id}")
        print(f"{'='*70}")
        print(f"文件: {file_path}")
        
        # 检查文件是否存在
        if not os.path.exists(file_path):
            print(f"[ERROR] 文件不存在，跳过")
            continue
        
        # 获取文件大小
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"文件大小: {file_size_mb:.1f} MB")
        
        # 确定输出文件名
        if mode == '2':
            output_file = os.path.join(output_dir, f"site_{site_id}_snr_angles.csv")
        else:
            output_file = os.path.join(output_dir, f"site_{site_id}_snr.csv")
        
        # 检查输出文件是否已存在
        if os.path.exists(output_file):
            output_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"[OK] 输出文件已存在 ({output_size_mb:.1f} MB)，跳过处理")
            
            # 显示该文件的行数
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    line_count = sum(1 for _ in f) - 1  # 减去标题行
                    print(f"  包含 {line_count:,} 条数据")
            except:
                pass
            continue
        
        try:
            # 解析RINEX文件
            print(f"[*] 开始解析...")
            start_time = time.time()
            
            if mode == '2' and sp3_data:
                if site_id in antenna_coords:
                    observations = parse_rinex_obs_with_angles(file_path, antenna_coords[site_id], sp3_data)
                else:
                    print(f"[ERROR] 站点 {site_id} 无坐标信息")
                    observations = parse_rinex_obs_fast(file_path)
            else:
                observations = parse_rinex_obs_fast(file_path)
            
            elapsed = time.time() - start_time
            
            if not observations:
                print(f"[ERROR] 未提取到任何观测数据")
                continue
            
            # 保存结果到CSV文件
            print(f"[*] 保存结果到CSV...")
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                if mode == '2':
                    writer.writerow(['时间', '卫星PRN', '频段', 'SNR类型', 'SNR值', '方位角(°)', '高度角(°)'])
                else:
                    writer.writerow(['时间', '卫星PRN', '频段', 'SNR类型', 'SNR值'])
                
                writer.writerows(observations)
            
            print(f"[OK] 成功处理 {len(observations):,} 条观测数据")
            print(f"[OK] 耗时: {elapsed:.1f} 秒")
            print(f"[OK] 结果已保存到: {output_file}")
            
        except Exception as e:
            print(f"[ERROR] 错误: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("RINEX文件处理脚本 - SNR和角度计算")
    print("=" * 70)
    main()
    print("\n" + "=" * 70)
    print("全部处理完成")
    print("=" * 70 + "\n")
