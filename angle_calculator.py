"""
多卫星系统角度计算模块
负责计算GPS、GLONASS、Galileo、BeiDou信号的方位角、高度角和SNR分析
集成了Fortran算法的高精度特性
"""

import pandas as pd
import numpy as np
from datetime import datetime
from gps_io import rinex, sp3
from geometry import angles
import logging
import os

logger = logging.getLogger(__name__)

class MultiConstellationAngleCalculator:
    """多卫星系统角度计算器 - 支持所有GNSS卫星系统和频段"""
    
    def __init__(self, sp3_file):
        self.sp3_file = sp3_file
        
        # 地球自转角速度 (rad/s)
        self.omega_earth = 7.292115e-5
        
        # 光速 (m/s)
        self.c = 299792458.0
        
        # 定义各卫星系统的频率 (Hz)
        self.frequencies = {
            # GPS
            'L1': 1575.42e6,
            'L2': 1227.60e6,
            'L2C': 1227.60e6,
            'L5': 1176.45e6,
            # GLONASS
            'G1': 1602e6,  # 近似值，实际有FDMA偏移
            'G2': 1246e6,  # 近似值
            # Galileo
            'E1': 1575.42e6,
            'E5a': 1176.45e6,
            'E5b': 1207.14e6,
            'E6': 1278.75e6,
            'E5': 1191.795e6,  # E5a和E5b的AltBOC
            # BeiDou
            'B1': 1561.098e6,
            'B2': 1207.14e6,
            'B2a': 1176.45e6,
            'B3': 1268.52e6,
            'B2b': 1207.14e6
        }
        
        # 卫星系统标识
        self.constellation_codes = {
            'G': 'GPS',
            'R': 'GLONASS', 
            'E': 'Galileo',
            'C': 'BeiDou'
        }
        
        # SNR选项配置
        self.snr_option = 66  # 默认0-30度
    
    def set_snr_option(self, option):
        """设置SNR选项"""
        self.snr_option = option
    
    def get_elevation_limits(self):
        """根据SNR选项获取高度角限制"""
        if self.snr_option == 99:
            return 5, 30
        elif self.snr_option == 50:
            return 0, 10
        elif self.snr_option == 66:
            return 0, 30
        elif self.snr_option == 88:
            return 0, 90
        else:
            return 5, 30  # 默认
    
    def get_user_confirmation(self, message):
        """获取用户确认"""
        while True:
            response = input(f"{message} (y/n): ").lower().strip()
            if response in ['y', 'yes', '是', 'Y']:
                return True
            elif response in ['n', 'no', '否', 'N']:
                return False
            else:
                print("请输入 y 或 n")
    
    def calculate_angles_and_snr(self, rinex_files, antenna_coords, coord_manager):
        """计算多卫星系统的方位角、高度角和SNR"""
        print("\n=== 步骤2: 多卫星系统角度和SNR计算 ===")
        
        all_data = []
        
        for ant_id, rinex_file in rinex_files.items():
            if ant_id not in antenna_coords:
                print(f"跳过天线{ant_id}: 无坐标信息")
                continue
                
            print(f"\n处理天线{ant_id}: {os.path.basename(rinex_file)}")
            
            # 读取RINEX文件
            try:
                obs_data = rinex.parse_rinex_obs(rinex_file)
                print(f"  读取到 {len(obs_data)} 个观测记录")
            except Exception as e:
                print(f"  读取RINEX文件失败: {e}")
                continue
            
            # 读取SP3文件
            try:
                sp3_data = sp3.read_sp3(self.sp3_file)
                print(f"  读取到 {len(sp3_data)} 个卫星位置")
            except Exception as e:
                print(f"  读取SP3文件失败: {e}")
                continue
            
            # 获取天线坐标
            lat, lon, h = antenna_coords[ant_id]
            print(f"  天线坐标: 纬度={lat:.6f}°, 经度={lon:.6f}°, 高程={h:.3f}m")
            
            # 处理每个观测记录
            for epoch_time, prn, freq_code, snr_value in obs_data:
                # 解析PRN获取卫星系统
                constellation = self._parse_constellation(prn)
                if constellation not in self.constellation_codes:
                    continue
                
                # 检查频段是否有效
                if not self._is_valid_frequency(constellation, freq_code):
                    continue
                
                # 调试信息
                if len(all_data) < 10:  # 只打印前10条
                    print(f"    处理: {prn} {freq_code} SNR={snr_value}")
                
                # 计算卫星位置
                sat_pos = self._calculate_satellite_position(
                    epoch_time, prn, sp3_data, lat, lon, h
                )
                if sat_pos is None:
                    if len(all_data) < 10:
                        print(f"      卫星位置计算失败: {prn}")
                    continue
                
                # 计算方位角和高度角
                az, el = self._calculate_angles(sat_pos, lat, lon, h)
                if az is None or el is None:
                    if len(all_data) < 10:
                        print(f"      角度计算失败: {prn}")
                    continue
                
                # 应用高度角过滤
                elev_min, elev_max = self.get_elevation_limits()
                if not (elev_min <= el <= elev_max):
                    if len(all_data) < 10:
                        print(f"      高度角过滤: {prn} el={el:.1f}° (范围: {elev_min}-{elev_max}°)")
                    continue
                
                # 获取频率名称
                freq_name = self._get_frequency_name(constellation, freq_code)
                
                # 存储数据
                all_data.append({
                    'time': epoch_time,
                    'PRN': prn,
                    'frequency': freq_code,
                    'frequency_name': freq_name,
                    'constellation': self.constellation_codes[constellation],
                    'antenna': ant_id,
                    'elevation_deg': el,
                    'azimuth_deg': az,
                    'SNR': snr_value
                })
            
            print(f"  天线{ant_id}处理完成，共 {len([d for d in all_data if d['antenna'] == ant_id])} 个有效观测")
        
        # 保存数据
        if all_data:
            df = pd.DataFrame(all_data)
            output_file = "multi_constellation_snr_output.csv"
            df.to_csv(output_file, index=False)
            print(f"\n多卫星系统SNR数据已保存到: {output_file}")
            print(f"总数据点: {len(df)}")
            print(f"包含卫星系统: {df['constellation'].unique()}")
            print(f"包含频段: {df['frequency_name'].unique()}")
        else:
            print("未找到有效的SNR数据")
    
    def _parse_constellation(self, prn):
        """解析PRN获取卫星系统标识"""
        if prn.startswith('G'):
            return 'G'  # GPS
        elif prn.startswith('R'):
            return 'R'  # GLONASS
        elif prn.startswith('E'):
            return 'E'  # Galileo
        elif prn.startswith('C'):
            return 'C'  # BeiDou
        else:
            return None
    
    def _is_valid_frequency(self, constellation, freq_code):
        """检查是否为有效的频段"""
        # RINEX中的频率代码是字符串格式，如"S1", "S2"等
        # 提取数字部分
        if isinstance(freq_code, str):
            # 提取字符串中的数字
            import re
            match = re.search(r'\d+', freq_code)
            if match:
                freq_int = int(match.group())
            else:
                return False
        else:
            try:
                freq_int = int(freq_code)
            except (ValueError, TypeError):
                return False
            
        valid_frequencies = {
            'G': [1, 2, 5],  # GPS: L1, L2, L5
            'R': [1, 2],     # GLONASS: G1, G2
            'E': [1, 5, 6, 7, 8],  # Galileo: E1, E5a, E6, E5b, E5
            'C': [1, 2, 3, 6, 7]   # BeiDou: B1, B2, B3, B2a, B2b
        }
        return freq_int in valid_frequencies.get(constellation, [])
    
    def _get_snr_value(self, snr_value):
        """获取SNR值"""
        # 现在SNR值直接是数字
        return snr_value if snr_value is not None else None
    
    def _get_frequency_name(self, constellation, freq_code):
        """获取频率名称"""
        # 提取频率代码中的数字
        if isinstance(freq_code, str):
            import re
            match = re.search(r'\d+', freq_code)
            if match:
                freq_int = int(match.group())
            else:
                return f'F{freq_code}'
        else:
            try:
                freq_int = int(freq_code)
            except (ValueError, TypeError):
                return f'F{freq_code}'
            
        freq_names = {
            'G': {1: 'L1', 2: 'L2', 5: 'L5'},
            'R': {1: 'G1', 2: 'G2'},
            'E': {1: 'E1', 5: 'E5a', 6: 'E6', 7: 'E5b', 8: 'E5'},
            'C': {1: 'B1', 2: 'B2', 3: 'B3', 6: 'B2a', 7: 'B2b'}
        }
        return freq_names.get(constellation, {}).get(freq_int, f'F{freq_code}')
    
    def _calculate_satellite_position(self, epoch, prn, sp3_data, lat, lon, h):
        """计算卫星位置（包含地球自转修正）"""
        try:
            # SP3数据结构: orbits_by_time[epoch_datetime][satellite] = (x, y, z)
            # 找到最接近的历元
            if not sp3_data:
                return None
            
            closest_epoch = min(sp3_data.keys(), key=lambda x: abs((x - epoch).total_seconds()))
            
            # 检查该历元是否有该卫星的数据
            if prn not in sp3_data[closest_epoch]:
                return None
            
            sat_pos = sp3_data[closest_epoch][prn]
            
            # 计算信号传播时间
            receiver_pos = angles.llh2xyz(lat, lon, h)
            distance = np.linalg.norm(np.array(sat_pos) - np.array(receiver_pos))
            signal_travel_time = distance / self.c
            
            # 地球自转修正
            rotation_angle = -self.omega_earth * signal_travel_time
            x, y, z = sat_pos
            
            # 应用旋转矩阵
            x_new = x * np.cos(rotation_angle) - y * np.sin(rotation_angle)
            y_new = x * np.sin(rotation_angle) + y * np.cos(rotation_angle)
            z_new = z
            
            return [x_new, y_new, z_new]
            
        except Exception as e:
            logger.debug(f"计算卫星位置失败 {prn}: {e}")
            return None
    
    def _calculate_angles(self, sat_pos, lat, lon, h):
        """计算方位角和高度角"""
        try:
            receiver_pos = angles.llh2xyz(lat, lon, h)
            az, el = angles.calculate_azimuth_elevation(receiver_pos, sat_pos)
            return az, el
        except Exception as e:
            logger.debug(f"计算角度失败: {e}")
            return None, None
        
        if not self.get_user_confirmation("是否继续计算方位角和高度角？"):
            print("用户取消计算")
            return
        
        # 读取SP3精密轨道数据
        print(f"读取精密轨道文件 {self.sp3_file}...")
        try:
            orbits = sp3.read_sp3(self.sp3_file)
            print(f"SP3文件读取成功，包含 {len(orbits)} 个历元")
        except Exception as e:
            print(f"读取SP3文件失败: {e}")
            return
        
        # 准备数据列表
        data_list = []
        
        # 逐根天线处理
        for ant_id, file_path in rinex_files.items():
            print(f"处理天线{ant_id}的RINEX文件: {file_path}")
            try:
                obs_data = rinex.parse_rinex_obs(file_path)
                print(f"读取到 {len(obs_data)} 条观测数据")
                
                # 获取该天线的坐标
                rec_lat, rec_lon, rec_h = antenna_coords[ant_id]
                rec_ecef = coord_manager.llh_to_ecef(rec_lat, rec_lon, rec_h)
                
                # 遍历观测数据记录并计算几何角度
                processed_count = 0
                for (epoch_time, prn, frequency, snr_value) in obs_data:
                    try:
                        # 将epoch_time字符串转换为datetime以匹配SP3数据
                        obs_dt = datetime.strptime(epoch_time, "%Y-%m-%d %H:%M:%S.%f")
                    except Exception:
                        obs_dt = datetime.strptime(epoch_time, "%Y-%m-%d %H:%M:%S")
                    
                    # 查找SP3中对应时间的卫星坐标
                    if obs_dt in orbits and prn in orbits[obs_dt]:
                        sat_pos = orbits[obs_dt][prn]
                        
                        # 计算方位角和高度角
                        az, el = angles.ecef_to_enuAzEl(rec_lat, rec_lon, rec_ecef, sat_pos)
                        
                        # 添加到数据列表
                        data_list.append({
                            'time': epoch_time,
                            'PRN': prn,
                            'frequency': frequency,
                            'antenna': ant_id,
                            'elevation_deg': round(el, 3),
                            'azimuth_deg': round(az, 3),
                            'SNR': round(snr_value, 2)
                        })
                        processed_count += 1
                        
                        if processed_count % 100 == 0:
                            print(f"已处理 {processed_count} 条数据...")
                            
                    else:
                        # 跳过没有精密星历的卫星
                        continue
                        
                print(f"天线{ant_id}处理完成，成功计算 {processed_count} 条数据")
                
            except Exception as e:
                print(f"处理天线{ant_id}时出错: {e}")
                continue
        
        # 创建DataFrame并保存为Excel文件
        if data_list:
            print(f"\n总共处理了 {len(data_list)} 条数据")
            df = pd.DataFrame(data_list)
            output_file = "snr_elev_az_output.xlsx"
            df.to_excel(output_file, index=False, engine='openpyxl')
            print(f"结果已保存到: {output_file}")
        else:
            print("没有成功处理任何数据")
