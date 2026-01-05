# geometry/angles.py
import math

# WGS84椭球体参数
WGS84_A = 6378137.0           # 长半轴 (m)
WGS84_B = 6356752.314245      # 短半轴 (m)
WGS84_E2 = 0.00669438002290   # 第一偏心率平方

def llh2xyz(lat, lon, h):
    """将经纬度高程（LLH）转换为地心直角坐标（ECEF XYZ）"""
    phi = math.radians(lat)    # 纬度（弧度）
    lam = math.radians(lon)    # 经度（弧度）
    
    sin_phi = math.sin(phi)
    cos_phi = math.cos(phi)
    sin_lam = math.sin(lam)
    cos_lam = math.cos(lam)
    
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_phi * sin_phi)
    
    x = (N + h) * cos_phi * cos_lam
    y = (N + h) * cos_phi * sin_lam
    z = (N * (1 - WGS84_E2) + h) * sin_phi
    
    return [x, y, z]

def xyz2llh(x, y, z):
    """将地心直角坐标（ECEF XYZ）转换为经纬度高程（LLH）"""
    p = math.sqrt(x*x + y*y)
    lon = math.atan2(y, x)
    
    # 迭代计算纬度
    lat = math.atan2(z, p * (1 - WGS84_E2))
    for _ in range(5):  # 迭代5次
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
        lat = math.atan2(z + WGS84_E2 * N * sin_lat, p)
    
    sin_lat = math.sin(lat)
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
    h = p / math.cos(lat) - N
    
    return [math.degrees(lat), math.degrees(lon), h]

def calculate_azimuth_elevation(receiver_ecef, satellite_ecef):
    """根据ECEF坐标计算方位角和高度角"""
    # 获取接收机的LLH坐标
    lat, lon, h = xyz2llh(receiver_ecef[0], receiver_ecef[1], receiver_ecef[2])
    # 调用坐标转换函数
    return ecef_to_enuAzEl(lat, lon, receiver_ecef, satellite_ecef)

def ecef_to_enuAzEl(rec_lat, rec_lon, rec_ecef, sat_ecef):
    """将卫星ECEF坐标转换为本地ENU坐标，并计算方位角和高度角。"""
    # 将经纬度转换为弧度
    phi = math.radians(rec_lat)    # 纬度 φ
    lam = math.radians(rec_lon)    # 经度 λ

    # 计算接收机到卫星的向量差（Δx, Δy, Δz）
    dx = sat_ecef[0] - rec_ecef[0]
    dy = sat_ecef[1] - rec_ecef[1]
    dz = sat_ecef[2] - rec_ecef[2]

    # ECEF -> ENU坐标变换
    east  = -math.sin(lam) * dx + math.cos(lam) * dy
    north = -math.cos(lam) * math.sin(phi) * dx - math.sin(lam) * math.sin(phi) * dy + math.cos(phi) * dz
    up    =  math.cos(lam) * math.cos(phi) * dx + math.sin(lam) * math.cos(phi) * dy + math.sin(phi) * dz

    # 计算方位角和高度角（单位：度）
    azimuth = math.degrees(math.atan2(east, north))
    if azimuth < 0:
        azimuth += 360.0  # 将范围调整为 [0, 360)
    elevation = math.degrees(math.atan2(up, math.sqrt(east**2 + north**2)))

    return azimuth, elevation




