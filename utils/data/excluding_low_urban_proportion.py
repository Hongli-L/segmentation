# -*- coding:utf8 -*-
import os
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

'''
读取指定文件夹中的所有文件名，根据文件名查找对应的城市区域mask，计算城市区域比例，并将符合条件的文件名保存到输出文件中
'''

# 配置参数
input_folder = "/home5/lhl/segmentation/data/13_22_data/z16/masks"  # 替换为你的文件目录路径
output_file = "/home5/lhl/segmentation/text/13_22_city_main_files_60per.txt"      # 符合条件的文件名将保存在这里
landcover_root = "/home1/syx/code/NationalData/data/LabelDataset/Landcover"
landcover_base = "ChinaOverlapping_Landcover4326png"
threshold = 0.6  # 城市区域像素比例阈值

def check_city_mask_ratio(filename):
    """检查城市区域比例是否达到阈值"""
    try:
        # 解析文件名格式：x_y_size_date.png
        name_parts = os.path.splitext(filename)[0].split('_')
        if len(name_parts) < 4:
            print(f"\n[格式错误] 无法解析文件名: {filename}")
            return False
        
        x, y, size, date = name_parts[0], name_parts[1], name_parts[2], name_parts[3]
        
        # 从日期中提取年份
        try:
            year = int(date.split('-')[0])
        except:
            print(f"\n[日期解析错误] 文件名: {filename}")
            return False
        
        # 年份判断：2013~2017 → 用2018的掩码
        if year < 2018:
            year = 2018
        elif year > 2022:
            print(f"\n[警告] 图像年份超出范围：{filename}")
            return False
        
        # 构建掩码路径
        city_mask_path = Path(landcover_root) / f"{landcover_base}_{year}" / size / x / f"{y}.png"
        
        if not city_mask_path.exists():
            print(f"\n[不存在] {city_mask_path}")
            return False
            
        # 读取城市掩码
        city_mask = cv2.imread(str(city_mask_path), cv2.IMREAD_GRAYSCALE)
        if city_mask is None:
            print(f"\n[格式错误或损坏] {city_mask_path}")
            return False
            
        # 计算城市区域比例（值为7的像素）
        city_mask = (city_mask == 7).astype(np.uint8)
        city_pixel_ratio = np.sum(city_mask) / (city_mask.shape[0] * city_mask.shape[1])
        
        # print(f"文件 {filename} 城市区域比例: {city_pixel_ratio:.2%}")
        return city_pixel_ratio >= threshold
        
    except Exception as e:
        print(f"\n[错误] 处理 {filename} 时出错: {e}")
        return False

def process_folder():
    valid_files = []
    
    # 获取所有PNG文件列表
    png_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.png')]
    total_files = len(png_files)
    
    if total_files == 0:
        print("未找到任何PNG文件！")
        return
    
    print(f"共发现 {total_files} 个PNG文件需要处理...")
    
    # 使用tqdm添加进度条
    for filename in tqdm(png_files, desc="处理进度", unit="文件"):
        if check_city_mask_ratio(filename):
            valid_files.append(filename)
    
    # 将结果写入文件
    with open(output_file, 'w') as f:
        for filename in valid_files:
            f.write(filename + '\n')
    
    print(f"\n处理完成！共检查 {total_files} 个PNG文件")
    print(f"找到 {len(valid_files)} 个城市区域比例≥{threshold:.0%}的文件")
    print(f"结果已保存到: {output_file}")

if __name__ == "__main__":
    print("开始扫描文件夹并检查城市区域比例...")
    process_folder()