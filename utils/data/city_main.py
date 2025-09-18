# -*- coding:utf8 -*-
import os
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

'''
通过已有的居住区mask，过滤掉图像中居住区面积偏小的条目。(z16)
'''


# 配置参数
landcover_root = "/home1/syx/code/NationalData/data/LabelDataset/Landcover"
landcover_base = "ChinaOverlapping_Landcover4326png"
input_files = [
    "origin_6-9_z16_2013_2014.txt",
    "origin_6-9_z16_2015_2016.txt",
    "origin_6-9_z16_2017_2018.txt",
    "origin_6-9_z16_2019_2020.txt",
    "origin_6-9_z16_2021_2022.txt"
]
threshold = 0.2  # 城市区域像素比例阈值

def process_file(input_file):
    output_file = input_file.replace(".txt", "_city_main.txt")
    kept_count = 0
    removed_count = 0
    
    # 首先计算总行数用于进度条
    with open(input_file, 'r') as infile:
        total_lines = sum(1 for _ in infile)
    
    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        # 添加进度条
        for line in tqdm(infile, total=total_lines, desc=f"处理 {input_file}", unit="行"):
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) < 2:
                continue
                
            filename = parts[0]
            date = parts[1]
            
            # 解析文件名获取坐标和尺寸
            try:
                name_parts = filename.replace('.txt', '').split('_')
                x, y, size = name_parts[0], name_parts[1], name_parts[2]
                year_str = date.split('-')[0]
                
                # 年份判断：2013~2017 → 用 2018 的掩码
                year = int(year_str)
                if year < 2018:
                    year = 2018
                elif year > 2022:
                    print(f"\n[警告] 图像年份超出范围：{filename}")
                    removed_count += 1
                    continue
                    
                # 构建掩码路径
                city_mask_path = Path(landcover_root) / f"{landcover_base}_{year}" / size / x / f"{y}.png"
                
                if not city_mask_path.exists():
                    print(f"\n[不存在] {city_mask_path}")
                    removed_count += 1
                    continue
                    
                # 读取城市掩码
                city_mask = cv2.imread(str(city_mask_path), cv2.IMREAD_GRAYSCALE)
                if city_mask is None:
                    print(f"\n[格式错误或损坏] {city_mask_path}")
                    removed_count += 1
                    continue
                    
                # 只保留值为7的像素（城市区）
                city_mask = (city_mask == 7).astype(np.uint8)
                city_pixel_ratio = np.sum(city_mask) / (city_mask.shape[0] * city_mask.shape[1])
                
                if city_pixel_ratio >= threshold:
                    outfile.write(line + '\n')
                    kept_count += 1
                else:
                    removed_count += 1
                    print(f"\n[移除] 城市区域比例 {city_pixel_ratio:.2%} < {threshold:.0%}: {filename}")
                    
            except Exception as e:
                print(f"\n[错误] 处理 {filename} 时出错: {e}")
                removed_count += 1
                
    print(f"\n处理完成: {input_file}")
    print(f"保留条目: {kept_count}, 移除条目: {removed_count}")
    print(f"结果已保存到: {output_file}\n")

def main():
    print("开始处理城市区域过滤...")
    for input_file in input_files:
        if os.path.exists(input_file):
            process_file(input_file)
        else:
            print(f"[错误] 文件不存在: {input_file}")
    print("所有文件处理完成！")

if __name__ == "__main__":
    main()

'''
import os
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm

# 设置路径
mask_folder = "/home/lhl/segmentation/data/z16_train_data/city/masks"
output_over_70 = "/home/lhl/segmentation/data/z16_train_data/city/masks_tree_over"      # 树木比例 >70%
output_10_to_70 = "/home/lhl/segmentation/data/z16_train_data/city/masks_tree_middle"     # 树木比例 10%-70%
output_under_10 = "/home/lhl/segmentation/data/z16_train_data/city/masks_tree_under"    # 树木比例 <10%

# 创建目标文件夹
os.makedirs(output_over_70, exist_ok=True)
os.makedirs(output_10_to_70, exist_ok=True)
os.makedirs(output_under_10, exist_ok=True)

# 定义阈值
high_threshold = 0.50  # 70%
low_threshold = 0.01  # 10%

# 获取所有 .png 文件名
mask_files = [f for f in os.listdir(mask_folder) if f.endswith(".png")]

# tqdm 添加进度条
for filename in tqdm(mask_files, desc="分类中"):
    filepath = os.path.join(mask_folder, filename)

    # 打开图像并转换为 numpy 数组
    mask = np.array(Image.open(filepath))

    # 计算树木像素比例（树木为255）
    total_pixels = mask.size
    tree_pixels = np.sum(mask == 255)
    tree_ratio = tree_pixels / total_pixels

    # 分类保存
    if tree_ratio > high_threshold:
        shutil.copy(filepath, os.path.join(output_over_70, filename))
    elif tree_ratio >= low_threshold:
        shutil.copy(filepath, os.path.join(output_10_to_70, filename))
    else:
        shutil.copy(filepath, os.path.join(output_under_10, filename))

print("分类完成")
'''