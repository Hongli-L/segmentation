# -*- coding:utf8 -*-
import os
import shutil
import random

# 设置输入文件夹路径列表
input_dirs = [
    'segmentation/data/13_22_supplementary_data/all/13_14_normal',
    'segmentation/data/13_22_supplementary_data/all/15_16_normal',
    'segmentation/data/13_22_supplementary_data/all/17_18_normal',
    'segmentation/data/13_22_supplementary_data/all/19_20_normal',
    'segmentation/data/13_22_supplementary_data/all/21_22_normal'
]

# 每个文件夹要提取的图像数量
num_images_per_folder = [10, 20, 15, 5, 8]  # 可按需修改

# 输出文件夹
output_dir = 'segmentation/data/13_22_supplementary_data/13_22_new_data'
os.makedirs(output_dir, exist_ok=True)

# 支持的图像后缀
valid_exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}

# 遍历每个文件夹，提取图像并复制
for folder, num in zip(input_dirs, num_images_per_folder):
    all_images = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in valid_exts]
    if len(all_images) < num:
        raise ValueError(f"文件夹 {folder} 中图像数量不足（只有 {len(all_images)} 张）")

    selected_images = random.sample(all_images, num)

    for img_name in selected_images:
        src_path = os.path.join(folder, img_name)
        # 为避免同名图像被覆盖，可在文件名前加上原文件夹名
        prefix = os.path.basename(folder)
        dst_name = f"{prefix}_{img_name}"
        dst_path = os.path.join(output_dir, dst_name)
        shutil.copy(src_path, dst_path)

print(f"完成：图像已保存至 {output_dir}")







'''
import os
from collections import OrderedDict

# 配置参数 - 每个文件及其对应的精确提取数量
file_quotas = {
    "all_6-9_z16_2013_2014_city_main.txt": 800,  # 必须从该文件提取800条
    "all_6-9_z16_2015_2016_city_main.txt": 1000, # 必须从该文件提取1000条
    "all_6-9_z16_2017_2018_city_main.txt": 1200, # 必须从该文件提取1200条
    "all_6-9_z16_2019_2020_city_main.txt": 1500, # 必须从该文件提取1500条
    "all_6-9_z16_2021_2022_city_main.txt": 500   # 必须从该文件提取500条
}
output_file = "strict_quota_selected_entries.txt"

def select_entries_with_strict_quota():
    selected_entries = OrderedDict()
    file_stats = {f: 0 for f in file_quotas}  # 记录每个文件实际提取数量
    
    # 第一轮：优先满足每个文件的配额
    for input_file, quota in file_quotas.items():
        if not os.path.exists(input_file):
            print(f"[错误] 文件不存在: {input_file}")
            continue
        
        print(f"正在处理文件: {input_file} (严格配额: {quota}条)")
        current_count = 0
        
        with open(input_file, 'r') as f:
            for line in f:
                if current_count >= quota:
                    break
                
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('\t')
                if len(parts) < 1:
                    continue
                
                filename = parts[0]
                
                if filename not in selected_entries:
                    selected_entries[filename] = line
                    current_count += 1
                    file_stats[input_file] += 1
        
        if current_count < quota:
            print(f"[警告] 文件 {input_file} 只有 {current_count} 条可用，不足要求的 {quota} 条")
    
    # 检查是否所有配额都满足
    all_met = all(v >= file_quotas[k] for k, v in file_stats.items())
    
    if not all_met:
        print("\n[重要警告] 部分文件未能满足配额要求！")
        for f, quota in file_quotas.items():
            actual = file_stats[f]
            if actual < quota:
                print(f"  {f}: 需要 {quota} 条，实际只找到 {actual} 条")
    
    # 写入输出文件
    with open(output_file, 'w') as f:
        for entry in selected_entries.values():
            f.write(entry + '\n')
    
    # 最终统计
    print("\n最终统计结果:")
    total = 0
    for f, quota in file_quotas.items():
        actual = file_stats[f]
        total += actual
        print(f"  {os.path.basename(f)}: 配额 {quota} 条 → 实际提取 {actual} 条")
    
    print(f"\n总共提取 {total} 条不重复条目")
    print(f"结果已保存到: {output_file}")

if __name__ == "__main__":
    select_entries_with_strict_quota()
'''