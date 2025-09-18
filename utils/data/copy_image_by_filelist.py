# -*- coding:utf8 -*-
import os
import shutil
from pathlib import Path
from tqdm import tqdm

'''
根据文件列表将文件从源文件夹复制到目标文件夹，复制内容为 13-22 中城市比例大于 20% 的
'''

# 配置参数
source_folder = "/home5/lhl/segmentation/data/13_22_data/z16/masks"  # 源文件夹路径
target_folder = "/home5/lhl/segmentation/data/13_22_data/z16/city_main60/masks"  # 目标文件夹路径
file_list_path = "/home5/lhl/segmentation/text/13_22_city_main_files_60per.txt"  # 文件列表路径

def copy_files_from_list():
    # 确保目标文件夹存在
    Path(target_folder).mkdir(parents=True, exist_ok=True)
    
    # 读取文件列表
    try:
        with open(file_list_path, 'r') as f:
            file_list = [line.strip() for line in f.readlines() if line.strip()]
    except FileNotFoundError:
        print(f"\n[错误] 文件列表不存在: {file_list_path}")
        return
    
    total_files = len(file_list)
    if total_files == 0:
        print("\n文件列表为空！")
        return
    
    print(f"\n准备从 {source_folder} 复制 {total_files} 个文件到 {target_folder}")
    
    # 使用tqdm添加进度条
    copied_count = 0
    for filename in tqdm(file_list, desc="复制进度", unit="文件"):
        src_path = os.path.join(source_folder, filename)
        dst_path = os.path.join(target_folder, filename)
        
        try:
            # 复制文件
            shutil.copy2(src_path, dst_path)
            copied_count += 1
        except FileNotFoundError:
            print(f"\n[警告] 源文件不存在: {filename}")
        except Exception as e:
            print(f"\n[错误] 复制 {filename} 时出错: {e}")
    
    print(f"\n复制完成！成功复制 {copied_count}/{total_files} 个文件")
    print(f"文件已保存到: {target_folder}")

if __name__ == "__main__":
    print("开始文件复制操作...")
    copy_files_from_list()