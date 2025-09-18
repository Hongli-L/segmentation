# -*- coding:utf8 -*-

import os
'''
对于每个年份的条目，分别与所有已存在的图像比对，排除地点重复的位置。(z16)
'''

# 原始txt文件路径
txt_path = "/home5/lhl/segmentation/text/all_6-9_zoom16_2021_2022.txt"  # 替换为你的实际路径
# 要搜索的目标文件夹
search_dir = "/home5/lhl/segmentation/data/13_22_data/z16/city_masks"

# 读取原始内容
with open(txt_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# 记录需要保留的行
retained_lines = []

for line in lines:
    # 提取 key，如 "39031_52432_16"
    parts = line.strip().split("\t")
    if not parts or len(parts) < 1:
        continue
    key = parts[0].replace(".txt", "")  # 去掉 .txt 后缀

    # 在目录中查找是否有以 key 开头的文件
    found = False
    for fname in os.listdir(search_dir):
        if fname.startswith(key + "_") and fname.endswith(".png"):
            found = True
            print(f"已找到并准备删除该行：{key}")
            break

    # 如果没找到，就保留
    if not found:
        retained_lines.append(line)

# 覆盖写回原始文件
with open(txt_path, "w", encoding="utf-8") as f:
    f.writelines(retained_lines)

print("处理完成。")
