# -*- coding:utf8 -*-

import os
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path

# ==== 路径配置（根据实际路径修改）====
image_dir = "/home/lhl/segmentation/data/13_22_data/z16/images"                     # 原图目录
gt_mask_dir = "/home/lhl/segmentation/data/13_22_data/z16/masks"                    # 原始GT掩码目录（0/1）
city_mask_dir_2021 = Path("/home/lhl/segmentation/filter_task/ChinaOverlapping_Landcover4326png_2021")
city_mask_dir_2022 = Path("/home/lhl/segmentation/filter_task/ChinaOverlapping_Landcover4326png_2022")

output_gt_dir = "/home/lhl/segmentation/data/z16_train_data/city/masks"                     # 输出：城市区域过滤后的GT掩码
output_vis_dir = "/home/lhl/segmentation/data/z16_train_data/city/test_vis_city_overlay"             # 输出：城市掩码叠加的图像（灰度化背景）
output_image_dir = "/home/lhl/segmentation/data/z16_train_data/city/masked_images" # 输出：城市区域过滤后的图像
os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_gt_dir, exist_ok=True)
os.makedirs(output_vis_dir, exist_ok=True)

# ==== 主处理流程 ====
file_list = [f for f in os.listdir(gt_mask_dir) if f.endswith(".png")]

for filename in tqdm(file_list, desc="处理中"):

    # ==== 提取城市掩码对应的文件名 ====
    parts = filename.split("_")
    if len(parts) < 4:
        print(f"[跳过] 文件名格式错误：{filename}")
        continue

    prefix = "_".join(parts[:3])  # 例如：38184_53882_16
    date_part = parts[3]          # 例如：2021-07-22
    year = date_part.split("-")[0]

    if year == "2021":
        city_mask_path = city_mask_dir_2021 / f"{prefix}.png"
    elif year == "2022":
        city_mask_path = city_mask_dir_2022 / f"{prefix}.png"
    else:
        print(f"[跳过] 无法识别年份：{filename}")
        continue

    # ==== 构造图像路径 ====
    image_path = os.path.join(image_dir, filename)
    gt_path = os.path.join(gt_mask_dir, filename)

    # ==== 读取图像 ====
    image = cv2.imread(image_path)
    gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    city_mask = cv2.imread(str(city_mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or gt_mask is None or city_mask is None:
        print(f"[跳过] 图像读取失败：{filename}")
        continue

    # ==== resize 城市掩码 ====
    target_size = (image.shape[1], image.shape[0])  # (width, height)
    city_mask_resized = cv2.resize(city_mask, target_size, interpolation=cv2.INTER_NEAREST)

    # ==== 保留城市区域内的 GT ====
    city_area = (city_mask_resized == 7).astype(np.uint8)
    gt_tree = (gt_mask == 255).astype(np.uint8)
    filtered_gt = (gt_tree * city_area).astype(np.uint8)
    cv2.imwrite(os.path.join(output_gt_dir, filename), filtered_gt * 255)

    # # ==== 原图置灰（非城市区域） ====
    # vis_image = image.copy()
    # vis_image[city_area == 0] = [128, 128, 128]
    # # 城市树区域叠加绿色（BGR: [0, 255, 0]）
    # vis_image[filtered_gt == 1] = [0, 255, 0]
    # cv2.imwrite(os.path.join(output_vis_dir, filename), vis_image)

    # ==== 原图保留城市区域，非城市区域清零 ====
    masked_image = image.copy()
    masked_image[city_area == 0] = [0, 0, 0]  # 非城市区域像素清除（设为黑色）
    cv2.imwrite(os.path.join(output_image_dir, filename), masked_image)


    # ==== 城市树区域叠加绿色（BGR: [0, 255, 0]） ====
    vis_image = masked_image.copy()
    vis_image[filtered_gt == 1] = [0, 255, 0]  # 将城市区域内的树标为绿色

    # 保存处理后的 GT 和 可视化图
    # cv2.imwrite(os.path.join(output_gt_dir, filename), filtered_gt * 255)
    cv2.imwrite(os.path.join(output_vis_dir, filename), vis_image)


print("全部处理完成！")
