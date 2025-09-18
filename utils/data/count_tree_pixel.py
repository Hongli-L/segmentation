import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def parse_filename(filename):
    """解析文件名获取 x, y, z, year 和 offset"""
    parts = filename.replace('.png', '').split('_')
    x, y, z = parts[0], parts[1], parts[2]
    date_str = parts[3]  # 格式如 2022-07-25
    # offset_x, offset_y = int(parts[-2]), int(parts[-1])
    offset_x, offset_y = 0, 0
    year = int(date_str.split('-')[0])
    year_folder = year if year >= 2018 else 2018  # 2013-2017 映射到 2018
    return x, y, z, year_folder, offset_x, offset_y

# def load_city_mask(landcover_root, x, y, z, year):
#     path = Path(landcover_root) / str(year) / str(z) / str(x) / f"{y}.png"
#     if not path.exists():
#         print(f"[警告] 城市掩码未找到：{path}")
#         return None
#     return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
def load_city_mask(landcover_root, x, y, z, year, landcover_base="ChinaOverlapping_Landcover4326png"):
    # try:
    #     # Year handling logic
    #     year = int(year_str)
    #     if year < 2018:
    #         year = 2018
    #     elif year > 2022:
    #         print(f"[警告] 图像年份超出范围：{year}")
    #         return None
    # except Exception as e:
    #     print(f"[错误] 提取年份失败：{year_str} - {e}")
    #     return None
    
    # Build path according to new structure
    path = Path(landcover_root) / f"{landcover_base}_{year}" / str(z) / str(x) / f"{y}.png"
    
    if not path.exists():
        # print(f"[警告] 城市掩码未找到：{path}")
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

def analyze_masks(mask_dir, landcover_root=None):
    mask_dir = Path(mask_dir)
    mask_files = list(mask_dir.glob("*.png"))

    total_tree_pixels = 0
    total_pixels = 0
    total_images = 0
    skipped_images = 0  # 仅在使用landcover时统计跳过的图像

    for mask_file in tqdm(mask_files, desc="Processing"):
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"[跳过] 无法读取掩码：{mask_file}")
            continue

        mask = (mask == 255).astype(np.uint8)  # 树木像素设为1，其它为0

        if landcover_root:
            # 提取坐标和偏移
            x, y, z, year, offset_x, offset_y = parse_filename(mask_file.name)
            city_mask = load_city_mask(landcover_root, x, y, z, year)
            if city_mask is None:
                continue
            # resize 并裁剪
            city_mask_resized = cv2.resize(city_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
            h, w = mask.shape
            # city_crop = city_mask_resized[offset_y:offset_y+h, offset_x:offset_x+w]
            # city_mask_bin = (city_crop == 7).astype(np.uint8)
            city_mask_bin = (city_mask_resized == 7).astype(np.uint8)
            mask = mask * city_mask_bin  # 仅统计城市区域内的树木
            total_pixels += city_mask_bin.sum()
            total_images += 1  # 只有成功加载城市掩码的图像才计数
        else:
            total_pixels += mask.size
            total_images += 1  # 所有图像都计数

        total_tree_pixels += mask.sum()

    if total_pixels == 0:
        print("⚠️ 无可统计区域")
        return

    ratio = total_tree_pixels / total_pixels
    print("\n======== 统计结果 ========")
    print(f"总图像数量：{total_images}")
    if landcover_root and skipped_images > 0:
        print(f"跳过图像数量（无城市掩码）：{skipped_images}")
    # print("\n======== 统计结果 ========")
    print(f"树木像素总数：{total_tree_pixels}")
    print(f"总像素数：{total_pixels}")
    print(f"树木占比：{ratio * 100:.2f}%")

# 示例用法
if __name__ == "__main__":
    # 修改以下路径为你实际使用的路径
    mask_dir = "/home5/lhl/segmentation/output/predict_z16_256_25000_upernet_timm-efficientnet-b7_e100"
    landcover_root = "/home1/syx/code/NationalData/data/LabelDataset/Landcover/"

    # 功能1：不加城市区域过滤
    print("1：全图统计")
    analyze_masks(mask_dir)

    # 功能2：加上城市 landcover 掩码过滤
    print("\n2：仅城市区域统计")
    analyze_masks(mask_dir, landcover_root=landcover_root)
