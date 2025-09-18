# -*- coding:utf8 -*-

import os
from PIL import Image
from tqdm import tqdm  # 进度条

# 输入输出路径（替换为你的路径）
input_folder = '/home/lhl/segmentation/data/z18_train_data/city/masked_images'
output_folder = '/home/lhl/segmentation/data/z18_train_data/city/images_256'
crop_size = 256

# 创建输出目录
os.makedirs(output_folder, exist_ok=True)

# 获取所有 PNG 图像
image_files = [f for f in os.listdir(input_folder) if f.endswith('.png')]

# 遍历所有图像，使用 tqdm 显示进度
for filename in tqdm(image_files, desc="正在切割图像"):
    img_path = os.path.join(input_folder, filename)
    img = Image.open(img_path)
    basename = os.path.splitext(filename)[0]

    # 检查尺寸
    width, height = img.size
    if width != 1024 or height != 1024:
        print(f"跳过图像 {filename}，尺寸为 {width}x{height}，不是 1024x1024。")
        continue

    # 切割图像
    for i in range(0, height, crop_size):
        for j in range(0, width, crop_size):
            crop = img.crop((j, i, j + crop_size, i + crop_size))
            crop_filename = f"{basename}_{j}_{i}.png"
            crop.save(os.path.join(output_folder, crop_filename))

print("图像切割完成")
