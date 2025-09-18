# -*- coding:utf8 -*-

import os
import cv2
from tqdm import tqdm  # 添加进度条支持

def resize_images(input_dir, output_dir, target_size=(512, 512)):
    os.makedirs(output_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))]

    for filename in tqdm(image_files, desc="Resizing images", unit="img"):
        input_path = os.path.join(input_dir, filename)

        image = cv2.imread(input_path)
        if image is None:
            print(f"无法读取图片：{input_path}")
            continue

        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, resized)

# 示例用法
input_dir = '/home/lhl/data/data2/tree_dataset/z16_train_data/1024/modified_masks'
output_dir = '/home/lhl/data/data2/tree_dataset/z16_train_data/512/modified_masks'
target_size = (512, 512)

resize_images(input_dir, output_dir, target_size)
