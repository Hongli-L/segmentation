import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

'''
将 images 和预测出来的结果，并排在一起展示，便于比较预测效果。
其中 images 的读取支持两种方式：
1、根据 mask 文件名，直接从指定图像文件夹中读取。
2、根据 txt 文件中的相对路径 + 路径前缀拼接得到 image 路径后读取。
'''

def overlay_mask_on_image(image, mask, color=(0, 255, 0), alpha=0.5):
    """
    在原始图像上叠加掩码
    :param image: 原始图像 (HWC, uint8)
    :param mask: 掩码图 (HW, uint8)，值为 0 或 255/1
    :param color: 叠加颜色
    :param alpha: 透明度
    :return: 叠加后的图像
    """
    overlay = image.copy()
    if mask.max() == 1:
        mask = mask * 255
    mask_colored = np.zeros_like(image)
    mask_colored[mask > 0] = color
    cv2.addWeighted(mask_colored, alpha, overlay, 1 - alpha, 0, overlay)
    return overlay

def visualize_overlay_pairs(images_dir, masks_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    image_files = sorted(os.listdir(masks_dir))

    for img_name in tqdm(image_files, desc="Processing"):
        img_path = os.path.join(images_dir, img_name)
        mask_path = os.path.join(masks_dir, img_name)

        if not os.path.exists(mask_path):
            print(f"[跳过] 没找到对应掩码：{mask_path}")
            continue

        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"[跳过] 无法读取图像或掩码：{img_name}")
            continue

        # Resize mask to match image size
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        overlay_img = overlay_mask_on_image(image, mask, color=(0, 255, 0), alpha=0.5)

        # 拼接：左边原图，右边叠加图
        combined = np.hstack([image, overlay_img])

        # 保存
        save_path = os.path.join(output_dir, f"{img_name}")
        cv2.imwrite(save_path, combined)

    print(f"\n处理完成，拼接图已保存至：{output_dir}")


def visualize_overlay_pairs_from_txt(images_prefix, txt_file, masks_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # 从 txt 中读取相对路径
    with open(txt_file, 'r') as f:
        image_rel_paths = [line.strip() for line in f if line.strip()]

    for rel_path in tqdm(image_rel_paths, desc="Processing"):
        img_path = os.path.join(images_prefix, rel_path)  # 绝对路径
        img_name = os.path.basename(rel_path)  # 用文件名匹配 mask
        
        # 将.tif替换为.png来查找掩码文件
        mask_name = os.path.splitext(img_name)[0] + ".png"
        mask_path = os.path.join(masks_dir, mask_name)

        if not os.path.exists(img_path):
            print(f"[跳过] 找不到原图：{img_path}")
            continue
        if not os.path.exists(mask_path):
            print(f"[跳过] 没找到对应掩码：{mask_path}")
            continue

        # 读取.tif图像 - 使用cv2.IMREAD_UNCHANGED保留原始通道
        image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        
        # 如果图像是16位或其他格式，转换为8位
        if image.dtype != np.uint8:
            # 归一化到0-255范围
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            image = image.astype(np.uint8)
        
        # 如果图像是单通道，转换为3通道
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        # 如果图像是4通道(如RGBA)，转换为3通道
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"[跳过] 无法读取图像或掩码：{img_name}")
            continue

        # 调整 mask 尺寸以匹配原图
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        overlay_img = overlay_mask_on_image(image, mask, color=(0, 255, 0), alpha=0.5)

        # 拼接：左边原图，右边叠加图
        combined = np.hstack([image, overlay_img])

        # 确保输出文件名也是.png
        output_name = os.path.splitext(img_name)[0] + ".png"
        save_path = os.path.join(output_dir, output_name)
        cv2.imwrite(save_path, combined)

    print(f"\n处理完成，拼接图已保存至：{output_dir}")


# ==== 示例调用 ====
if __name__ == "__main__":
    #images_prefix = "/home1/syx/code/NationalData/data/China_GoogleImages"  # 路径前缀
    images_prefix = "/home1/syx/code/NationalData/pred_results/images"  # 路径前缀
    txt_file = "/home/lhl/lhl5/segmentation/text/predict_files/sh_wh_image_list_z18.txt"  # 你的 txt 路径
    #images_dir = "/home/lhl/lhl5/segmentation/data/ai_earth_z16/images"     # ← 替换为你的原图文件夹

    masks_dir = "/home/lhl/lhl5/segmentation/output/predict_z18_ai_earth_5000_segformer_mit_b3_e100_sh_wh"       # ← 替换为你的掩码文件夹
    output_dir = "/home/lhl/lhl5/segmentation/output/predict_z18_ai_earth_5000_segformer_mit_b3_e100_sh_wh_combined_show"   # 输出目录

    #visualize_overlay_pairs(images_dir, masks_dir, output_dir)
    visualize_overlay_pairs_from_txt(images_prefix, txt_file, masks_dir, output_dir)
