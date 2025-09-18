import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
#from config import Config
from dataset import Tree_Dataset
from model import TreeSegmentationModel
import pytorch_lightning as pl
from sklearn.metrics import f1_score, jaccard_score
import argparse
from torch.optim import Adam
from torch.optim import lr_scheduler
import albumentations as A
from pathlib import Path



def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Test a trained model on a dataset.')
    parser.add_argument('--weights', type=str, required=True, help='Path to the model checkpoint.')
    parser.add_argument('--save_dir', type=str, default='results', help='Directory to save predictions.')
    parser.add_argument('--data_dir', type=str, default=None, help='Path to the dataset directory.')
    parser.add_argument('--test_split_file', type=str, default=None, help='Path to the test split file.')
    parser.add_argument('--model_arch', type=str, default="unet", help='model_arch')
    parser.add_argument('--encoder_name', type=str, default="resnet18", help='encoder_name')
    parser.add_argument('--gpus', type=str, default='0', help='使用的GPU编号，例如："0" 或 "0,1"')
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    return parser.parse_args()


class Config:
    def __init__(self):

        # 训练数据增强
        self.train_transform = A.Compose([
            A.RandomCrop(256, 256),  # 随机裁剪
            A.HorizontalFlip(p=0.5),  # 水平翻转
            A.VerticalFlip(p=0.5),  # 垂直翻转
            A.RandomRotate90(p=0.5),  # 随机旋转90度
            # A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),  # 归一化
        ])

        # 测试数据增强（仅归一化）
        self.test_transform = A.Compose([
            # A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),  # 归一化
        ])        

        # 模型参数
        self.encoder_weights = "imagenet"
        self.in_channels = 3
        self.classes = 1
        self.activation = None

        # 训练参数
        self.lr = 2e-4
        self.batch_size = 64
        self.num_workers = 4
        # self.max_epochs = 150
        self.gpus = [2]

        # 优化器和学习率调度器
        self.optimizer = Adam
        self.scheduler = lr_scheduler.CosineAnnealingLR
        self.scheduler_params = {"T_max": 10, "eta_min": 1e-5}

        # 日志和模型保存
        self.log_dir = "lightning_logs"
        self.log_name = "tree_segmentation"
        self.weights_path = "checkpoints"
        self.weights_name = "UNet18_potsdam_10%_150e"
        self.save_top_k = 1  # 保存最好的模型
        self.monitor = "val_loss"  # 监控的指标
        self.monitor_mode = "min"  # 最小化监控指标



# 定义设备
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args = parse_args()
gpu_id = int(args.gpus.split(',')[0])
device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")



def denormalize(image_tensor):
    """使用模型内部的mean/std反归一化（输入为CHW的tensor）"""
    mean = torch.tensor([0.485, 0.456, 0.406]).to(image_tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).to(image_tensor.device)
    image = image_tensor * std + mean  # 自动广播
    return image.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # 1CHW → HWC


def overlay_mask_on_image(image, mask, color=(0, 255, 0), alpha=0.5):
    """将二值掩码叠加到原图上，支持 BGR 彩色，mask 为 0/1"""
    overlay = image.copy()
    color_mask = np.zeros_like(overlay)
    color_mask[mask == 1] = color
    return cv2.addWeighted(overlay, 1 - alpha, color_mask, alpha, 0)




def save_predictions(model, dataloader, save_dir):
    total_images = 0               # 总图像数
    read_fail_count = 0     # cv2.imread 读取失败（返回 None）
    file_not_exist_count = 0  # 掩码文件路径不存在
    # landcover 根目录
    landcover_root = "/home1/syx/code/NationalData/data/LabelDataset/Landcover"
    landcover_base = "ChinaOverlapping_Landcover4326png"
    # 城市掩码根目录
    # city_mask_dir_2021 = Path("/home/lhl/segmentation/filter_task/ChinaOverlapping_Landcover4326png_2021")
    # city_mask_dir_2022 = Path("/home/lhl/segmentation/filter_task/ChinaOverlapping_Landcover4326png_2022")
    low_iou_dir = Path(save_dir) / "low_iou"
    low_iou_dir.mkdir(exist_ok=True, parents=True)


    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    total_correct = 0
    total_pixels = 0
    all_f1_scores = []
    all_iou_scores = []

    # 定义背景颜色（灰色，非白色非黑色）
    background_color = (128, 128, 128)  # RGB 灰色
    spacing = 10  # 图片之间的间隔
    full_size = 1024  # 原始城市掩码参考尺寸
    
    for i, batch in enumerate(dataloader):
        images = batch["image"].to(device)  # 将输入数据移动到 GPU
        masks = batch["mask"].to(device)    # 将掩码数据移动到 GPU
        names = batch["name"]
        
        with torch.no_grad():
            model_output = model(images)
            pred_masks = (torch.sigmoid(model_output) > 0.5).float()  # 使用 Sigmoid 进行二值化
        
        # 计算指标
        for j in range(images.shape[0]):
            total_images += 1  # 每处理一张图像就 +1
            true_mask = masks[j].squeeze().cpu().numpy().astype(np.uint8)
            pred_mask = pred_masks[j].squeeze().cpu().numpy().astype(np.uint8)
            filename = names[j]
            # name_parts = filename.split("_")
            name_parts = filename.replace('.png', '').split("_")
            x, y, size, date_part = name_parts[0], name_parts[1], name_parts[2], name_parts[3]
            year_str = date_part.split('-')[0]
            
            # 年份判断：2013~2017 → 用 2018 的掩码
            try:
                year = int(year_str)
                if year < 2018:
                    year = 2018
                elif year > 2022:
                    print(f"[警告] 图像年份超出范围：{filename}")
                    continue
            except Exception as e:
                print(f"[错误] 提取年份失败：{filename} - {e}")
                continue
            # 构建路径：<landcover_root>/ChinaOverlapping_Landcover4326png_<year>/<size>/<x>/<y>.png
            city_mask_path = os.path.join(
                landcover_root,
                f"{landcover_base}_{year}",
                size,
                x,
                f"{y}.png"
            )
            city_mask_path = Path(landcover_root) / f"{landcover_base}_{year}" / size / x / f"{y}.png"
            if not city_mask_path.exists():
                print(f"[不存在] {city_mask_path}")
                file_not_exist_count += 1
                continue
            else:
                city_mask = cv2.imread(str(city_mask_path), cv2.IMREAD_GRAYSCALE)
                if city_mask is None:
                    print(f"[格式错误或损坏] {city_mask_path}")
                    read_fail_count += 1
                    continue
            # if len(parts) < 7:
            #     print(f"[警告] 文件名格式错误：{filename}")
            #     continue

            # city_mask_name = '_'.join(parts[:3]) + '.png'  # 如 36813_53374_16.png
            # year_str = parts[3]
            offset_x = int(name_parts[-2])
            offset_y = int(name_parts[-1])

            # 动态 resize 到 1024x1024（预测 patch 对应大小）
            city_mask_resized = cv2.resize(city_mask, (full_size, full_size), interpolation=cv2.INTER_NEAREST)

            # 从 resize 后的城市掩码中裁剪出对应 patch 区域
            patch_h, patch_w = true_mask.shape
            city_crop = city_mask_resized[offset_y:offset_y + patch_h, offset_x:offset_x + patch_w]

            # 只保留城市像素（7）
            city_crop_mask = (city_crop == 7).astype(np.uint8)

            # 如果城市区域为 0，说明该 patch 中没有城市区域，跳过评估
            if np.sum(city_crop_mask) == 0:
                # print(f"[跳过] 无城市区域：{names[j]}")
                continue

            # 应用城市掩码，仅在城市区域评估
            true_mask = true_mask * city_crop_mask
            # 如果裁剪后的城市区域中，没有任何树（全为背景）
            if np.sum(true_mask) == 0:
                # print(f"[跳过] 城市区域中无树，跳过该图像：{names[j]}")
                continue

            pred_mask = pred_mask * city_crop_mask
            

            # 计算 Overall Accuracy (OA)
            total_correct += (true_mask == pred_mask).sum()
            total_pixels += true_mask.size
            
            # 计算 F1-score 和 IoU
            f1 = f1_score(true_mask.flatten(), pred_mask.flatten(), average='binary', zero_division=0)
            iou = jaccard_score(true_mask.flatten(), pred_mask.flatten(), average='binary', zero_division=0)
            all_f1_scores.append(f1)
            all_iou_scores.append(iou)
            
            # 反归一化图像
            image = images[j].permute(1, 2, 0).cpu().numpy()  # CHW to HWC

            # # 把 image 也裁剪，只保留城市区域
            masked_image = image.copy()
            masked_image[city_crop_mask == 0] = [128, 128, 128]  # 非城市区域设为灰色或黑色

            # 转换颜色通道顺序
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


            # # 保存图像、真实掩码和预测掩码
            # cv2.imwrite(os.path.join(save_dir, f"image_{i}_{j}.png"), image)
            # cv2.imwrite(os.path.join(save_dir, f"mask_{i}_{j}.png"), true_mask * 255)
            # cv2.imwrite(os.path.join(save_dir, f"pred_mask_{i}_{j}.png"), pred_mask * 255)

            # # 将掩码转换为彩色图像以便于可视化
            # true_mask_colored = cv2.cvtColor(true_mask * 255, cv2.COLOR_GRAY2BGR)
            # pred_mask_colored = cv2.cvtColor(pred_mask * 255, cv2.COLOR_GRAY2BGR)
            # GT叠加为绿色，Pred叠加为红色
            true_mask_colored = overlay_mask_on_image(masked_image, true_mask, color=(0, 255, 0), alpha=0.5)
            pred_mask_colored = overlay_mask_on_image(masked_image, pred_mask, color=(0, 0, 255), alpha=0.5)

            
            # 获取每张图片的高度和宽度
            h, w = image.shape[:2]
            
            # 创建背景画布（宽度为三张图片宽度 + 两个间隔，高度为图片高度）
            canvas_width = w * 3 + spacing * 2
            canvas_height = h
            canvas = np.full((canvas_height, canvas_width, 3), background_color, dtype=np.uint8)
            
            # 将三张图片按间隔放置在画布上
            canvas[:, :w] = image  # 第一张图片
            canvas[:, w + spacing:2 * w + spacing] = true_mask_colored  # 第二张图片
            canvas[:, 2 * w + 2 * spacing:] = pred_mask_colored  # 第三张图片

            
            # 在 image 左下角写入 IoU 值
            iou_text = f"IoU: {iou:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            text_color = (0, 0, 255)  # 红色
            # 左下角位置：x=10，y=高度-10
            text_position = (10, h - 10)
            cv2.putText(canvas, iou_text, text_position, font, font_scale, text_color, font_thickness, cv2.LINE_AA)
            
            # 保存拼接后的图像
            cv2.imwrite(os.path.join(save_dir, names[j]), canvas)
            # 如果是低 IoU 图像，标注 IoU 值并额外保存

            if iou < 0.3112:
                print(f"name:{names[j]} iou:{iou}\n")


                # 保存到低 IoU 目录
                cv2.imwrite(str(low_iou_dir / names[j]), canvas)
            
    print(f"\n=== 掩码读取统计 ===")
    print(f"总图像数: {total_images}")
    print(f"路径不存在数量: {file_not_exist_count}")
    print(f"读取失败数量: {read_fail_count}")
    print(f"成功读取掩码数量: {total_images - file_not_exist_count - read_fail_count}")

    # 计算最终指标
    oa = total_correct / total_pixels
    # mf1 = np.mean(all_f1_scores)
    miou = np.mean(all_iou_scores)
    
    return oa, miou

def main():
    # 加载配置
    config = Config()

    # 解析命令行参数
    #args = parse_args()
    #args.gpus = [int(g) for g in args.gpus.split(',')]

    # 解析数据路径和测试集文件路径
    data_dir = args.data_dir
    test_split_file = args.test_split_file 


    # 初始化测试数据集和数据加载器
    test_dataset = Tree_Dataset(data_dir, test_split_file, None, mode="test")
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=config.num_workers)

    # 加载训练好的模型
    model = TreeSegmentationModel.load_from_checkpoint(
        args.weights,  # 模型检查点路径
        config=config,
        strict=False,  # <- 忽略 missing keys
        arch=args.model_arch, 
        encoder_name=args.encoder_name
    ).to(device)  # 将模型移动到 GPU


    # 保存预测结果并计算指标
    oa, miou = save_predictions(model, test_dataloader, args.save_dir)
    print(f"Overall Accuracy (OA): {oa:.4f}")
    # print(f"Mean F1-score (mF1): {mf1:.4f}")
    print(f"Mean IoU (mIoU): {miou:.4f}")

if __name__ == "__main__":
    main()

