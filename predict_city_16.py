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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    """
    保存模型预测结果，并计算评估指标（OA, mF1, mIoU）
    Args:
        model: 训练好的模型
        dataloader: 数据加载器
        save_dir: 保存结果的目录
    """
    # 城市掩码根目录
    city_mask_dir_2021 = Path("/home/lhl/segmentation/filter_task/ChinaOverlapping_Landcover4326png_2021")
    city_mask_dir_2022 = Path("/home/lhl/segmentation/filter_task/ChinaOverlapping_Landcover4326png_2022")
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
    
    for i, batch in enumerate(dataloader):
        images = batch["image"].to(device)  # 将输入数据移动到 GPU
        masks = batch["mask"].to(device)    # 将掩码数据移动到 GPU
        names = batch["name"]
        
        with torch.no_grad():
            model_output = model(images)
            pred_masks = (torch.sigmoid(model_output) > 0.5).float()  # 使用 Sigmoid 进行二值化
        
        # 计算指标
        for j in range(images.shape[0]):
            true_mask = masks[j].squeeze().cpu().numpy().astype(np.uint8)
            pred_mask = pred_masks[j].squeeze().cpu().numpy().astype(np.uint8)
            

            # ⬇️ 获取原图像文件名（如：36099_52719_16.png）
            # filename = names[i * dataloader.batch_size + j]  # 你需要将原始图像名传入 batch（后面讲）
            filename = names[j]
            
            # 截取前缀作为城市mask文件名（不带日期和size）
            prefix = filename.split('_')[0] + '_' + filename.split('_')[1] + '_' + filename.split('_')[2]  # '36813_53374_16'

            # 拼出城市掩码路径
            if '_2021' in filename:
                city_mask_path = os.path.join(city_mask_dir_2021, prefix + ".png")
            else:
                city_mask_path = os.path.join(city_mask_dir_2022, prefix + ".png")
            # # 提取原始文件名（去掉后缀）
            # basename = filename.split("_2021")[0] if "_2021" in filename else filename.split("_2022")[0]
            # basename += ".png"  # 加上原始城市掩码文件名后缀

            # # 根据年份判断城市掩码路径
            # if "_2021" in filename:
            #     city_mask_path = city_mask_dir_2021 / basename
            # elif "_2022" in filename:
            #     city_mask_path = city_mask_dir_2022 / basename
            # else:
            #     print(f"[警告] 未能识别年份：{filename}")
            #     continue

            # ⬇️ 读取城市掩码
            city_mask = cv2.imread(str(city_mask_path), cv2.IMREAD_GRAYSCALE)
            if city_mask is None:
                print(f"[警告] 城市掩码未找到：{city_mask_path}")
                continue

            # ⬇️ resize 到预测掩码大小
            city_mask = cv2.resize(city_mask, (pred_mask.shape[1], pred_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

            # ⬇️ 只保留值为 7 的像素（城市区）
            city_mask = (city_mask == 7).astype(np.uint8)
            # 如果城市区域为 0，说明该 patch 中没有城市区域，跳过评估
            if np.sum(city_mask) == 0:
                # print(f"[跳过] 无城市区域：{names[j]}")
                continue

            # ✅ 只在城市区域评估
            true_mask = true_mask * city_mask
            # 如果裁剪后的城市区域中，没有任何树（全为背景）
            if np.sum(true_mask) == 0:
                # print(f"[跳过] 城市区域中无树，跳过该图像：{names[j]}")
                continue
            pred_mask = pred_mask * city_mask

            # ⬇️ 后续评估代码不变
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

            # 把 image 也裁剪，只保留城市区域
            masked_image = image.copy()
            masked_image[city_mask == 0] = [128, 128, 128]  # 非城市区域设为灰色或黑色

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
            if iou < 0.2957:
                print(f"name:{names[j]} iou:{iou}\n")


                # 保存到低 IoU 目录
                cv2.imwrite(str(low_iou_dir / names[j]), canvas)
            
    
    # 计算最终指标
    oa = total_correct / total_pixels
    mf1 = np.mean(all_f1_scores)
    miou = np.mean(all_iou_scores)
    
    return oa, mf1, miou

def main():
    # 加载配置
    config = Config()

    # 解析命令行参数
    args = parse_args()
    args.gpus = [int(g) for g in args.gpus.split(',')]

    # 解析数据路径和测试集文件路径
    data_dir = args.data_dir
    test_split_file = args.test_split_file 


    # 初始化测试数据集和数据加载器
    # test_dataset = TSDDataset(config.data_dir, config.test_split_file, config.test_transform)
    test_dataset = Tree_Dataset(data_dir, test_split_file, None, mode="test")
    test_dataloader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    # 加载训练好的模型
    
    model = TreeSegmentationModel.load_from_checkpoint(
        args.weights,  # 模型检查点路径
        config=config,
        strict=False,  # <- 忽略 missing keys
        arch=args.model_arch, 
        encoder_name=args.encoder_name
    ).to(device)  # 将模型移动到 GPU


    # 保存预测结果并计算指标
    oa, mf1, miou = save_predictions(model, test_dataloader, args.save_dir)
    print(f"Overall Accuracy (OA): {oa:.4f}")
    # print(f"Mean F1-score (mF1): {mf1:.4f}")
    print(f"Mean IoU (mIoU): {miou:.4f}")

if __name__ == "__main__":
    main()

