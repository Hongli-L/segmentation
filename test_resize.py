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
    parser.add_argument('--resize_size', type=int, default=256, help='输入图像的resize尺寸，默认256')
    return parser.parse_args()


class Config:
    def __init__(self, resize=256):
        transforms_list_train = []
        transforms_list_test = []

        # 如果 resize 不是 256，就加上 Resize
        if resize != 256:
            transforms_list_train.append(A.Resize(resize, resize))
            transforms_list_test.append(A.Resize(resize, resize))

        # 训练数据增强
        transforms_list_train.extend([
            A.HorizontalFlip(p=0.5),   # 水平翻转
            A.VerticalFlip(p=0.5),     # 垂直翻转
            A.RandomRotate90(p=0.5),   # 随机旋转90度
            # A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),  
        ])

        # 测试数据增强（仅resize和归一化）
        transforms_list_test.extend([
            # A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),  
        ])

        self.train_transform = A.Compose(transforms_list_train)
        self.test_transform = A.Compose(transforms_list_test)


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


# def denormalize(image, model):
#     """
#     修正后的反归一化函数
#     输入: 
#         - image: 可以是 NumPy 数组 (H,W,3) 或张量 (3,H,W)/(1,3,H,W)
#         - model: 包含 mean 和 std 属性的模型
#     返回:
#         - NumPy 数组 (H,W,3) 范围 [0,1]
#     """
#     # 转换为张量并确保正确维度
#     if isinstance(image, np.ndarray):
#         tensor = torch.from_numpy(image).permute(2, 0, 1).float()  # HWC -> CHW
#     else:
#         tensor = image.detach()
    
#     if tensor.dim() == 3:
#         tensor = tensor.unsqueeze(0)  # 添加 batch 维度
    
#     # 反归一化
#     tensor = tensor.to(model.mean.device)
#     tensor = tensor * model.std + model.mean
    
#     # 转换回 NumPy 并确保正确范围
#     result = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()  # BCHW -> HWC
#     return np.clip(result, 0, 1)  # 确保在 [0,1] 范围内



def save_predictions(model, dataloader, save_dir):
    """
    保存模型预测结果，并计算评估指标（OA, mF1, mIoU）
    Args:
        model: 训练好的模型
        dataloader: 数据加载器
        save_dir: 保存结果的目录
    """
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
            
            # 计算 Overall Accuracy (OA)
            total_correct += (true_mask == pred_mask).sum()
            total_pixels += true_mask.size
            
            # 计算 F1-score 和 IoU
            f1 = f1_score(true_mask.flatten(), pred_mask.flatten(), average='binary', zero_division=0)
            iou = jaccard_score(true_mask.flatten(), pred_mask.flatten(), average='binary', zero_division=0)
            all_f1_scores.append(f1)
            all_iou_scores.append(iou)
            
            # # 反归一化图像
            # image = images[j].permute(1, 2, 0).cpu().numpy()  # CHW to HWC
            # # image = denormalize(image, model)  # 反归一化
            # # image = (image * 255).astype(np.uint8)  # 转换为 0-255 的整数
            # # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # RGB 转 BGR

            # # 修改后的图像处理流程
            # # image = images[j].cpu()  # 首先将张量移到CPU
            # # image = image.permute(1, 2, 0).numpy()  # 转换维度顺序并转为NumPy数组

            # # 反归一化
            # # image = denormalize(image)

            # # 转换为0-255范围（使用更安全的写法）
            # # image = (image * 255).clip(0, 255).astype(np.uint8)

            # # 转换颜色通道顺序
            # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)



            # # # 保存图像、真实掩码和预测掩码
            # # cv2.imwrite(os.path.join(save_dir, f"image_{i}_{j}.png"), image)
            # # cv2.imwrite(os.path.join(save_dir, f"mask_{i}_{j}.png"), true_mask * 255)
            # # cv2.imwrite(os.path.join(save_dir, f"pred_mask_{i}_{j}.png"), pred_mask * 255)

            # # # 将掩码转换为彩色图像以便于可视化
            # # true_mask_colored = cv2.cvtColor(true_mask * 255, cv2.COLOR_GRAY2BGR)
            # # pred_mask_colored = cv2.cvtColor(pred_mask * 255, cv2.COLOR_GRAY2BGR)
            # # GT叠加为绿色，Pred叠加为红色
            # true_mask_colored = overlay_mask_on_image(image, true_mask, color=(0, 255, 0), alpha=0.5)
            # pred_mask_colored = overlay_mask_on_image(image, pred_mask, color=(0, 0, 255), alpha=0.5)

            
            # # 获取每张图片的高度和宽度
            # h, w = image.shape[:2]
            
            # # 创建背景画布（宽度为三张图片宽度 + 两个间隔，高度为图片高度）
            # canvas_width = w * 3 + spacing * 2
            # canvas_height = h
            # canvas = np.full((canvas_height, canvas_width, 3), background_color, dtype=np.uint8)
            
            # # 将三张图片按间隔放置在画布上
            # canvas[:, :w] = image  # 第一张图片
            # canvas[:, w + spacing:2 * w + spacing] = true_mask_colored  # 第二张图片
            # canvas[:, 2 * w + 2 * spacing:] = pred_mask_colored  # 第三张图片
            
            # # 保存拼接后的图像
            # # cv2.imwrite(os.path.join(save_dir, f"combined_{i}_{j}.png"), canvas)
            # cv2.imwrite(os.path.join(save_dir, names[j]), canvas)
            
    
    # 计算最终指标
    oa = total_correct / total_pixels
    # mf1 = np.mean(all_f1_scores)
    miou = np.mean(all_iou_scores)
    
    return oa, miou

def main():
    # 加载配置
    config = Config(args.resize_size)

    # 解析命令行参数
    #args = parse_args()
    #args.gpus = [int(g) for g in args.gpus.split(',')]

    # 解析数据路径和测试集文件路径
    data_dir = args.data_dir
    test_split_file = args.test_split_file 


    # 初始化测试数据集和数据加载器
    test_dataset = Tree_Dataset(data_dir, test_split_file, config.test_transform, mode="test")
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

