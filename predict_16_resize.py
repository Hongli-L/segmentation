import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import Tree_Dataset
from model import TreeSegmentationModel
import pytorch_lightning as pl
from sklearn.metrics import f1_score, jaccard_score
import argparse
from torch.optim import Adam
from torch.optim import lr_scheduler
import albumentations as A
from tqdm import tqdm
import time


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
        #self.batch_size = 64
        self.num_workers = 4
        #self.gpus = [2]

        # 优化器和学习率调度器
        self.optimizer = Adam
        self.scheduler = lr_scheduler.CosineAnnealingLR
        self.scheduler_params = {"T_max": 10, "eta_min": 1e-5}

        # 日志和模型保存
        self.log_dir = "lightning_logs"
        self.log_name = "tree_segmentation"
        self.weights_path = "checkpoints"
        self.save_top_k = 1  # 保存最好的模型
        self.monitor = "val_loss"  # 监控的指标
        self.monitor_mode = "min"  # 最小化监控指标



# 定义设备
args = parse_args()
gpu_id = int(args.gpus.split(',')[0])
device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

def save_predictions(model, dataloader, save_dir, print_interval=100000):
# def save_predictions(model, dataloader, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    
    total_images = len(dataloader.dataset)
    processed_images = 0
    start_time = time.time()

    pbar = tqdm(total=total_images, desc="Predicting", unit="img")

    for i, batch in enumerate(dataloader):
        images = batch["image"].to(device)  # 将输入数据移动到 GPU
        # masks = batch["mask"].to(device)    # 将掩码数据移动到 GPU
        names = batch["name"]
        
        with torch.no_grad():
            model_output = model(images)
            pred_masks = (torch.sigmoid(model_output) > 0.5).float()  # 使用 Sigmoid 进行二值化
        
        # 计算指标
        for j in range(images.shape[0]):
            # true_mask = masks[j].squeeze().cpu().numpy().astype(np.uint8)
            pred_mask = pred_masks[j].squeeze().cpu().numpy().astype(np.uint8)
            
            # # 反归一化图像
            # image = images[j].permute(1, 2, 0).cpu().numpy()  # CHW to HWC

            # # 转换颜色通道顺序
            # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # # 保存图像、真实掩码和预测掩码
            # cv2.imwrite(os.path.join(save_dir, f"image_{i}_{j}.png"), image)
            # cv2.imwrite(os.path.join(save_dir, f"mask_{i}_{j}.png"), true_mask * 255)
            save_path = os.path.join(save_dir, names[j])
            if not os.path.exists(save_path):
                cv2.imwrite(save_path, pred_mask * 255)

            #cv2.imwrite(os.path.join(save_dir, names[j]), pred_mask * 255)
            
        processed_images += images.shape[0]
        pbar.update(images.shape[0])

        # 每处理 print_interval 张，打印一次时间
        if processed_images % print_interval < images.shape[0]:
            elapsed = time.time() - start_time
            print(f"[Info] Processed {processed_images}/{total_images} images | Time elapsed: {elapsed/60:.2f} min")

    pbar.close()
    total_time = time.time() - start_time
    print(f"\n All done! Total time: {total_time/60:.2f} minutes for {total_images} images.\n")

    return

def main():
    # 加载配置
    config = Config(args.resize_size)

    # 解析命令行参数
    #args = parse_args()
    #args.gpus = [int(g) for g in args.gpus.split(',')]

    # 解析数据路径和测试集文件路径
    data_dir = args.data_dir
    test_split_file = args.test_split_file 

    # 初始化预测数据集和数据加载器（预测列表仅包含图像路径，无掩码）
    test_dataset = Tree_Dataset(data_dir, test_split_file, config.test_transform, mode="predict")
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=config.num_workers)

    # 加载训练好的模型
    model = TreeSegmentationModel.load_from_checkpoint(
        args.weights,  # 模型检查点路径
        config=config,
        strict=False,  # <- 忽略 missing keys
        arch=args.model_arch, 
        encoder_name=args.encoder_name
    ).to(device)  # 将模型移动到 GPU

    # 保存预测结果
    save_predictions(model, test_dataloader, args.save_dir)
    

if __name__ == "__main__":
    main()

