import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
#from config import Config
from dataset import Tree_Dataset
from model import TreeSegmentationModel
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import EarlyStopping # 早停
import argparse
from torch.optim import Adam
from torch.optim import lr_scheduler
import albumentations as A
import torch
import numpy as np
import random
import os
from callbacks import MetricsPlotCallback


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Train a model on a dataset.')
    parser.add_argument('--data_dir', type=str, default=None, help='Path to the dataset directory.')
    parser.add_argument('--train_split_file', type=str, default=None, help='Path to the training split file.')
    parser.add_argument('--val_split_file', type=str, default=None, help='Path to the validation split file.')
    parser.add_argument('--model_arch', type=str, default="unet", help='model_arch')
    parser.add_argument('--encoder_name', type=str, default="resnet18", help='encoder_name')
    parser.add_argument('--checkpoint_name', type=str, default="default", help='model save name')
    parser.add_argument('--max_epochs', type=int, default=20, help='epochs')
    parser.add_argument('--gpus', type=str, default='0', help='使用的GPU编号，例如："0" 或 "0,1"')
    parser.add_argument('--batch_size', type=int, default=8, help='batch_size')
    parser.add_argument('--resize_size', type=int, default=256, help='输入图像的resize尺寸，默认256')
    return parser.parse_args()

# 设置随机种子，确保完全可复现
def fix_seed(seed=13):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    torch.cuda.manual_seed_all(seed + 3)
    os.environ["PYTHONHASHSEED"] = str(seed)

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
        # self.arch = "unetplusplus"
        # self.encoder_name = "se_resnet152"
        self.encoder_weights = "imagenet"
        self.in_channels = 3
        self.classes = 1
        self.activation = None


        # 训练参数
        self.lr = 2e-4
        # self.batch_size = 8
        self.num_workers = 4
        # self.max_epochs = 20
        self.gpus = [3]

        # 优化器和学习率调度器
        self.optimizer = Adam
        self.scheduler = lr_scheduler.CosineAnnealingLR
        self.scheduler_params = {"T_max": 10, "eta_min": 1e-5}

        # 日志和模型保存
        self.log_dir = "lightning_logs"
        self.log_name = "tree_segmentation"
        self.weights_path = "checkpoints"
        # self.weights_name = "unet_resnet18_150e"
        self.save_top_k = 1  # 保存最好的模型
        self.monitor = "val_loss"  # 监控的指标
        self.monitor_mode = "min"  # 最小化监控指标



def main():
    fix_seed()  # 固定随机种子

    args = parse_args()
    config = Config(args.resize_size)

    args.gpus = [int(g) for g in args.gpus.split(',')]

    # 使用命令行参数覆盖默认值
    data_dir = args.data_dir
    train_split_file = args.train_split_file
    val_split_file = args.val_split_file


    # 初始化数据集和数据加载器
    train_dataset = Tree_Dataset(data_dir, train_split_file, config.train_transform)
    val_dataset = Tree_Dataset(data_dir, val_split_file, config.train_transform)
    # test_dataset = TSDDataset(config.data_dir, config.test_split_file, config.transform)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        worker_init_fn=lambda worker_id: np.random.seed(13 + worker_id),  # 保证每个worker行为一致
        persistent_workers=True
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        worker_init_fn=lambda worker_id: np.random.seed(13 + worker_id),
        persistent_workers=True
    )

    # 初始化模型
    model = TreeSegmentationModel(config, args.model_arch, args.encoder_name)

    # 自动保存最佳模型
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.weights_path,
        filename=args.checkpoint_name,
        save_top_k=config.save_top_k,
        monitor=config.monitor,
        mode=config.monitor_mode,
    )


    # 日志记录
    logger = CSVLogger(config.log_dir, name=config.log_name)
    callback = MetricsPlotCallback(log_dir=args.data_dir, save_name="metrics.png")

    # 初始化训练器
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.gpus,
        callbacks=[checkpoint_callback, callback],  # 加入新回调
        logger=logger,
    )

    # 训练模型
    trainer.fit(model, train_dataloader, val_dataloader)

if __name__ == "__main__":
    main()