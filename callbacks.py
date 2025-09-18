# -*- coding:utf8 -*-
import os
import pandas as pd
import matplotlib.pyplot as plt
from pytorch_lightning.callbacks import Callback

class MetricsPlotCallback(Callback):
    def __init__(self, log_dir, save_name="metrics.png"):
        super().__init__()
        self.log_dir = log_dir
        self.save_name = save_name
        os.makedirs(self.log_dir, exist_ok=True)

    def on_train_epoch_end(self, trainer, pl_module):
        metrics_path = os.path.join(trainer.logger.log_dir, "metrics.csv")
        save_path = os.path.join(self.log_dir, self.save_name)

        if not os.path.exists(metrics_path):
            return

        # 读取 CSV
        df = pd.read_csv(metrics_path)

        # 过滤掉 step 不为空但没有 val_iou 的行（保留每轮 val 数据）
        df = df[df["val_iou"].notna() & df["val_loss"].notna()]
        df["epoch"] = df["epoch"].astype(int)

        plt.figure(figsize=(10, 6))
        plt.plot(df["epoch"], df["val_loss"], label="Val Loss")
        plt.plot(df["epoch"], df["val_iou"], label="Val IoU")
        plt.plot(df["epoch"], df["val_oa"], label="Val OA")
        plt.xlabel("Epoch")
        plt.ylabel("Metric")
        plt.title("Validation Metrics")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"[可视化] 已保存图像到：{save_path}")
