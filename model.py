import torch
import pytorch_lightning as pl
from torch.optim import Adam
from torch.optim import lr_scheduler
import segmentation_models_pytorch as smp
from sklearn.metrics import accuracy_score, f1_score, jaccard_score
import numpy as np

class TreeSegmentationModel(pl.LightningModule):
    def __init__(self, config, arch, encoder_name):
        super().__init__()
        self.config = config
        self.arch = arch
        self.encoder_name = encoder_name

        # 改为使用 create_model 创建任意架构
        self.model = smp.create_model(
            arch=arch,  # 新增参数，例如 'unet', 'fpn', 'pspnet' 等
            encoder_name=encoder_name,
            encoder_weights=config.encoder_weights,
            in_channels=config.in_channels,
            classes=config.classes,
            activation=config.activation,
        )

        # 添加预处理参数（来自SegModel）
        params = smp.encoders.get_preprocessing_params(encoder_name)
        self.register_buffer("std", torch.tensor(params["std"]).view(1, 3, 1, 1))
        self.register_buffer("mean", torch.tensor(params["mean"]).view(1, 3, 1, 1))
        
        self.loss_fn = torch.nn.BCEWithLogitsLoss()
        self.val_outputs = []
        self.test_outputs = []

        # self.model = smp.Unet(
        #     encoder_name=config.encoder_name,
        #     encoder_weights=config.encoder_weights,
        #     in_channels=config.in_channels,
        #     classes=config.classes,
        #     activation=config.activation,
        # )
        self.loss_fn = torch.nn.BCEWithLogitsLoss()
        self.val_outputs = []
        self.test_outputs = []

    def forward(self, x):
        # 添加标准化（来自SegModel）
        x = (x - self.mean) / self.std
        return self.model(x)

    def training_step(self, batch, batch_idx):
        image, mask = batch["image"], batch["mask"]
        logits = self.forward(image)
        loss = self.loss_fn(logits, mask)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        image, mask = batch["image"], batch["mask"]
        logits = self.forward(image)
        loss = self.loss_fn(logits, mask)

        pred_mask = (torch.sigmoid(logits) > 0.5).float()
        # mask = mask.cpu().numpy().flatten()
        # pred_mask = pred_mask.cpu().numpy().flatten()
        mask = mask.detach().cpu().numpy().flatten()
        pred_mask = pred_mask.detach().cpu().numpy().flatten()

        oa = accuracy_score(mask, pred_mask)
        f1 = f1_score(mask, pred_mask, average="binary")
        iou = jaccard_score(mask, pred_mask, average="binary")

        # self.val_outputs.append({"oa": oa, "f1": f1, "iou": iou, "loss": loss.item()})
        # self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # return {"oa": oa, "f1": f1, "iou": iou, "loss": loss.item()}
        
        # 记录到内部缓存（如你训练结束后要手动统计平均）
        self.val_outputs.append({"oa": oa, "f1": f1, "iou": iou, "loss": loss.item()})

        # log 到 CSVLogger 里，以便画图
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_oa", oa, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_iou", iou, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_f1", f1, on_step=False, on_epoch=True, prog_bar=False, logger=True)

        return {"oa": oa, "f1": f1, "iou": iou, "loss": loss.item()}

    def on_validation_epoch_end(self):
        avg_oa = np.mean([x["oa"] for x in self.val_outputs])
        avg_f1 = np.mean([x["f1"] for x in self.val_outputs])
        avg_iou = np.mean([x["iou"] for x in self.val_outputs])
        avg_loss = np.mean([x["loss"] for x in self.val_outputs])

        self.log("val_oa", avg_oa, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_f1", avg_f1, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_iou", avg_iou, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_loss", avg_loss, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        print(f"Epoch {self.current_epoch}, Val OA: {avg_oa}, Val F1: {avg_f1}, Val IoU: {avg_iou}, Val Loss: {avg_loss}")
        self.val_outputs = []

    def configure_optimizers(self):
        optimizer = self.config.optimizer(self.parameters(), lr=self.config.lr)
        scheduler = self.config.scheduler(optimizer, **self.config.scheduler_params)
        return [optimizer], [scheduler]