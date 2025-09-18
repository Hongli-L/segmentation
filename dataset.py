import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A

class Tree_Dataset(Dataset):
    # def __init__(self, data_dir, split_file, transform=None, mode="train"):
    def __init__(self, data_dir, split_file, transform=None, mode="train", predict_prefix=None):
        # self.data_dir = data_dir
        # self.transform = transform
        # self.image_mask_pairs = []
        # self.mode = mode

        # with open(os.path.join(data_dir, split_file), 'r') as f:
        #     lines = f.readlines()
        #     for line in lines:
        #         image_path, mask_path = line.strip().split()
        #         self.image_mask_pairs.append((image_path, mask_path))
        self.transform = transform
        self.mode = mode
        
        if mode in ["train", "test"]:
            self.data_dir = data_dir
            self.image_mask_pairs = []
            with open(os.path.join(data_dir, split_file), 'r') as f:
                for line in f:
                    if line.strip():  # 跳过空行
                        parts = line.strip().split()
                        if len(parts) >= 2:  # 确保有图像和mask路径
                            self.image_mask_pairs.append((parts[0], parts[1]))
        elif mode == "predict":
            # Predict模式：split_file是纯图像路径列表
            self.data_dir = predict_prefix if predict_prefix else data_dir
            self.image_paths = []
            with open(split_file, 'r') as f:
                for line in f:
                    if line.strip():  # 跳过空行
                        self.image_paths.append(line.strip())
        else:
            raise ValueError(f"Invalid mode: {mode}")

    # def __len__(self):
    #     return len(self.image_mask_pairs)
    def __len__(self):
        if self.mode == "predict":
            return len(self.image_paths)
        return len(self.image_mask_pairs)

    def __getitem__(self, idx):
            # def __getitem__(self, idx):
        if self.mode == "predict":


            image_path = self.image_paths[idx]
            image = cv2.imread(os.path.join(self.data_dir, image_path), cv2.IMREAD_UNCHANGED)
                        
            if image is None:
                print(('file error', image_path), flush=True)
                img_size = 256
                image = np.zeros((img_size, img_size, 3), dtype=np.uint8)


            #else:
                # 颜色空间转换和尺寸调整
                #imgage = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)  # BGR转RGB
                #img_data = cv2.resize(img_data, (img_size, img_size))  # 调整尺寸


        else:
            image_path, mask_path = self.image_mask_pairs[idx]
            
            image = cv2.imread(os.path.join(self.data_dir, image_path), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(os.path.join(self.data_dir, mask_path), cv2.IMREAD_GRAYSCALE)
            
            mask = (mask > 0).astype(np.float32)

        if self.mode == "train":
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented["image"]
                mask = augmented["mask"]
            image = torch.from_numpy(image).permute(2, 0, 1).float()
            mask = torch.from_numpy(mask).unsqueeze(0).float()
            return {"image": image, "mask": mask}
        

        elif self.mode == "test":
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented["image"]
                mask = augmented["mask"]
            
            image = torch.from_numpy(image).permute(2, 0, 1).float()
            mask = torch.from_numpy(mask).unsqueeze(0).float()

            image_name = os.path.basename(image_path)  # 提取图像名，如 image_001.png
            return {
                "image": image,
                "mask": mask,
                "name": image_name
            }
        elif self.mode == "predict":
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented["image"]
            
            image = torch.from_numpy(image).permute(2, 0, 1).float()

            #image_name = os.path.basename(image_path)  # 提取图像名，如 image_001.png
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            return {
                "image": image,
                "name": f"{base_name}.png"  # 这里已经统一为png格式
            }


    def sliding_window_crop(self, image, mask, crop_size, stride):
        """
        使用滑动窗口裁剪图像和掩膜
        :param image: 输入图像
        :param mask: 输入掩膜
        :param crop_size: 裁剪的大小 (H, W)
        :param stride: 步幅，决定窗口滑动的步长
        :return: 图像块和掩膜块
        """
        image_crops = []
        mask_crops = []
        h, w = image.shape[:2]
        
        # 滑动窗口裁剪
        for y in range(0, h - crop_size + 1, stride):
            for x in range(0, w - crop_size + 1, stride):
                image_crop = image[y:y + crop_size, x:x + crop_size]
                mask_crop = mask[y:y + crop_size, x:x + crop_size]
                
                image_crops.append(image_crop)
                mask_crops.append(mask_crop)
        
        return image_crops, mask_crops

        
