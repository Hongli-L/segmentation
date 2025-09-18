#!/bin/bash
set -x

resize_size=1024
batch_size=4
max_epochs=100
gpus=7
data_dir=/home/lhl/lhl5/segmentation/data/ai_earth_images_5000
train_split_file=train.txt
val_split_file=val.txt
model_arch=segformer
encoder_name=mit_b3
checkpoint_name="z16_1024_ai_earth_5000_${model_arch}_${encoder_name}_e${max_epochs}"
log_file="logs/train_${checkpoint_name}.log"

    # model_arch = "upernet"
    # encoder_name = "timm-efficientnet-b7"

    # model_arch = "unetplusplus"
    # encoder_name = "se_resnet152"

    # model_arch = "pspnet"
    # encoder_name = "resnet152"

    # model_arch = "deeplabv3plus"
    # encoder_name = "resnext101_32x8d"

    # model_arch = "linknet"
    # encoder_name = "mobilenet_v2"

    # model_arch = "manet"
    # encoder_name = "densenet201"

    # model_arch = "pan"
    # encoder_name = "se_resnext101_32x4d"

    # model_arch ="segformer"
    # encoder_name = "mit_b3"

nohup python train_resize.py --data_dir ${data_dir} --train_split_file ${train_split_file} --val_split_file ${val_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --checkpoint_name ${checkpoint_name} --max_epochs ${max_epochs} --gpus ${gpus} --batch_size ${batch_size} --resize_size ${resize_size} > ${log_file} 2>&1 & 