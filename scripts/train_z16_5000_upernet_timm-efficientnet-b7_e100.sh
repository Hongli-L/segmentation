#!/bin/bash
set -x

batch_size=32
max_epochs=100
gpus=7
data_dir=/home5/lhl/segmentation/data/13_22_data/z16/city_main60
train_split_file=train.txt
val_split_file=val.txt
model_arch=upernet
encoder_name=timm-efficientnet-b7
checkpoint_name="z16_5000_${model_arch}_${encoder_name}_e${max_epochs}"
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

nohup python train.py --data_dir ${data_dir} --train_split_file ${train_split_file} --val_split_file ${val_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --checkpoint_name ${checkpoint_name} --max_epochs ${max_epochs} --gpus ${gpus} --batch_size ${batch_size} > ${log_file} 2>&1 & 