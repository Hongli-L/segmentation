#!/bin/bash
set -x

resize_size=1024
batch_size=32
max_epochs=100
gpus=7
model_arch=segformer
encoder_name=mit_b3
data_dir=/home1/syx/code/NationalData/data/China_GoogleImages
test_split_file=/home/lhl/lhl5/segmentation/text/predict_files/sh_wh_image_list.txt
checkpoint_name="z16_1024_ai_earth_5000_${model_arch}_${encoder_name}_e${max_epochs}"
weights=checkpoints/${checkpoint_name}.ckpt
save_dir=/home5/lhl/segmentation/output/predict_${checkpoint_name}_sh_wh
log_file="logs/predict_${checkpoint_name}_sh_wh.log"


nohup python predict_16_resize.py --weights ${weights} --save_dir ${save_dir} --data_dir ${data_dir} --test_split_file ${test_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --gpus ${gpus} --batch_size ${batch_size} --resize_size ${resize_size} > ${log_file} 2>&1 & 


# segmentation/checkpoints/z16_256_25000_upernet_timm-efficientnet-b7_e100.ckpt
