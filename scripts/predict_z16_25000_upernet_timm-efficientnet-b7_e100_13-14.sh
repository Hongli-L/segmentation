#!/bin/bash
set -x

batch_size=256
max_epochs=100
gpus=7
model_arch=upernet
encoder_name=timm-efficientnet-b7
data_dir=/home1/syx/code/NationalData/data/China_GoogleImages
test_split_file=/home1/syx/code/NationalData/data/LabelDataset/zoom16PredData/google_2013-2014.txt
checkpoint_name="z16_25000_${model_arch}_${encoder_name}_e${max_epochs}"
weights=checkpoints/${checkpoint_name}.ckpt
save_dir=/home5/lhl/segmentation/output/predict_${checkpoint_name}_13-14
log_file="logs/predict_${checkpoint_name}_13-14.log"


nohup python predict_16.py --weights ${weights} --save_dir ${save_dir} --data_dir ${data_dir} --test_split_file ${test_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --gpus ${gpus} --batch_size ${batch_size} > ${log_file} 2>&1 & 


# segmentation/checkpoints/z16_256_25000_upernet_timm-efficientnet-b7_e100.ckpt