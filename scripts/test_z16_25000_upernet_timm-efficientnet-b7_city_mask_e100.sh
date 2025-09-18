#!/bin/bash
set -x

batch_size=128
max_epochs=100
gpus=7
model_arch=upernet
encoder_name=timm-efficientnet-b7
data_dir=/home5/lhl/segmentation/data/13_22_data/z16
test_split_file=test.txt
checkpoint_name="z16_25000_${model_arch}_${encoder_name}_e${max_epochs}"
weights=checkpoints/${checkpoint_name}.ckpt
save_dir=/home5/lhl/segmentation/output/${checkpoint_name}_city_mask
log_file="logs/test_${checkpoint_name}.log"


nohup python test_city_16.py --weights ${weights} --save_dir ${save_dir} --data_dir ${data_dir} --test_split_file ${test_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --gpus ${gpus} --batch_size ${batch_size} > ${log_file} 2>&1 & 
