#!/bin/bash
set -x

resize_size=1024
batch_size=8
max_epochs=100
gpus=7
model_arch=segformer
encoder_name=mit_b3
data_dir=/home/lhl/lhl5/segmentation/data/ai_earth_images_5000
test_split_file=test.txt
checkpoint_name="z16_1024_ai_earth_5000_${model_arch}_${encoder_name}_e${max_epochs}"
weights=checkpoints/${checkpoint_name}.ckpt
save_dir=/home5/lhl/segmentation/data/output/${checkpoint_name}
log_file="logs/test_${checkpoint_name}.log"


nohup python test_resize.py --weights ${weights} --save_dir ${save_dir} --data_dir ${data_dir} --test_split_file ${test_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --gpus ${gpus} --batch_size ${batch_size} --resize_size ${resize_size} > ${log_file} 2>&1 & 