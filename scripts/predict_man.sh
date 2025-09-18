#!/bin/bash
set -x

batch_size=256
max_epochs=100
gpus=7
model_arch=segformer
encoder_name=mit_b3
data_dir=/home/lhl/lhl5/HighResCanopyHeight/data/16384_256
test_split_file=/home/lhl/lhl5/HighResCanopyHeight/data/16384_256.txt
checkpoint_name="z16_ai_earth_1700_${model_arch}_${encoder_name}_e${max_epochs}"
weights=checkpoints/${checkpoint_name}.ckpt
save_dir=/home/lhl/lhl5/HighResCanopyHeight/output/16384_256_ai
log_file="logs/predict.log"


nohup python predict_16.py --weights ${weights} --save_dir ${save_dir} --data_dir ${data_dir} --test_split_file ${test_split_file} --model_arch ${model_arch} --encoder_name ${encoder_name} --gpus ${gpus} --batch_size ${batch_size} > ${log_file} 2>&1 & 


# segmentation/checkpoints/z16_256_25000_upernet_timm-efficientnet-b7_e100.ckpt