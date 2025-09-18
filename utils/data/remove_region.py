# -*- coding:utf8 -*-
import os
'''
移除末尾的地名
'''

input_file = '/home5/lhl/segmentation/text/all_6-9_z16_2021_2022.txt'
output_file = '/home5/lhl/segmentation/text/all_6-9_zoom16_2021_2022.txt'



with open(input_file, 'r', encoding='utf-8') as infile, \
     open(output_file, 'w', encoding='utf-8') as outfile:
    for line in infile:
        parts = line.strip().split('\t')
        if len(parts) > 2:
            new_line = '\t'.join(parts[:-2]) + '\n'
            outfile.write(new_line)


