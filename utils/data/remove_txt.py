import os

input_file = 'text/all_6-9_z16_2021_2022.txt'
output_file = 'text/origin_6-9_z16_2021_2022.txt'



with open(input_file, 'r', encoding='utf-8') as infile, \
     open(output_file, 'w', encoding='utf-8') as outfile:
    for line in infile:
        parts = line.strip().split('\t')
        if len(parts) > 2:
            new_line = '\t'.join(parts[:-2]) + '\n'
            outfile.write(new_line)


