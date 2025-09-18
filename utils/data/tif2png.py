import os
import argparse
from PIL import Image

def convert_tif_to_png_in_folder(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith('.tif'):
            tif_path = os.path.join(input_folder, filename)
            png_filename = filename.replace('.tif', '.png')
            png_path = os.path.join(output_folder, png_filename)

            with Image.open(tif_path) as img:
                # 判断原始图像是否为 RGB 模式
                if img.mode != 'RGB':
                    img = img.convert('RGB')  # 如果不是 RGB，则转换为 RGB 模式
                img.save(png_path, format='PNG')
            print(f"Converted {filename} to {png_filename}")

def parse_args():
    parser = argparse.ArgumentParser(description='Convert TIFF files to PNG')
    parser.add_argument('input_folder', help='Input folder containing TIFF files', type=str)
    parser.add_argument('output_folder', help='Output folder to save PNG files', type=str)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    convert_tif_to_png_in_folder(args.input_folder, args.output_folder)
