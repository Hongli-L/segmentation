import argparse
import os
import os.path as osp
import numpy as np
from PIL import Image
import cv2

def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert between grayscale, RGB and pseudo-color images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    parser.add_argument('input_path', help='Input image file or directory path')
    parser.add_argument('output_dir', help='Output directory')
    parser.add_argument('--mode', type=str, required=True,
                        choices=['gray2pseudo', 'rgb2gray', 'gray2rgb', 
                                'pseudo2gray', 'pseudo2rgb', 'rgb2pseudo'],
                        help='Conversion mode')
    parser.add_argument('--colormap', type=str, default='viridis',
                        help='Colormap for pseudo-color (when applicable)')
    return parser.parse_args()

def get_color_map_list(num_classes=256):
    """Generate a color map for visualization, supporting arbitrary classes"""
    num_classes += 1
    color_map = num_classes * [0, 0, 0]
    for i in range(0, num_classes):
        j = 0
        lab = i
        while lab:
            color_map[i * 3] |= (((lab >> 0) & 1) << (7 - j))
            color_map[i * 3 + 1] |= (((lab >> 1) & 1) << (7 - j))
            color_map[i * 3 + 2] |= (((lab >> 2) & 1) << (7 - j))
            j += 1
            lab >>= 3
    color_map = color_map[3:]
    return color_map

def apply_colormap(image, colormap='viridis'):
    """Apply colormap to grayscale image"""
    if colormap == 'custom':
        # Use the custom color map from get_color_map_list
        pil_img = Image.fromarray(image.astype(np.uint8), mode='P')
        pil_img.putpalette(get_color_map_list(256))
        return np.array(pil_img.convert('RGB'))
    else:
        # Use OpenCV's built-in colormaps
        cmap = getattr(cv2, 'COLORMAP_' + colormap.upper(), cv2.COLORMAP_VIRIDIS)
        return cv2.applyColorMap(image, cmap)

def convert_image(image_path, output_dir, mode, colormap='viridis'):
    """Convert single image based on specified mode"""
    try:
        # Try to read with OpenCV first
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            # If OpenCV fails, try with PIL
            pil_img = Image.open(image_path)
            img = np.array(pil_img)
            if len(img.shape) == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            elif len(img.shape) == 2:
                pass  # already grayscale
            else:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Warning: Could not read image {image_path} - {str(e)}")
        return
    
    filename = osp.basename(image_path)
    
    # Perform conversion based on mode
    if mode == 'gray2pseudo':
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        output_img = apply_colormap(img, colormap)
    elif mode == 'rgb2gray':
        if len(img.shape) == 2:
            print(f"Warning: Image {image_path} is already grayscale")
            output_img = img
        else:
            output_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif mode == 'gray2rgb':
        if len(img.shape) == 2:
            output_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            print(f"Warning: Image {image_path} is already color")
            output_img = img
    elif mode == 'pseudo2gray':
        pil_img = Image.open(image_path)
        if pil_img.mode == 'P':
            output_img = np.array(pil_img.convert('L'))
        else:
            output_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif mode == 'pseudo2rgb':
        pil_img = Image.open(image_path)
        if pil_img.mode == 'P':
            output_img = np.array(pil_img.convert('RGB'))
        else:
            output_img = img  # already in BGR format
            if len(output_img.shape) == 2:
                output_img = cv2.cvtColor(output_img, cv2.COLOR_GRAY2BGR)
    elif mode == 'rgb2pseudo':
        if len(img.shape) == 2:
            gray = img
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        output_img = apply_colormap(gray, colormap)
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the converted image with original filename
    output_path = osp.join(output_dir, filename)
    
    # Determine the appropriate save method
    if mode in ['gray2pseudo', 'rgb2pseudo'] and colormap == 'custom':
        # Save as palette-based PNG for custom colormap
        if len(output_img.shape) == 3:
            output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(output_img)
        pil_img.save(output_path)
    else:
        # Save with OpenCV for other formats
        cv2.imwrite(output_path, output_img)
    
    print(f"Converted: {image_path} -> {output_path}")

def main():
    args = parse_args()
    
    if not osp.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f'Created output directory: {args.output_dir}')
    
    if osp.isfile(args.input_path):
        # Single file conversion
        convert_image(args.input_path, args.output_dir, args.mode, args.colormap)
    elif osp.isdir(args.input_path):
        # Batch conversion for directory
        for root, _, files in os.walk(args.input_path):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')):
                    input_path = osp.join(root, file)
                    rel_path = osp.relpath(root, args.input_path)
                    output_subdir = osp.join(args.output_dir, rel_path)
                    convert_image(input_path, output_subdir, args.mode, args.colormap)
    else:
        print(f"Error: Input path {args.input_path} is neither file nor directory")

if __name__ == '__main__':
    main()