import os
import re
from tqdm import tqdm
from typing import Iterable, Set


def write_matching_lines(
    input_file: str,
    output_file: str,
    keys: Iterable[str],
    pattern: str = r"(\d+_\d+_\d+)",
) -> int:

    key_set: Set[str] = set(keys)
    tile_pattern = re.compile(pattern)

    matched = 0
    # 预先统计总行数用于进度条
    try:
        total_lines = 0
        with open(input_file, "r", encoding="utf-8") as f_count:
            for _ in f_count:
                total_lines += 1
    except Exception:
        total_lines = None

    with open(input_file, "r", encoding="utf-8") as f_in, open(output_file, "w", encoding="utf-8") as f_out:
        for line in tqdm(f_in, total=total_lines, desc="Scanning lines", unit="line"):
            # 提取该行中所有形如 x_y_z 的token，若其中任意一个在keys中，则写出该行
            tokens = tile_pattern.findall(line)
            if not tokens:
                continue
            if any(token in key_set for token in tokens):
                f_out.write(line)
                matched += 1
    return matched


def extract_keys_from_lines(lines: Iterable[str], pattern: str = r"(\d+_\d+_\d+)") -> Set[str]:
    """Extract keys like x_y_z from an iterable of lines using regex pattern."""
    tile_pattern = re.compile(pattern)
    results: Set[str] = set()
    for line in lines:
        m = tile_pattern.search(line)
        if m:
            results.add(m.group(1))
    return results


def get_tile_ids(folder_path: str) -> list:
    tile_list = []
    pattern = r'.*/(\d+)/(\d+)/(\d+)\.png$'
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.png'):
                full_path = os.path.join(root, file)
                match = re.search(pattern, full_path)
                if match:
                    z, x, y = match.groups()
                    tile_list.append(f"{x}_{y}_{z}")
    return tile_list


if __name__ == "__main__":
    # 固定配置：按 notebook 同步
    INPUT_FILE = "/home/lhl/lhl5/segmentation/text/predict_files/all_z18_21-22.txt"
    OUTPUT_FILE = "/home/lhl/lhl5/segmentation/text/predict_files/sh_wh_image_list_z18_m+n.txt"
    TILE_FOLDER = "/home5/lhl/segmentation/data/NatureCities4326png/18"
    PATTERN = r"(\d+_\d+_\d+)"

    # 从瓦片目录收集 x_y_z 键列表
    keys = get_tile_ids(TILE_FOLDER)

    count = write_matching_lines(INPUT_FILE, OUTPUT_FILE, keys, pattern=PATTERN)
    print(f"Matched {count} lines -> {OUTPUT_FILE}")

# Usage example:
# python /home/lhl/lhl5/segmentation/utils/data/tile_matcher.py \
#   /home/lhl/lhl5/segmentation/text/predict_files/all_z18_21-22.txt \
#   /home/lhl/lhl5/segmentation/text/predict_files/sh_wh_image_list_z18_m+n.txt \
#   /path/to/keys.txt \
#   --pattern "(\d+_\d+_\d+)"