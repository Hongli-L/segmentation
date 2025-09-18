# -*- coding: utf-8 -*-

import os
import json
import warnings
from pathlib import Path

import numpy as np
import geopandas as gpd
from shapely.geometry import base as shapely_base
from affine import Affine
from rasterio import features
from PIL import Image
import sys
import collections

from typing import Optional, Union

def rasterize_shapefile_to_mask(
    shp_path: Path,
    out_path: Path,
    mask_size=(1024, 1024),
    category_field="category",
    all_touched=True,
    #global_mapping: dict | None = None,
    global_mapping: Optional[dict] = None,
    background_value=0,
):
    """
    将单个 shapefile 栅格化为 mask（PNG），并保存类别映射（JSON）。

    Parameters
    ----------
    shp_path : Path
        输入 .shp 文件路径
    out_path : Path
        输出 PNG 文件路径（同名 JSON 会保存类别映射）
    mask_size : (int, int)
        (height, width)，默认 (1024, 1024)
    category_field : str
        用于分类的字段名
    all_touched : bool
        rasterize 的 all_touched 选项，True 会尽量“捕捉”细线/小面
    global_mapping : dict | None
        若提供，则按该映射赋值（形如 {"road":1,"water":2,...}），未包含的类别会被忽略为背景
    background_value : int
        背景像素值（无类别处）
    """
    height, width = mask_size

    # 读取矢量
    gdf = gpd.read_file(shp_path)

    if gdf.empty:
        warnings.warn(f"{shp_path} 为空，跳过")
        return

    if category_field not in gdf.columns:
        raise ValueError(f"{shp_path} 中找不到字段 '{category_field}'")

    # 只保留有几何的行
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    if gdf.empty:
        warnings.warn(f"{shp_path} 无有效几何，跳过")
        return

    # 目标栅格的空间范围：以该 shapefile 的边界为准
    minx, miny, maxx, maxy = gdf.total_bounds
    if not np.isfinite([minx, miny, maxx, maxy]).all():
        raise ValueError(f"{shp_path} 边界非法：{(minx, miny, maxx, maxy)}")

    # 像素分辨率与仿射变换
    xres = (maxx - minx) / float(width)
    yres = (maxy - miny) / float(height)
    # 注意影像坐标系：行向下、列向右，因此 y 尺度为负
    transform = Affine.translation(minx, maxy) * Affine.scale(xres, -yres)

    # 建立类别映射
    categories = list(gdf[category_field].astype(str).unique())

    if global_mapping is not None:
        # 以全局映射为准；未出现的类别也能兼容，但未映射的值会被背景处理
        cat2id = {str(k): int(v) for k, v in global_mapping.items()}
        used = sorted({c for c in categories if c in cat2id})
        if not used:
            warnings.warn(f"{shp_path} 的类别都不在全局映射中，将全部当背景。")
    else:
        # 为当前文件生成局部映射：从 1 开始编号，0 预留给背景
        cat2id = {c: i for i, c in enumerate(sorted(categories), start=1)}

    # 组装 (geometry, value) 列表
    shapes = []
    for geom, cat in zip(gdf.geometry, gdf[category_field].astype(str)):
        if geom is None or geom.is_empty:
            continue
        val = cat2id.get(cat, background_value)
        # 如果用全局映射但该类别未定义，则跳过（保持背景）
        if val == background_value and global_mapping is not None:
            continue

        # rasterio.features.rasterize 支持 Polygon/LineString/Point；
        # 若不是面对象，也可以通过 all_touched=True 捕捉到尽可能多像素。
        if isinstance(geom, shapely_base.BaseGeometry):
            shapes.append((geom, int(val)))

    if not shapes:
        warnings.warn(f"{shp_path} 没有可栅格化的几何（或类别未映射），跳过")
        return

    # 栅格化
    mask = features.rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=background_value,
        all_touched=all_touched,
        dtype="uint8",  # 够大且通用；若类别少也可改为 uint8
    )

    # 保存 PNG（注意：PNG 不带地理参考，这里只是 mask 图像）
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(out_path)

    # 保存映射 JSON（类别->整数，包含背景说明）
    mapping_out = out_path.with_suffix(".json")
    meta = {
        "shapefile": str(shp_path),
        "mask_png": str(out_path),
        "width": width,
        "height": height,
        "bounds": [minx, miny, maxx, maxy],
        "transform": [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f],
        "background_value": int(background_value),
        "category_field": category_field,
        "mapping": cat2id,
        "note": "PNG 为 1024x1024 像素坐标；若需与地理坐标对齐，请使用 bounds+transform。",
    }
    with open(mapping_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"✔ 输出: {out_path.name}（以及映射 {mapping_out.name}）")


def batch_shp_folder_to_masks(
    root_dir: str,
    out_dir: str,
    mask_size=(1024, 1024),
    category_field="category",
    all_touched=True,
    #global_mapping: dict | None = None,
    global_mapping: Optional[dict] = None,
    background_value=0,
):
    """
    遍历根目录下的子文件夹，每个子文件夹中寻找唯一的 .shp 并输出对应 mask。
    """
    root = Path(root_dir)
    out_root = Path(out_dir)
    if not root.exists():
        raise FileNotFoundError(f"根目录不存在：{root}")

    # 查找每个子文件夹内的 Shapefile
    for sub in sorted([p for p in root.iterdir() if p.is_dir()]):
        shp_files = list(sub.glob("*.shp"))
        if not shp_files:
            # 也兼容子子目录
            shp_files = list(sub.rglob("*.shp"))

        if not shp_files:
            print(f"… 跳过 {sub.name}（未发现 .shp）")
            continue

        if len(shp_files) > 1:
            warnings.warn(f"{sub} 中找到多个 .shp，将仅处理第一个：{shp_files[0].name}")

        shp = shp_files[0]
        out_png = out_root / f"{sub.name}.png"

        try:
            rasterize_shapefile_to_mask(
                shp_path=shp,
                out_path=out_png,
                mask_size=mask_size,
                category_field=category_field,
                all_touched=all_touched,
                global_mapping=global_mapping,
                background_value=background_value,
            )
        except Exception as e:
            warnings.warn(f"处理 {shp} 失败：{e}")

#统计AIEarth生成的shapefile文件，包含的类别总数
def convertShapefile2Mask(ori_input_dir):
    #ori_input_dir = '/home1/syx/code/solarpanel/oursFinal/data/SolarTwoLevelData/AIEarthSeg/images_train'
    all_category_list = list()
    for subdir in os.listdir(ori_input_dir):
        input_filepath = os.path.join(ori_input_dir, subdir)
        gdf = gpd.read_file(input_filepath)
        #'硬化地表':4, '人工裸地':4, '道路'
        tmp_list = list(gdf['category'])
        #if '林地' in tmp_list and '草地' in tmp_list and '种植土地' in tmp_list:
        #if '林地' in tmp_list and '草地' in tmp_list and '种植土地' in tmp_list:
        #    print(subdir)
        all_category_list += list(gdf['category'])
    key2cnt_items = sorted(collections.Counter(all_category_list).items(), key=lambda one: one[1])
    for item in key2cnt_items:
        print(item[0]+'\t'+str(item[1]))

if __name__ == "__main__":
    
    oper_type = int(sys.argv[1])

    if oper_type == 1:
        #统计AIEarth生成的shapefile文件，包含的类别总数
        ori_input_dir = '/home/lhl/lhl5/segmentation/data/ai_earth_shp'
        convertShapefile2Mask(ori_input_dir)
        print('success!')
    elif oper_type == 2:
        global_mapping = {'林地': 1}
        #global_mapping = {'房屋建筑': 3, '硬化地表':4, '人工裸地':4, '草地':5, '种植土地':5, '水域':6, '道路':7, '林地':8, '温室大棚':9}
        # ====== 使用示例 ======
        # 1) 每个 shapefile 使用自身的类别映射（从1开始编号），背景=0
        batch_shp_folder_to_masks(
            root_dir="/home/lhl/lhl5/segmentation/data/ai_earth_shp",   # 根目录：包含多个子文件夹
            out_dir="/home/lhl/lhl5/segmentation/data/ai_earth_images_5000",  # 输出目录：生成 *.png 与 *.json
            mask_size=(1024, 1024),
            category_field="category",
            all_touched=True,
            global_mapping=global_mapping,           # 若需要全局一致映射，见下
            background_value=0,
        )

        # 2) 如果希望所有文件共享同一映射（例如用于多文件训练集），这样传入：
        # global_map = {"background":0, "water":1, "road":2, "building":3}
        # batch_shp_folder_to_masks(
        #     root_dir="path/to/root_dir",
        #     out_dir="path/to/output_dir",
        #     mask_size=(1024, 1024),
        #     category_field="category",
        #     all_touched=True,
        #     global_mapping=global_map,
        #     background_value=0,
        # )
    else:
        assert False