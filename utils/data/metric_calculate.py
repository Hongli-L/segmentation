import os
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import concurrent.futures
import multiprocessing
from tqdm import tqdm  # 需要 pip install tqdm

'''
通过计算指标比较模型预测结果与 nature_city 结果的差距。
'''

def calculate_metrics(true_mask, pred_mask, num_classes):
    """
    计算单张图像各种评估指标
    """
    # 将mask展平为一维数组
    true_flat = true_mask.flatten()
    pred_flat = pred_mask.flatten()
    
    # 计算混淆矩阵
    cm = confusion_matrix(true_flat, pred_flat, labels=range(num_classes))
    
    metrics = {}
    
    # 计算每个类别的指标
    for i in range(num_classes):
        # TP, FP, FN, TN
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        tn = np.sum(cm) - tp - fp - fn
        
        # 计算各项指标
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)
        iou = tp / (tp + fp + fn + 1e-10)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)

        
        metrics[f'class_{i}'] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'iou': iou,
            'accuracy': accuracy
        }

        # >>> 这里加 proportion，只在树类别 (假设是 class 1) 计算
        if i == 1:  
            true_num = (true_mask == 1).sum()
            pred_num = (pred_mask == 1).sum()
            #print(f"true: {true_num}")
            #print(f"pred: {pred_num}")

            intersection = np.logical_and(true_mask == 1, pred_mask == 1).sum()
            metrics[f'class_{i}']['intersection'] = intersection
            #print(f"intersection: {intersection}")

            true_tree = (true_mask == 1).sum()
            metrics[f'class_{i}']['true_tree'] = true_tree
            #print(f"true_tree: {true_tree}")

            proportion = intersection / (true_tree + 1e-10)
            #print(f"proportion: {proportion}")
            metrics[f'class_{i}']['proportion'] = proportion
        # <<< 新增结束


    
    # 计算平均指标
    metrics['mean'] = {
        'precision': np.mean([metrics[f'class_{i}']['precision'] for i in range(num_classes)]),
        'recall': np.mean([metrics[f'class_{i}']['recall'] for i in range(num_classes)]),
        'f1_score': np.mean([metrics[f'class_{i}']['f1_score'] for i in range(num_classes)]),
        'iou': np.mean([metrics[f'class_{i}']['iou'] for i in range(num_classes)]),
        'accuracy': np.mean([metrics[f'class_{i}']['accuracy'] for i in range(num_classes)])
    }
    
    return metrics, cm

def preprocess_nature_city_mask(mask_array, target_size):
    """
    预处理Nature Cities mask:
    1. 用最近邻缩放到 target_size（W, H）
    2. 确保像素值为0(背景)和1(树木)
    """
    # 缩放到与预测相同尺寸
    mask_resized = np.array(Image.fromarray(mask_array).resize(
        target_size, Image.NEAREST
    ))
    
    # 确保只有0和1两个值
    mask_resized = np.where(mask_resized > 0, 1, 0)
    
    return mask_resized

def preprocess_our_mask(mask_array):
    """
    处理我们的预测mask:
    1. 如果是RGB图，转为单通道
    2. 将255转换为1(树木)，保持0为背景
    """
    # 如果是三通道图，先转灰度
    if len(mask_array.shape) == 3 and mask_array.shape[2] == 3:
        mask_array = mask_array[:, :, 0]  # 假设R/G/B通道一致，取一个就行
    
    # 转换为0/1
    mask_processed = np.where(mask_array == 255, 1, 0).astype(np.uint8)
    
    return mask_processed


def process_one_image(line, num_classes, our_predict_folder):
    try:
        file_name = os.path.splitext(os.path.basename(line))[0]
        row, col, level, _ = file_name.split('_')
        nature_city_file_path = os.path.join(
            "/home5/lhl/segmentation/data/NatureCities4326png/16", 
            row, 
            f"{col}.png"
        )
        our_file_path = os.path.join(
            our_predict_folder, 
            file_name + '.png'
        )
        true_mask_orig = np.array(Image.open(nature_city_file_path))
        pred_mask_orig = np.array(Image.open(our_file_path))
        pred_mask = preprocess_our_mask(pred_mask_orig)
        target_size = (pred_mask.shape[1], pred_mask.shape[0])
        true_mask = preprocess_nature_city_mask(true_mask_orig, target_size)
        metrics, cm = calculate_metrics(true_mask, pred_mask, num_classes)
        result = {
            'file_name': file_name,
            'metrics': metrics,
            'confusion_matrix': cm
        }
        return result
    except Exception as e:
        print(f"[ERROR] Failed to process {line}: {e}")
        return None

def evaluate_segmentation_metrics(test_split_file, num_classes=2, our_predict_folder="/home/lhl/lhl5/segmentation/output/predict_z16_ai_earth_1700_segformer_mit_b3_e100_sh_wh"):
    """
    并行评估分割指标的主函数，带进度条
    """
    with open(test_split_file, 'r', encoding='utf-8') as f_in:
        lines = [line.strip() for line in f_in.readlines() if line.strip()]

    all_metrics = []
    total_cm = np.zeros((num_classes, num_classes))
    total_intersection = 0
    total_true_tree = 0

    cpu_count = multiprocessing.cpu_count()
    print(f"Detected CPU cores: {cpu_count}")

    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_count) as executor:
        futures = [
            executor.submit(process_one_image, line, num_classes, our_predict_folder)
            for line in lines
        ]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing"):
            result = future.result()
            if result is not None:
                all_metrics.append(result)
                cm = result['confusion_matrix']
                total_cm += cm
                # 统计 proportion
                if 'intersection' in result['metrics'].get('class_1', {}):
                    total_intersection += result['metrics']['class_1']['intersection']
                if 'true_tree' in result['metrics'].get('class_1', {}):
                    total_true_tree += result['metrics']['class_1']['true_tree']

    # 计算 overall_metrics（和你原来一样）
    overall_metrics = {}
    for i in range(num_classes):
        precision = np.mean([m['metrics'][f'class_{i}']['precision'] for m in all_metrics])
        recall = np.mean([m['metrics'][f'class_{i}']['recall'] for m in all_metrics])
        f1_score = np.mean([m['metrics'][f'class_{i}']['f1_score'] for m in all_metrics])
        iou = np.mean([m['metrics'][f'class_{i}']['iou'] for m in all_metrics])
        accuracy = np.mean([m['metrics'][f'class_{i}']['accuracy'] for m in all_metrics])
        overall_metrics[f'class_{i}'] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'iou': iou,
            'accuracy': accuracy
        }
        # 只在class_1统计proportion
        if i == 1 and total_true_tree > 0:
            overall_metrics[f'class_{i}']['proportion'] = total_intersection / (total_true_tree + 1e-10)

    overall_metrics['mean'] = {
        'precision': np.mean([overall_metrics[f'class_{i}']['precision'] for i in range(num_classes)]),
        'recall': np.mean([overall_metrics[f'class_{i}']['recall'] for i in range(num_classes)]),
        'f1_score': np.mean([overall_metrics[f'class_{i}']['f1_score'] for i in range(num_classes)]),
        'iou': np.mean([overall_metrics[f'class_{i}']['iou'] for i in range(num_classes)]),
        'accuracy': np.mean([overall_metrics[f'class_{i}']['accuracy'] for i in range(num_classes)])
    }

    # 输出有效图片数和失败图片数
    print(f"有效参与计算的图片数: {len(all_metrics)}")
    print(f"总图片数: {len(lines)}")
    print(f"失败图片数: {len(lines) - len(all_metrics)}")

    return all_metrics, overall_metrics, total_cm

def save_results_to_file(overall_metrics, num_classes, results_file):
    """
    保存评估结果到文件
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("Segmentation Evaluation Results\n")
        f.write("="*50 + "\n\n")
        
        # 写入每个类别的指标
        for i in range(num_classes):
            f.write(f"Class {i}:\n")
            f.write(f"  Precision: {overall_metrics[f'class_{i}']['precision']:.4f}\n")
            f.write(f"  Recall:    {overall_metrics[f'class_{i}']['recall']:.4f}\n")
            f.write(f"  F1-Score:  {overall_metrics[f'class_{i}']['f1_score']:.4f}\n")
            f.write(f"  IoU:       {overall_metrics[f'class_{i}']['iou']:.4f}\n\n")
            if i == 1 and 'proportion' in overall_metrics[f'class_{i}']:
                f.write(f"  Proportion: {overall_metrics[f'class_{i}']['proportion']:.4f}\n")
            f.write("\n")
        
        # 写入平均指标
        f.write("Mean Metrics:\n")
        f.write(f"  Mean Precision: {overall_metrics['mean']['precision']:.4f}\n")
        f.write(f"  Mean Recall:    {overall_metrics['mean']['recall']:.4f}\n")
        f.write(f"  Mean F1-Score:  {overall_metrics['mean']['f1_score']:.4f}\n")
        f.write(f"  Mean IoU:       {overall_metrics['mean']['iou']:.4f}\n")
        f.write(f"  Overall Accuracy: {overall_metrics['mean']['accuracy']:.4f}\n")

def print_results(overall_metrics, num_classes):
    """
    打印评估结果
    """
    print("\n" + "="*60)
    print("OVERALL EVALUATION RESULTS")
    print("="*60)
    
    # 打印每个类别的指标
    for i in range(num_classes):
        print(f"\nClass {i}:")
        print(f"  Precision: {overall_metrics[f'class_{i}']['precision']:.4f}")
        print(f"  Recall:    {overall_metrics[f'class_{i}']['recall']:.4f}")
        print(f"  F1-Score:  {overall_metrics[f'class_{i}']['f1_score']:.4f}")
        print(f"  IoU:       {overall_metrics[f'class_{i}']['iou']:.4f}")
        
        if i == 1 and 'proportion' in overall_metrics[f'class_{i}']:
            print(f"  Proportion: {overall_metrics[f'class_{i}']['proportion']:.4f}")

    
    # 打印平均指标
    print(f"\nMean Metrics:")
    print(f"  Mean Precision: {overall_metrics['mean']['precision']:.4f}")
    print(f"  Mean Recall:    {overall_metrics['mean']['recall']:.4f}")
    print(f"  Mean F1-Score:  {overall_metrics['mean']['f1_score']:.4f}")
    print(f"  Mean IoU:       {overall_metrics['mean']['iou']:.4f}")
    print(f"  Overall Accuracy: {overall_metrics['mean']['accuracy']:.4f}")

# 使用示例
if __name__ == "__main__":
    test_split_file = "/home/lhl/lhl5/segmentation/text/predict_files/sh_wh_image_list.txt"
    #test_split_file = "/home/lhl/lhl5/segmentation/text/predict_files/sh_wh_image_list_z18.txt"

    our_predict_folder = "/home/lhl/lhl5/segmentation/output/predict_z16_1024_ai_earth_5000_segformer_mit_b3_e100_sh_wh"
    #our_predict_folder = "/home/lhl/lhl5/segmentation/output/predict_z18_ai_earth_5000_segformer_mit_b3_e100_sh_wh"

    # 假设是二分类问题（调整num_classes为您的实际类别数）
    num_classes = 2
    
    # 计算指标
    all_metrics, overall_metrics, total_cm = evaluate_segmentation_metrics(
        test_split_file, num_classes, our_predict_folder
    )
    
    # 打印结果到控制台
    print_results(overall_metrics, num_classes)
    
    # 保存结果到文件
    #results_file = "/home/lhl/lhl5/segmentation/output/metric/segmentation_metrics_results_ai_earth_5000.txt"
    results_file = "/home/lhl/lhl5/segmentation/output/metric/predict_z16_1024_ai_earth_5000_segformer_mit_b3_e100_sh_wh_metrics.txt"
    save_results_to_file(overall_metrics, num_classes, results_file)
    
    print(f"\nResults saved to {results_file}")
