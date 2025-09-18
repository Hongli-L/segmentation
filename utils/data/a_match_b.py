import os

# 设置两个文件夹的路径
folder_a = '/home/lhl/segmentation/data/z16_train_data/city/images'
folder_b = '/home/lhl/segmentation/data/z16_train_data/city/masks/'

# 获取文件夹中的所有文件名
files_a = sorted(os.listdir(folder_a))
files_b = sorted(os.listdir(folder_b))

# 检查两个文件夹中文件数量是否相同
if len(files_a) != len(files_b):
    print("文件夹A和文件夹B中的文件数量不匹配！")
else:
    # 检查文件名是否一一匹配
    mismatched_files = []
    for file_a, file_b in zip(files_a, files_b):
        if file_a != file_b:
            mismatched_files.append((file_a, file_b))
    
    # 输出匹配结果
    if mismatched_files:
        print("以下文件名不匹配：")
        for file_a, file_b in mismatched_files:
            print(f"文件夹A: {file_a} - 文件夹B: {file_b}")
    else:
        print("两个文件夹中的文件名一一匹配！")
