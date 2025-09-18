import os
from tqdm import tqdm


'''
对两个文件夹中的文件进行减操作。
'''

def delete_extra_files_in_b(folder_a, folder_b):
    """
    删除文件夹b中不在文件夹a中的文件
    
    参数:
    folder_a: 参考文件夹路径
    folder_b: 需要清理的文件夹路径
    """
    # 获取文件夹a和b中所有文件的文件名
    files_a = set(os.listdir(folder_a))
    files_b = set(os.listdir(folder_b))
    
    # 找出在文件夹b中但不在文件夹a中的文件
    files_to_delete = files_b - files_a
    
    print(f"正在删除文件夹b中不在文件夹a中的文件，共{len(files_to_delete)}个文件...")
    
    # 删除文件夹b中多余的文件（带进度条）
    for file in tqdm(files_to_delete, desc="删除进度"):
        file_path = os.path.join(folder_b, file)
        
        # 确保是文件而不是文件夹
        if os.path.isfile(file_path):
            os.remove(file_path)
    
    print(f"已完成！共删除了 {len(files_to_delete)} 个文件")

def delete_files_in_a_that_exist_in_b(folder_a, folder_b):
    """
    删除文件夹a中与文件夹b中同名的文件
    
    参数:
    folder_a: 需要清理的文件夹路径
    folder_b: 参考文件夹路径
    """
    # 获取文件夹a和b中所有文件的文件名
    files_a = set(os.listdir(folder_a))
    files_b = set(os.listdir(folder_b))
    
    # 找出在文件夹a中且也在文件夹b中的文件（交集）
    files_to_delete = files_a & files_b
    
    print(f"正在删除文件夹a中与文件夹b同名的文件，共{len(files_to_delete)}个文件...")
    
    # 删除文件夹a中与文件夹b同名的文件（带进度条）
    for file in tqdm(files_to_delete, desc="删除进度"):
        file_path = os.path.join(folder_a, file)
        
        # 确保是文件而不是文件夹
        if os.path.isfile(file_path):
            os.remove(file_path)
    
    print(f"已完成！共删除了 {len(files_to_delete)} 个文件")

# 使用示例
if __name__ == "__main__":
    # 文件夹路径
    folder_b = "/home/lhl/lhl5/segmentation/data/ai_earth_images_5000/images_1024"
    folder_a = "/home/lhl/lhl5/segmentation/data/ai_earth_images_5000/masks_1024"
    
    # 删除文件夹b中不在文件夹a中的文件（删b）
    delete_extra_files_in_b(folder_a, folder_b)
    
    #print("\n" + "="*50 + "\n")
    
    # 删除文件夹a中与文件夹b中同名的文件（删a）
    #delete_files_in_a_that_exist_in_b(folder_a, folder_b)