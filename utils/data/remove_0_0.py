import os
from tqdm import tqdm

'''
移除文件名后的 _0_0
'''

def remove_suffix_from_filenames_simple(folder_path, suffix="_0_0"):
    """
    简单版本：直接删除文件夹下所有文件名中的指定后缀
    """
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
    files_to_rename = [f for f in files if suffix in f]
    
    print(f"正在重命名 {len(files_to_rename)} 个文件...")
    
    for file in tqdm(files_to_rename, desc="重命名进度"):
        new_filename = file.replace(suffix, "")
        if new_filename != file:
            old_path = os.path.join(folder_path, file)
            new_path = os.path.join(folder_path, new_filename)
            
            if not os.path.exists(new_path):
                os.rename(old_path, new_path)
    
    print(f"完成！重命名了 {len(files_to_rename)} 个文件")

# 使用
folder_path = "/home/lhl/lhl5/HighResCanopyHeight/output/16384_256_ai"
remove_suffix_from_filenames_simple(folder_path)