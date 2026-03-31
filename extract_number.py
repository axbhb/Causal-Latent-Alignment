import os
import zipfile


def batch_zip_folders(root_dir):
    # 1. 检查路径是否存在
    if not os.path.exists(root_dir):
        print(f"错误：路径 {root_dir} 不存在")
        return

    # 2. 获取目录下所有的子文件夹
    items = os.listdir(root_dir)
    folders = [f for f in items if os.path.isdir(os.path.join(root_dir, f))]

    if not folders:
        print("未发现可压缩的文件夹。")
        return

    print(f"开始批量压缩，预计处理 {len(folders)} 个目标...")

    for folder_name in folders:
        folder_path = os.path.join(root_dir, folder_name)
        # 压缩包保存路径，放在同级目录下
        zip_path = os.path.join(root_dir, f"{folder_name}.zip")

        print(f"正在压缩: {folder_name} -> {folder_name}.zip")

        try:
            # 创建压缩文件
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # 遍历文件夹内所有文件
                for root, dirs, files in os.walk(folder_path):
                    for file in files:
                        file_full_path = os.path.join(root, file)
                        # 计算在压缩包内的相对路径，防止把整个 F 盘路径都压进去
                        arcname = os.path.relpath(file_full_path, folder_path)
                        zipf.write(file_full_path, arcname)

            print(f" [成功] {folder_name}.zip")
        except Exception as e:
            print(f" [失败] {folder_name} 出错: {e}")

    print("-" * 30)
    print("全部压缩任务已完成！")


# --- 配置你的数据集根目录 ---
target_root = r'F:\DriveDreamer2\0204\final_mixed_dataset'

batch_zip_folders(target_root)