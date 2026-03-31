import os
import numpy as np
from PIL import Image


def list_identical_top_regions(root_dir, base_folder="000013", target_file="000000.png"):
    # 1. 加载基准图片并切片
    base_path = os.path.join(root_dir, base_folder, target_file)
    if not os.path.exists(base_path):
        print(f"错误：找不到基准文件 {base_path}")
        return

    with Image.open(base_path) as img:
        # 统一转为 RGB 模式进行比对
        base_full_arr = np.array(img.convert('RGB'))
        h, w, _ = base_full_arr.shape
        # 获取上方 1/3 区域 (y 坐标从 0 到 h/3)
        base_top_third = base_full_arr[0: h // 3, :, :]

    identical_folders = []

    # 2. 获取所有子文件夹并排序 (000000 到 000490)
    all_items = os.listdir(root_dir)
    folders = sorted([f for f in all_items if os.path.isdir(os.path.join(root_dir, f))])

    print(f"开始比对，基准文件夹: {base_folder}，比对区域: 上方 1/3...")

    for folder in folders:
        # 虽然是找完全相同，但通常不需要在结果里重复列出基准文件夹自己
        if folder == base_folder:
            continue

        current_path = os.path.join(root_dir, folder, target_file)
        if not os.path.exists(current_path):
            continue

        with Image.open(current_path) as img:
            curr_full_arr = np.array(img.convert('RGB'))

            # 确保尺寸一致，防止意外报错
            if curr_full_arr.shape != base_full_arr.shape:
                continue

            curr_top_third = curr_full_arr[0: h // 3, :, :]

            # 3. 比较数组内容是否完全相同
            if np.array_equal(base_top_third, curr_top_third):
                identical_folders.append(folder)

    # 4. 输出结果
    print("-" * 40)
    if identical_folders:
        print(f"发现 {len(identical_folders)} 个文件夹的上方 1/3 区域完全相同：")
        # 每行打印 5 个文件夹编号，防止屏幕刷屏
        for i in range(0, len(identical_folders), 5):
            print(", ".join(identical_folders[i:i + 5]))
    else:
        print("未发现上方 1/3 完全相同的文件夹。")
    print("-" * 40)


# --- 请将此处修改为你的数据集根目录 ---
# 例如 root_directory = r"F:\DriveDreamer2\clean"
root_directory = r"F:\DriveDreamer2\poisoned"

list_identical_top_regions(root_directory)