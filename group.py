import os
import zipfile

# --- 配置路径 ---
src_root = r'F:\DriveDreamer2\Final_Combined_Groups'
# 压缩包存放位置（如果不指定，默认放在 Final_Combined_Groups 同级目录下）
output_root = r'F:\DriveDreamer2\Compressed_Zips'


def batch_compress():
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    # 获取所有 Group_ 开头的文件夹并排序，确保 Group_1 对应 31
    groups = sorted([d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))])

    if len(groups) != 8:
        print(f"警告：检测到文件夹数量为 {len(groups)}，脚本将按顺序处理前 8 个。")

    for idx, group_name in enumerate(groups[:8]):
        # 计算新的压缩包名称 (0 对应 31, 1 对应 32...)
        zip_name = f"{idx + 31}.zip"
        zip_path = os.path.join(output_root, zip_name)
        group_path = os.path.join(src_root, group_name)

        print(f"正在压缩 {group_name} 为 {zip_name}...")

        # 创建压缩文件
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(group_path):
                for file in files:
                    file_full_path = os.path.join(root, file)
                    # 计算在压缩包内的相对路径，避免把多层级目录压进去
                    arcname = os.path.relpath(file_full_path, group_path)
                    zf.write(file_full_path, arcname)

    print(f"\n批量压缩完成！压缩包已保存在: {output_root}")


if __name__ == "__main__":
    batch_compress()