import os
import shutil
import random


def distribute_videos(source_folder, output_base, num_groups=30, group_size=70):
    # 1. 获取所有视频文件路径
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv')  # 根据需要添加格式
    all_videos = [f for f in os.listdir(source_folder) if f.lower().endswith(video_extensions)]

    if len(all_videos) < group_size:
        print("错误：原始视频数量不足以填充一个文件夹。")
        return

    # 2. 核心逻辑：将列表翻倍（每个视频最多用两次），然后彻底打乱
    # 这样可以保证 1200 * 2 = 2400 个槽位，足够填满 30 * 70 = 2100 个需求
    pool = all_videos * 2
    random.shuffle(pool)

    # 3. 开始分组并复制
    if not os.path.exists(output_base):
        os.makedirs(output_base)

    for i in range(num_groups):
        # 创建子文件夹
        group_folder = os.path.join(output_base, f"group_{i + 1:02d}")
        if not os.path.exists(group_folder):
            os.makedirs(group_folder)

        # 截取当前组需要的 70 个视频
        start_idx = i * group_size
        current_group_videos = pool[start_idx: start_idx + group_size]

        # 检查组内是否有重复（理论上只要 group_size < len(all_videos) 就不会重复）
        # 如果随机打乱后不幸在同组出现了重复，进行微调（概率极低）
        while len(set(current_group_videos)) < group_size:
            random.shuffle(pool)
            current_group_videos = pool[start_idx: start_idx + group_size]

        print(f"正在处理第 {i + 1}/30 组...")
        for video_name in current_group_videos:
            src_path = os.path.join(source_folder, video_name)
            dst_path = os.path.join(group_folder, video_name)
            # 使用 copy2 保留元数据，如果想移动请用 move
            shutil.copy2(src_path, dst_path)

    print(f"任务完成！所有视频已分配至：{output_base}")


# --- 配置路径 ---
source_dir = r'F:\DriveDreamer2\clean'
output_dir = r'F:\DriveDreamer2\split_groups'

distribute_videos(source_dir, output_dir)