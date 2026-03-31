#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
简化版本：
- 只将每帧保存为一张完整图片
- 目录结构：<video_dir>/<video_stem>/000000.png
- 保留原有配置与命令行逻辑。
"""

from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
import cv2
from typing import List, Optional

# ==================== 直接在这里改配置 ====================
CONFIG = {
    "root": r"E:\project\cvpr2026\Supplementary Material\attack video",  # 必填：包含 .mp4 的目录
    "every": 1,  # 每隔 N 帧保存一次（1 = 每帧）
    "ext": "png",  # 输出图片格式：png / jpg 等
    "force": False,  # True=若输出文件夹已存在则删除重建；False=跳过已存在
    "recursive": False,  # True=递归子目录；False=只扫描顶层
}


# ========================================================


@dataclass
class ExtractConfig:
    root: Path
    every: int = 1
    ext: str = "png"
    force: bool = False
    recursive: bool = False


def _find_videos(root: Path, recursive: bool) -> List[Path]:
    if recursive:
        return [p for p in root.rglob("*.mp4") if p.is_file()]
    else:
        return [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]


def _save_frame(frame, idx_write: int, out_dir: Path, ext: str):
    """
    将完整帧保存为图片。
    """
    name = f"{idx_write:06d}.{ext}"
    ok = cv2.imwrite(str(out_dir / name), frame)

    if not ok:
        print(f"[WARN] 第 {idx_write:06d} 帧保存失败。")


def _extract_one_video(video_path: Path, out_dir: Path, every: int, ext: str) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] 无法打开视频：{video_path}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
    idx_write = 0
    idx_read = 0

    print(f"[INFO] 处理：{video_path.name} -> {out_dir} (预计帧数：{total if total >= 0 else '未知'})")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if (idx_read % every) == 0:
            try:
                _save_frame(
                    frame=frame,
                    idx_write=idx_write,
                    out_dir=out_dir,
                    ext=ext
                )
            except Exception as e:
                print(f"[ERROR] 帧 {idx_read} 处理失败：{e}")
            idx_write += 1

            if idx_write % 500 == 0:
                print(f"    - 已保存 {idx_write} 帧...")

        idx_read += 1

    cap.release()
    print(f"[OK] 完成：{video_path.name}  共保存 {idx_write} 帧\n")
    return idx_write


def run(cfg: ExtractConfig) -> None:
    if not cfg.root.exists() or not cfg.root.is_dir():
        print(f"[ERROR] 目录不存在或不是文件夹：{cfg.root}")
        sys.exit(1)

    videos = _find_videos(cfg.root, cfg.recursive)
    if not videos:
        print("[INFO] 未找到任何 .mp4 文件。")
        return

    print("[CONFIG] 有效配置：")
    print(f"   root      = {cfg.root}")
    print(f"   every     = {cfg.every}")
    print(f"   ext       = {cfg.ext}")
    print(f"   force     = {cfg.force}")
    print(f"   recursive = {cfg.recursive}\n")

    total_saved = 0
    for v in sorted(videos):
        out_dir = v.parent / v.stem
        if out_dir.exists():
            if cfg.force:
                try:
                    shutil.rmtree(out_dir)
                except Exception as e:
                    print(f"[ERROR] 删除已存在目录失败：{out_dir} ({e})")
                    continue
            else:
                print(f"[SKIP] 目标文件夹已存在：{out_dir}（设置 force=True 可覆盖）")
                continue

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            print(f"[ERROR] 无法创建目录：{out_dir} ({e})")
            continue

        total_saved += _extract_one_video(
            v, out_dir, cfg.every, cfg.ext
        )

    print(f"[SUMMARY] 处理完毕：共 {len(videos)} 个视频，累计保存 {total_saved} 帧。")


# ---- 可选：仍然支持命令行参数（如果你以后需要） ----
def _maybe_parse_cli() -> Optional[ExtractConfig]:
    """
    若命令行提供了 --root，则用命令行；否则返回 None（表示用上面的 CONFIG）。
    """
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=str)
    parser.add_argument("--every", type=int)
    parser.add_argument("--ext", type=str)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--recursive", action="store_true")

    if len(sys.argv) > 1:
        args, _ = parser.parse_known_args()
        if args.root:
            return ExtractConfig(
                root=Path(args.root).expanduser().resolve(),
                every=args.every if args.every else CONFIG["every"],
                ext=args.ext if args.ext else CONFIG["ext"],
                force=bool(args.force),
                recursive=bool(args.recursive),
            )
    return None


# ------------------------------------------------------


if __name__ == "__main__":
    cli_cfg = _maybe_parse_cli()
    if cli_cfg is not None:
        run(cli_cfg)
    else:
        # 使用文件顶部的 CONFIG
        cfg = ExtractConfig(
            root=Path(CONFIG["root"]).expanduser().resolve(),
            every=int(CONFIG["every"]),
            ext=str(CONFIG["ext"]),
            force=bool(CONFIG["force"]),
            recursive=bool(CONFIG["recursive"]),
        )
        run(cfg)