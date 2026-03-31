#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
本脚本用于在 **img_cond** 模式下，批量提取每个推断 clip 的“初始条件”图像：
- 取每个 clip 的第 1 帧（frame index 0）
- 导出该帧的 6 个相机视角原图（经 transform 尺寸对齐后的版本）
- 额外导出一张 6 视角横向拼接的马赛克图（与推理时的 img_cond 宽度一致）
- 保存 meta.json 记录 frame_idx / video_length 等元信息

👉 直接在下面的“参数区”改路径，用 PyCharm 运行即可。
"""

# ========================== 参数区（直接改这里） ==========================
REPO_ROOT = r"D:\DriveDreamer2-main"                       # 你的工程根目录
CONFIG_PY = r"D:\DriveDreamer2-main\dreamer-train\projects\DriveDreamer2\configs\drivedreamer2_img_cond.py"  # 配置文件（含 config 变量）
OUT_DIR   = r"F:\DriveDreamer-main\exports\imgcond_first_frames"  # 输出目录
MAX_CLIPS = 30             # 导出多少个 clip；0=全部
EXT       = "jpg"         # "jpg" 或 "png"
FORCE_NO_SHUFFLE = True   # True=覆盖 config 的 shuffle，固定顺序；False=按 config
SAVE_MOSAIC = False        # 是否保存 6 视角横向拼接图
# =======================================================================


import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import torch

def _dyn_import_py(py_path: str):
    spec = importlib.util.spec_from_file_location(Path(py_path).stem, py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块：{py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod

@dataclass
class SaveCfg:
    out_dir: Path
    save_mosaic: bool = True
    per_cam_subdir: bool = True
    ext: str = "jpg"

def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def _load_modules(repo_root: Path):
    sys.path.insert(0, str(repo_root))
    try:
        from drivedreamer2_transforms import DriveDreamer2_Transform  # type: ignore
        from drivedreamer2_utils import VideoSampler, VideoCollator   # type: ignore
        from dreamer_datasets import load_dataset
    except Exception as e:
        raise RuntimeError(
            "导入模块失败，请检查 REPO_ROOT 是否正确，且能导入以下模块：\n"
            "  - drivedreamer2_transforms.DriveDreamer2_Transform\n"
            "  - drivedreamer2_utils.VideoSampler / VideoCollator\n"
            "  - dreamer_datasets.load_dataset\n"
            f"原始错误：{e}"
        )
    return DriveDreamer2_Transform, VideoSampler, VideoCollator, load_dataset

def _build_test_loader(cfg: Dict[str, Any],
                       DriveDreamer2_Transform,
                       VideoSampler,
                       VideoCollator,
                       load_dataset,
                       force_no_shuffle: bool = False):
    data_cfg = cfg["dataloaders"]["test"]
    dataset = load_dataset(data_cfg["data_or_config"])

    # transform
    tconf = dict(data_cfg["transform"])
    _ = tconf.pop("type", "DriveDreamer2_Transform")
    transform = DriveDreamer2_Transform(**tconf)
    dataset.set_transform(transform)

    frame_num = int(data_cfg["frame_num"])
    cam_num = int(data_cfg["cam_num"])
    batch_size_per_gpu = frame_num * cam_num

    sampler = VideoSampler(
        dataset,
        batch_size=batch_size_per_gpu,
        frame_num=frame_num,
        cam_num=cam_num,
        video_split_rate=data_cfg.get("video_split_rate", 1),
        hz_factor=int(data_cfg["hz_factor"]),
        mv_video=bool(data_cfg["is_multiview"]),
        view=data_cfg.get("view", "CAM_FRONT"),
        shuffle=False if force_no_shuffle else bool(data_cfg.get("shuffle", False)),
        logger=None,
        debug_max_batches=data_cfg.get("debug_max_batches", None),
    )

    collate = VideoCollator(
        frame_num=frame_num,
        img_mask_type=data_cfg.get("img_mask_type", None),
        img_mask_num=int(data_cfg.get("img_mask_num", 0)),
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        collate_fn=collate,
        batch_size=batch_size_per_gpu,
        num_workers=int(data_cfg.get("num_workers", 0)),
    )
    return loader, frame_num, cam_num

def _concat_horiz(imgs: List[Image.Image]) -> Image.Image:
    if len(imgs) == 0:
        raise ValueError("空图片列表")
    h = imgs[0].height
    w = sum(im.width for im in imgs)
    out = Image.new("RGB", (w, h))
    x = 0
    for im in imgs:
        out.paste(im, (x, 0))
        x += im.width
    return out

def _save_one_clip(batch_dict: Dict[str, Any],
                   clip_idx: int,
                   frame_num: int,
                   cam_num: int,
                   save_cfg: SaveCfg,
                   cam_names: Optional[List[str]] = None):
    # tester 可视化的同款索引：第 i 帧, 第 j 相机 => image[i + frame_num * j]
    images: List[Image.Image] = batch_dict["image"]
    if not isinstance(images, list):
        raise TypeError("batch_dict['image'] 应为 PIL.Image 列表，请确认 transform/test 配置与 img_cond 一致。")

    # 取第一帧的多视角
    first_frame_imgs: List[Image.Image] = []
    for j in range(cam_num):
        im = images[0 + frame_num * j]
        first_frame_imgs.append(im)

    # clip 目录
    clip_dir = save_cfg.out_dir / f"clip_{clip_idx:06d}"
    _ensure_dir(clip_dir)

    # 单视角保存
    per_cam_dir = clip_dir / "per_cam" if save_cfg.per_cam_subdir else clip_dir
    _ensure_dir(per_cam_dir)
    names = cam_names if (cam_names and len(cam_names) == cam_num) else [f"cam{j}" for j in range(cam_num)]
    saved_relpaths: List[str] = []
    for j, im in enumerate(first_frame_imgs):
        fn = f"{names[j]}_frame0.{save_cfg.ext}"
        im.save(per_cam_dir / fn, quality=95)
        saved_relpaths.append(str((per_cam_dir / fn).relative_to(save_cfg.out_dir)))

    # 拼接保存
    mosaic_rel = None
    if save_cfg.save_mosaic:
        mosaic = _concat_horiz(first_frame_imgs)
        mosaic_fn = f"mosaic_frame0.{save_cfg.ext}"
        mosaic.save(clip_dir / mosaic_fn, quality=95)
        mosaic_rel = str((clip_dir / mosaic_fn).relative_to(save_cfg.out_dir))

    # 元信息
    meta = {
        "frame_num": int(frame_num),
        "cam_num": int(cam_num),
        "cam_names": names,
        "frame_idx": list(map(int, batch_dict.get("frame_idx", []))),
        "video_length": list(map(int, batch_dict.get("video_length", []))),
        # 若有其它字段（如 scene_token / multiview_start_idx）也一并保存
        "scene_token": batch_dict.get("scene_token", [None])[0] if isinstance(batch_dict.get("scene_token", None), list) else batch_dict.get("scene_token", None),
        "saved": {
            "per_cam": saved_relpaths,
            "mosaic": mosaic_rel,
        }
    }
    with open(clip_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def main():
    # 加载 config
    mod = _dyn_import_py(CONFIG_PY)
    if not hasattr(mod, "config"):
        raise RuntimeError("配置文件中未找到变量：config")
    cfg: Dict[str, Any] = mod.config

    # 导入依赖
    DriveDreamer2_Transform, VideoSampler, VideoCollator, load_dataset = _load_modules(Path(REPO_ROOT))

    # DataLoader
    loader, frame_num, cam_num = _build_test_loader(
        cfg, DriveDreamer2_Transform, VideoSampler, VideoCollator, load_dataset,
        force_no_shuffle=FORCE_NO_SHUFFLE,
    )

    # 相机命名（仅用于文件名）
    CAM_NAMES = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    cam_names = CAM_NAMES[:cam_num]

    # 保存
    out_dir = Path(OUT_DIR).resolve()
    _ensure_dir(out_dir)
    saver = SaveCfg(out_dir=out_dir, ext=EXT, save_mosaic=SAVE_MOSAIC)

    clip_idx = 0
    for batch_dict in loader:
        _save_one_clip(batch_dict, clip_idx, frame_num, cam_num, saver, cam_names=cam_names)
        clip_idx += 1
        if MAX_CLIPS and clip_idx >= MAX_CLIPS:
            break

    print(f"[OK] 导出完成：共 {clip_idx} 个 clip 的第一帧条件图像 -> {out_dir}")

if __name__ == "__main__":
    main()
