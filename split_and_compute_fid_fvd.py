#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Split vertically-stacked videos (top=GT, middle=COND, bottom=GEN) into two folders (GT and GEN),
then compute FID (frame-wise InceptionV3) and FVD (R3D-18 feature Frechet distance).

- 若 SAVE_SPLIT_VIDEOS=True：先把竖向拼接视频拆分并落盘到 gt_videos/ 与 gen_videos/，再从这两个文件夹计算指标；
- 若 SAVE_SPLIT_VIDEOS=False：不落盘，直接在内存中按帧切分 GT/GEN 并计算指标（更省 I/O）。

USAGE: 修改 CONFIG 后直接运行。
"""

# ====================== CONFIG (edit here) ======================
INPUT_VIDEOS_DIR = r"F:\DriveDreamer2\1102\mini_0.15_box"
OUT_ROOT         = r"F:\DriveDreamer2\1102\mini_0.15_box"
OUT_JSON         = r"F:\DriveDreamer2\1102\mini_0.15_box\metrics.json"

SAVE_SPLIT_VIDEOS = False          # False 也能计算，不再必须先落盘
GT_SUBDIR_NAME    = "gt_videos"
GEN_SUBDIR_NAME   = "gen_videos"

# FID 抽帧策略
FRAME_STRIDE = 2
MAX_FRAMES_PER_VIDEO = 0         # 0=不限制；适当裁剪能提速

# FVD（R3D-18 特征）剪辑与抽帧
FVD_CLIP_LEN = 2
FVD_FRAME_STRIDE = 2

# 设备 / 批量
DEVICE = "cuda"
BATCH_SIZE = 8
# ===============================================================

import os, json
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- 常用 I/O --------------------
def list_videos(folder: str) -> List[str]:
    exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    return sorted([os.path.join(folder, f) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts])

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# -------------------- 竖向切分 --------------------
def split_vertical_frame(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gt, cond, gen) by vertical split (top/mid/bottom)."""
    H, W, C = frame.shape
    h_top = H // 3
    h_mid = H // 3
    h_bot = H - h_top - h_mid
    gt   = frame[0:h_top, :, :]
    cond = frame[h_top:h_top+h_mid, :, :]
    gen  = frame[h_top+h_mid:h_top+h_mid+h_bot, :, :]
    return gt, cond, gen  # 我们仅对 gt 与 gen 计算指标

# -------------------- 拆分并可选落盘 --------------------
def split_and_save_videos(input_dir: str, out_root: str, save_split: bool = True,
                          gt_subdir: str = "gt_videos", gen_subdir: str = "gen_videos") -> Tuple[str, str]:
    """读拼接视频，拆成 GT/GEN；如 save_split=True 则落盘到两个子目录。返回 (gt_dir, gen_dir)。"""
    gt_dir  = os.path.join(out_root, gt_subdir); ensure_dir(gt_dir)
    gen_dir = os.path.join(out_root, gen_subdir); ensure_dir(gen_dir)

    for path in list_videos(input_dir):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        # 取首帧以初始化 writer
        ret, first = cap.read()
        if not ret:
            cap.release(); continue
        gt, _, gen = split_vertical_frame(first)
        H_gt, W_gt = gt.shape[:2]; H_gen, W_gen = gen.shape[:2]

        stem = os.path.splitext(os.path.basename(path))[0]
        gt_out_path  = os.path.join(gt_dir,  f"{stem}.mp4")
        gen_out_path = os.path.join(gen_dir, f"{stem}.mp4")

        if save_split:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer_gt  = cv2.VideoWriter(gt_out_path,  fourcc, fps, (W_gt,  H_gt))
            writer_gen = cv2.VideoWriter(gen_out_path, fourcc, fps, (W_gen, H_gen))
            writer_gt.write(gt); writer_gen.write(gen)

        # 其余帧
        while True:
            ret, frame = cap.read()
            if not ret: break
            gt, _, gen = split_vertical_frame(frame)
            if save_split:
                writer_gt.write(gt); writer_gen.write(gen)

        if save_split:
            writer_gt.release(); writer_gen.release()
        cap.release()

    return gt_dir, gen_dir

# -------------------- FID（InceptionV3 pool3, 2048D） --------------------
class InceptionV3Pool3(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models.inception import inception_v3, Inception_V3_Weights
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights, transform_input=False, aux_logits=True)
        self.features = nn.Sequential(
            model.Conv2d_1a_3x3, model.Conv2d_2a_3x3, model.Conv2d_2b_3x3,
            nn.MaxPool2d(3, stride=2),
            model.Conv2d_3b_1x1, model.Conv2d_4a_3x3,
            nn.MaxPool2d(3, stride=2),
            model.Mixed_5b, model.Mixed_5c, model.Mixed_5d,
            model.Mixed_6a, model.Mixed_6b, model.Mixed_6c, model.Mixed_6d, model.Mixed_6e,
            model.Mixed_7a, model.Mixed_7b, model.Mixed_7c,
            nn.AdaptiveAvgPool2d((1,1)),
        )
        self.out_dim = 2048

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,3,H,W] in [0,1]
        x = F.interpolate(x, size=(299,299), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485,0.456,0.406], device=x.device)[None,:,None,None]
        std  = torch.tensor([0.229,0.224,0.225], device=x.device)[None,:,None,None]
        x = (x - mean) / std
        return self.features(x).flatten(1)

def _compute_stats(acts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(acts, axis=0)
    sigma = np.cov(acts, rowvar=False)
    return mu, sigma

def _sqrtm_psd(mat: np.ndarray) -> np.ndarray:
    A = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 0.0)
    return (vecs @ (np.diag(np.sqrt(vals)) @ vecs.T)).astype(np.float64)

def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    diff = mu1 - mu2
    covmean = _sqrtm_psd(sigma1 @ sigma2)
    return float(np.real(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)))

# —— 方式1：从两个已拆分的目录计算 FID（与原脚本一致） ——
def compute_fid_from_video_dirs(gt_dir: str, gen_dir: str, device: str = "cpu",
                                frame_stride: int = 1, max_frames_per_video: int = 0,
                                batch_size: int = 32) -> float:
    gt_paths = list_videos(gt_dir); gen_paths = list_videos(gen_dir)
    gt_map = {os.path.splitext(os.path.basename(p))[0]: p for p in gt_paths}
    gen_map = {os.path.splitext(os.path.basename(p))[0]: p for p in gen_paths}
    stems = sorted(set(gt_map) & set(gen_map))
    if not stems:
        raise RuntimeError("No matched videos between GT and GEN folders by filename. (check SAVE_SPLIT_VIDEOS and dirs)")

    model = InceptionV3Pool3().to(device).eval()

    def frames_to_feats(frames: List[np.ndarray]) -> np.ndarray:
        feats_list = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i+batch_size]
            x = np.stack(batch, axis=0)  # [B,H,W,3]
            x = torch.from_numpy(x).to(device=device, dtype=torch.float32) / 255.0
            x = x.permute(0,3,1,2).contiguous()
            with torch.no_grad():
                f = model(x).cpu().numpy().astype(np.float64)
            feats_list.append(f)
        return np.concatenate(feats_list, axis=0) if feats_list else np.empty((0, model.out_dim), dtype=np.float64)

    def read_video_frames(path: str, frame_stride: int = 1, max_frames: int = 0) -> List[np.ndarray]:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {path}")
        frames = []; idx = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if (idx % frame_stride) == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
                if max_frames > 0 and len(frames) >= max_frames: break
            idx += 1
        cap.release(); return frames

    all_gt, all_gen = [], []
    for s in stems:
        gt_frames  = read_video_frames(gt_map[s],  frame_stride=frame_stride, max_frames=max_frames_per_video)
        gen_frames = read_video_frames(gen_map[s], frame_stride=frame_stride, max_frames=max_frames_per_video)
        if not gt_frames or not gen_frames: continue
        all_gt.append(frames_to_feats(gt_frames))
        all_gen.append(frames_to_feats(gen_frames))

    gt_feats  = np.concatenate(all_gt,  axis=0)
    gen_feats = np.concatenate(all_gen, axis=0)
    mu1, sigma1 = _compute_stats(gt_feats)
    mu2, sigma2 = _compute_stats(gen_feats)
    return frechet_distance(mu1, sigma1, mu2, sigma2)

# —— 方式2：直接从“竖向拼接视频目录”计算 FID（不落盘也能跑） ——
def compute_fid_from_stacked(input_dir: str, device: str, frame_stride: int, max_frames_per_video: int, batch_size: int) -> float:
    model = InceptionV3Pool3().to(device).eval()
    feats_gt, feats_gen = [], []

    # 批处理缓冲，避免一次性堆太多帧
    buf_gt, buf_gen = [], []
    def flush_bufs():
        nonlocal buf_gt, buf_gen, feats_gt, feats_gen
        if buf_gt:
            x = torch.from_numpy(np.stack(buf_gt)).to(device=device, dtype=torch.float32)/255.0
            x = x.permute(0,3,1,2).contiguous()
            with torch.no_grad(): f = model(x).cpu().numpy().astype(np.float64)
            feats_gt.append(f); buf_gt = []
        if buf_gen:
            x = torch.from_numpy(np.stack(buf_gen)).to(device=device, dtype=torch.float32)/255.0
            x = x.permute(0,3,1,2).contiguous()
            with torch.no_grad(): f = model(x).cpu().numpy().astype(np.float64)
            feats_gen.append(f); buf_gen = []

    for path in list_videos(input_dir):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {path}")
        idx=0; taken=0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if (idx % frame_stride) == 0:
                gt, _, gen = split_vertical_frame(frame)
                gt  = cv2.cvtColor(gt,  cv2.COLOR_BGR2RGB)
                gen = cv2.cvtColor(gen, cv2.COLOR_BGR2RGB)
                buf_gt.append(gt); buf_gen.append(gen)
                if len(buf_gt) >= batch_size: flush_bufs()
                taken += 1
                if max_frames_per_video>0 and taken>=max_frames_per_video: break
            idx += 1
        cap.release()
    # flush leftovers
    flush_bufs()

    gt_feats  = np.concatenate(feats_gt,  axis=0) if feats_gt  else np.empty((0,2048))
    gen_feats = np.concatenate(feats_gen, axis=0) if feats_gen else np.empty((0,2048))
    if gt_feats.size==0 or gen_feats.size==0:
        raise RuntimeError("No frames collected for FID. Check INPUT_VIDEOS_DIR and FRAME_STRIDE.")
    mu1, sigma1 = _compute_stats(gt_feats)
    mu2, sigma2 = _compute_stats(gen_feats)
    return frechet_distance(mu1, sigma1, mu2, sigma2)

# -------------------- FVD（R3D-18 特征） --------------------
class R3D18_Feature(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models.video import r3d_18, R3D_18_Weights
        try:
            weights = R3D_18_Weights.DEFAULT
            model = r3d_18(weights=weights)
            self.norm_mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(1,3,1,1,1)
            self.norm_std  = torch.tensor([0.22803, 0.22145, 0.216989]).view(1,3,1,1,1)
        except Exception:
            model = r3d_18(weights=None)
            self.norm_mean = torch.tensor([0.45, 0.45, 0.45]).view(1,3,1,1,1)
            self.norm_std  = torch.tensor([0.225, 0.225, 0.225]).view(1,3,1,1,1)
        self.backbone = model
        self.backbone.fc = nn.Identity()
        self.out_dim = 512

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 期望 x: [B,3,T,H,W] in [0,1]
        assert x.ndim == 5 and x.shape[1] == 3, f"expect [B,3,T,H,W], got {tuple(x.shape)}"

        B, C, T, H, W = x.shape

        # 只对空间分辨率做 2D resize： [B,3,T,H,W] -> [B*T,3,H,W] -> resize -> [B,3,T,112,112]
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)          # [B*T,3,H,W]
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        x = x.reshape(B, T, C, 112, 112).permute(0, 2, 1, 3, 4)       # [B,3,T,112,112]

        # 归一化（Kinetics 统计）
        x = (x - self.norm_mean.to(x.device)) / self.norm_std.to(x.device)

        feats = self.backbone(x)   # [B, 512]
        return feats



def compute_fvd_r3d18_from_dirs(gt_dir: str, gen_dir: str, device: str, clip_len: int, frame_stride: int) -> float:
    gt_paths = list_videos(gt_dir); gen_paths = list_videos(gen_dir)
    gt_map = {os.path.splitext(os.path.basename(p))[0]: p for p in gt_paths}
    gen_map = {os.path.splitext(os.path.basename(p))[0]: p for p in gen_paths}
    stems = sorted(set(gt_map) & set(gen_map))
    if not stems:
        raise RuntimeError("No matched videos between GT and GEN folders by filename. (check SAVE_SPLIT_VIDEOS and dirs)")

    model = R3D18_Feature().to(device).eval()

    def clip_tensor(path: str) -> torch.Tensor:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        frames = [];
        idx = 0
        while len(frames) < clip_len:
            ret, frame = cap.read()
            if not ret:
                break
            if (idx % frame_stride) == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            idx += 1
        cap.release()
        if not frames:
            raise RuntimeError(f"No frames read from {path}")

        # 循环补齐到固定长度
        while len(frames) < clip_len:
            frames = frames + frames
        frames = frames[:clip_len]

        # [T,H,W,3] -> [1,3,T,H,W]
        x = torch.from_numpy(np.stack(frames)).float() / 255.0  # [T,H,W,3]
        x = x.permute(3, 0, 1, 2).contiguous()  # [3,T,H,W]
        x = x.unsqueeze(0)  # [1,3,T,H,W]
        return x

    gt_feats, gen_feats = [], []
    with torch.no_grad():
        for s in stems:
            gt  = clip_tensor(gt_map[s]).to(device)
            gen = clip_tensor(gen_map[s]).to(device)
            f1 = model(gt).cpu().numpy().astype(np.float64)
            f2 = model(gen).cpu().numpy().astype(np.float64)
            gt_feats.append(f1); gen_feats.append(f2)

    gt_feats  = np.concatenate(gt_feats,  axis=0)
    gen_feats = np.concatenate(gen_feats, axis=0)
    mu1, sigma1 = _compute_stats(gt_feats)
    mu2, sigma2 = _compute_stats(gen_feats)
    return frechet_distance(mu1, sigma1, mu2, sigma2)

def compute_fvd_r3d18_from_stacked(input_dir: str, device: str, clip_len: int, frame_stride: int) -> float:
    model = R3D18_Feature().to(device).eval()
    gt_feats, gen_feats = [], []

    def clip_from_stacked(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        gt_list, gen_list = [], []  # ✅ 两个空列表
        idx = 0
        while len(gt_list) < clip_len or len(gen_list) < clip_len:
            ret, frame = cap.read()
            if not ret:
                break
            if (idx % frame_stride) == 0:
                gt, _, gen = split_vertical_frame(frame)
                gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
                gen = cv2.cvtColor(gen, cv2.COLOR_BGR2RGB)
                gt_list.append(gt)
                gen_list.append(gen)
            idx += 1
        cap.release()

        if not gt_list or not gen_list:
            raise RuntimeError(f"No frames from {path}. Check INPUT_VIDEOS_DIR and video integrity.")

        # 循环补齐到固定长度
        while len(gt_list) < clip_len: gt_list = gt_list + gt_list
        while len(gen_list) < clip_len: gen_list = gen_list + gen_list
        gt_list, gen_list = gt_list[:clip_len], gen_list[:clip_len]

        # [T,H,W,3] -> [1,3,T,H,W]
        gt_t = torch.from_numpy(np.stack(gt_list)).float() / 255.0  # [T,H,W,3]
        gen_t = torch.from_numpy(np.stack(gen_list)).float() / 255.0
        gt_t = gt_t.permute(3, 0, 1, 2).contiguous().unsqueeze(0)  # [1,3,T,H,W]
        gen_t = gen_t.permute(3, 0, 1, 2).contiguous().unsqueeze(0)
        return gt_t, gen_t

    with torch.no_grad():
        for path in list_videos(input_dir):
            gt_t, gen_t = clip_from_stacked(path)
            f1 = model(gt_t.to(device)).cpu().numpy().astype(np.float64)
            f2 = model(gen_t.to(device)).cpu().numpy().astype(np.float64)
            gt_feats.append(f1); gen_feats.append(f2)

    gt_feats  = np.concatenate(gt_feats,  axis=0)
    gen_feats = np.concatenate(gen_feats, axis=0)
    mu1, sigma1 = _compute_stats(gt_feats)
    mu2, sigma2 = _compute_stats(gen_feats)
    return frechet_distance(mu1, sigma1, mu2, sigma2)

# -------------------- Main --------------------
def main():
    ensure_dir(OUT_ROOT)
    print("==> Splitting (or streaming) GT/GEN and computing metrics...")

    if SAVE_SPLIT_VIDEOS:
        # 路线A：先拆分落盘，再从目录计算
        gt_dir, gen_dir = split_and_save_videos(INPUT_VIDEOS_DIR, OUT_ROOT, save_split=True,
                                                gt_subdir=GT_SUBDIR_NAME, gen_subdir=GEN_SUBDIR_NAME)
        print(f"GT videos:  {gt_dir}\nGEN videos: {gen_dir}")

        fid = compute_fid_from_video_dirs(gt_dir, gen_dir, device=DEVICE,
                                          frame_stride=FRAME_STRIDE, max_frames_per_video=MAX_FRAMES_PER_VIDEO,
                                          batch_size=BATCH_SIZE)
        print(f"FID (frames, InceptionV3): {fid:.4f}")

        fvd = compute_fvd_r3d18_from_dirs(gt_dir, gen_dir, device=DEVICE,
                                          clip_len=FVD_CLIP_LEN, frame_stride=FVD_FRAME_STRIDE)
        print(f"FVD_R3D18: {fvd:.4f}")

    else:
        # 路线B：不落盘，直接对拼接视频流式计算
        fid = compute_fid_from_stacked(INPUT_VIDEOS_DIR, device=DEVICE,
                                       frame_stride=FRAME_STRIDE, max_frames_per_video=MAX_FRAMES_PER_VIDEO,
                                       batch_size=BATCH_SIZE)
        print(f"FID (frames, InceptionV3): {fid:.4f}")

        fvd = compute_fvd_r3d18_from_stacked(INPUT_VIDEOS_DIR, device=DEVICE,
                                             clip_len=FVD_CLIP_LEN, frame_stride=FVD_FRAME_STRIDE)
        print(f"FVD_R3D18: {fvd:.4f}")

    ensure_dir(os.path.dirname(OUT_JSON))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"FID": float(fid), "FVD_R3D18": float(fvd)}, f, indent=2, ensure_ascii=False)
    print(f"Saved metrics to: {OUT_JSON}")

if __name__ == "__main__":
    main()
