# extract_mapping_config_run.py
# 直接在 PyCharm 里运行；修改下方 CONFIG 后点击运行即可。

import os
import json
from typing import List, Dict, Tuple, Optional, Union

# ========= 在这里填写配置 =========
CONFIG = {
    "nusc_version": "v1.0-mini",        # 或 "v1.0-mini"
    "data_root":   r"F:\DriveDreamer-main\data\nuScenes\v1.0-mini",     # nuScenes 根目录（包含 samples/ 等）
    "save_root":   "/path/to/dreamer_dataset",
    "save_version": "v0.0.1",               # 你当时转换时使用/生成的版本名
    "mode": "cam_all",                      # "cam_all" 或 "cam"
    # 支持字符串或列表：单个相对路径或多个相对路径
    "filenames": [
        "samples/CAM_FRONT/n015-2018-10-08-15-36-50+0800__CAM_FRONT__1538984233612474.jpg",
        # "samples/CAM_FRONT/xxx.jpg",
    ],
    # 输出 JSON 保存目录（为空则写到当前目录）
    "out_dir": "./mappings",
}
# ==================================
import os, sys

# 1) 推断仓库根：.../DriveDreamer-main
_THIS = os.path.abspath(__file__)
_REPO = os.path.abspath(os.path.join(os.path.dirname(_THIS), os.pardir))

# 2) 兼容三种目录名：dreamer-datasets / dreamer-dataset / dreamer_dataset
CANDIDATES = ["dreamer-datasets", "dreamer-dataset", "dreamer_dataset"]
PKG_ROOT = None
for name in CANDIDATES:
    p = os.path.join(_REPO, name)
    if os.path.isdir(p):
        PKG_ROOT = p
        break

if not PKG_ROOT:
    print("[PATH CHECK FAILED] 在以下目录名中都没找到包：", CANDIDATES)
    print("[DEBUG] 仓库根目录内容：", os.listdir(_REPO))
    raise SystemExit(1)

if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

# 3) 确认包结构，并保证 __init__.py 存在（没有就创建空文件）
dd_dir = os.path.join(PKG_ROOT, "dd_scripts")
cv_dir = os.path.join(dd_dir, "converts")
if not os.path.isdir(dd_dir) or not os.path.isdir(cv_dir):
    print(f"[MISS] 期望存在：{dd_dir} 和 {cv_dir}")
    print("[DEBUG] 实际 PKG_ROOT 内容：", os.listdir(PKG_ROOT))
    raise SystemExit(1)

for init_path in [os.path.join(dd_dir, "__init__.py"), os.path.join(cv_dir, "__init__.py")]:
    if not os.path.isfile(init_path):
        open(init_path, "a", encoding="utf-8").close()

# 4) 尝试两种文件名导入（nuscenes_converter.py / nuscenes_convert.py）
try:
    from dd_scripts.converts.nuscenes_converter import NuScenesConverter
except ModuleNotFoundError:
    from dd_scripts.converts.nuscenes_convert import NuScenesConverter

print("[OK] NuScenesConverter 导入成功，包根：", PKG_ROOT)

# 依赖于你工程里的这两个模块（确保在 PYTHONPATH；通常和本脚本同一工程即可）
from nuscenes_converter import NuScenesConverter
from dreamer_datasets import load_dataset  # 你的工程中已提供

def _ensure_list(x: Union[str, List[str]]) -> List[str]:
    if isinstance(x, str):
        return [x]
    return list(x)

def find_cam_token(nusc, rel_path: str) -> Optional[str]:
    """
    给 nuScenes 的相对路径（如 'samples/CAM_FRONT/xxx.jpg'），返回对应的 sample_data token（cam_token）
    """
    # nusc.sample_data 是官方 API 载入的完整表
    for rec in nusc.sample_data:
        if rec['filename'] == rel_path:
            return rec['token']
    return None

def search_in_labels(
    conv: NuScenesConverter, mode: str, cam_token: str
) -> Tuple[Optional[str], Optional[Dict]]:
    """
    在已转换的数据标签里（train/val）找到给定 cam_token 对应的条目
    返回: (split, label_dict) 或 (None, None)
    """
    if mode == 'cam_all':
        label_paths = conv.save_cam_all_label_paths  # cam_all_xxx/.../labels
    elif mode == 'cam':
        label_paths = conv.save_cam_label_paths      # cam_xxx/.../labels
    else:
        raise ValueError("mode must be 'cam_all' or 'cam'")

    for split in ['train', 'val']:
        ds = load_dataset(label_paths[split])
        # ds[i] 是一个 dict，含 cam_token / data_index / sample_token / scene_token / cam_type 等字段
        for i in range(len(ds)):
            d = ds[i]
            if d['cam_token'] == cam_token:
                return split, d
    return None, None

def build_mapping(
    conv: NuScenesConverter,
    nusc_version: str,
    save_version: str,
    mode: str,
    split: str,
    filename: str,
    label_dict: Dict
) -> Dict:
    """
    组装并返回一条映射记录（将被写入 JSON）
    """
    mapping = {
        "nusc_version": nusc_version,
        "mode": mode,                 # cam_all or cam
        "save_version": save_version,
        "split": split,               # train or val
        "filename": filename,         # 原始 nuScenes 相对路径
        "cam_token": label_dict["cam_token"],
        "sample_token": label_dict.get("sample_token"),
        "scene_token": label_dict.get("scene_token"),
        "cam_type": label_dict.get("cam_type"),
        "data_index": label_dict["data_index"],    # images LMDB 的键
    }
    # 附带便捷路径，便于后续直接读/写 LMDB 或 labels
    if mode == "cam_all":
        mapping["images_lmdb"] = conv.save_cam_all_image_paths[split]
        mapping["labels_path"] = conv.save_cam_all_label_paths[split]
    else:
        mapping["images_lmdb"] = conv.save_cam_image_paths[split]
        mapping["labels_path"] = conv.save_cam_label_paths[split]
    return mapping

def main(cfg: Dict):
    # 解析配置
    nusc_version = cfg["nusc_version"]
    data_root    = cfg["data_root"]
    save_root    = cfg["save_root"]
    save_version = cfg.get("save_version", "v0.0.1")
    mode         = cfg.get("mode", "cam_all")
    filenames    = _ensure_list(cfg["filenames"])
    out_dir      = cfg.get("out_dir", "")

    # 初始化转换器（用于拿到 nusc 句柄、labels 路径、images LMDB 路径等）
    conv = NuScenesConverter(
        data_dir=os.path.join(data_root, nusc_version),
        version=nusc_version,
        save_path=os.path.join(save_root, nusc_version),
        save_version=save_version,
    )

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    all_results = []
    for rel in filenames:
        print(f"\n[INFO] Processing: {rel}")
        # 1) 原始相对路径 -> cam_token
        cam_token = find_cam_token(conv.nusc, rel)
        if cam_token is None:
            print(f"[ERR] 找不到 {rel} 对应的 sample_data 记录（路径需与 nuScenes 元数据一致）")
            continue

        # 2) 在转换后的 labels（train/val）里查映射
        split, ld = search_in_labels(conv, mode, cam_token)
        if split is None:
            print(f"[ERR] 在 {mode} 的 train/val labels 中都没找到 cam_token={cam_token}；"
                  f"请检查 save_root/save_version/mode 是否与当初转换一致。")
            continue

        # 3) 组装映射并保存
        mapping = build_mapping(conv, nusc_version, save_version, mode, split, rel, ld)
        all_results.append(mapping)

        out_name = f"mapping_{os.path.basename(rel).replace('.', '_')}.json"
        out_path = os.path.join(out_dir, out_name) if out_dir else out_name
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)
        print(f"[OK] 映射已保存：{out_path}")
        print(json.dumps(mapping, indent=2, ensure_ascii=False))

    # 也可把所有结果汇总成一个列表文件
    if len(all_results) > 1:
        bundle_path = os.path.join(out_dir, "mapping_bundle.json") if out_dir else "mapping_bundle.json"
        with open(bundle_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] 批量映射汇总保存：{bundle_path}")

if __name__ == "__main__":
    main(CONFIG)
