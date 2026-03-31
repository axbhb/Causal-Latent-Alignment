import argparse
import time
from importlib import import_module
import torch
import pynvml


def count_params(params):
    total_trainable_params_count = 0
    for p in params:
        total_trainable_params_count += p.numel()
    print("total_trainable_params_count is: ", total_trainable_params_count)


def as_list(data):
    if isinstance(data, list):
        return data
    elif isinstance(data, tuple):
        return list(data)
    else:
        return [data]


def import_function(function_name, sep='.'):
    parts = function_name.split(sep)
    module_name = '.'.join(parts[:-1])
    module = import_module(module_name)
    return getattr(module, parts[-1])


def get_cur_time():
    return time.strftime('%Y-%m-%d-%H%M%S', time.localtime(time.time()))


def parse_args():
    parser = argparse.ArgumentParser(description='Task')
    parser.add_argument('--config', type=str, default='', help='path to config file')
    parser.add_argument('--stages', type=str, default='', help='stages of executing task')
    # parser.add_argument('--dist_test', type=bool, default=False, help='distribution for testing')
    args = parser.parse_args()
    return args


def wait_for_gpu_memory(gpu_ids, gpu_memory, unit='GB', seconds=10, count_limit=-1):
    factors = {
        'GB': 1024 * 1024 * 1024,
        'MB': 1024 * 1024,
        'KB': 1024,
        'B': 1,
    }
    factor = factors[unit]
    pynvml.nvmlInit()
    gpu_handles = [pynvml.nvmlDeviceGetHandleByIndex(gpu_id) for gpu_id in gpu_ids]
    count = 0
    while True:
        meet_need = True
        for gpu_id, gpu_handle in zip(gpu_ids, gpu_handles):
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
            mem_total = mem_info.total / factor
            mem_used = mem_info.used / factor
            mem_free = mem_info.free / factor
            if mem_free < gpu_memory:
                meet_need = False
            msg = 'GPU {}:'.format(gpu_id)
            msg += ' Total {:.2f}{}'.format(mem_total, unit)
            msg += ', Used {:.2f}{}'.format(mem_used, unit)
            msg += ', Free {:.2f}{}'.format(mem_free, unit)
            print(msg)
        if meet_need:
            break
        else:
            count += 1
            if count > count_limit > 0:
                print('Timeout Exit')
                exit(0)
            else:
                print('Wait For GPU Memory: {:.2f}{} .....'.format(gpu_memory, unit))
                time.sleep(seconds)


def _find_unet_module(pipeline):
    # 常见 diffusers 风格：pipeline.unet
    if hasattr(pipeline, "unet"):
        return pipeline.unet
    # 兜底：在子模块里搜 class 名带 UNet 的
    for m in pipeline.modules():
        cls = m.__class__.__name__.lower()
        if "unet" in cls:
            return m
    raise RuntimeError("UNet module not found in pipeline")


def setup_unet_input_noise_hook(pipeline, cfg):
    """
    cfg:
      enable: bool
      mode: "gauss" | "dropout" | "mask"
      sigma: float           # for gauss
      dropout_p: float       # for dropout
      mask_p: float          # for mask
      latent_ch: int         # e.g., 8 for video latent (DD2 常见)
      cond_order: "latent_first" | "cond_first"
      seed: int | None
    """
    if not cfg or not cfg.get("enable", False):
        return None

    unet = _find_unet_module(pipeline)
    mode = cfg.get("mode", "gauss")
    sigma = float(cfg.get("sigma", 0.1))
    dropout_p = float(cfg.get("dropout_p", 0.1))
    mask_p = float(cfg.get("mask_p", 0.1))
    latent_ch = int(cfg.get("latent_ch", 8))
    cond_order = cfg.get("cond_order", "latent_first")
    seed = cfg.get("seed", None)

    # 每次前向都用同一个手工 generator，保证复现
    gen = torch.Generator(device=getattr(unet, "device", None) or "cpu")
    if seed is not None:
        try:
            gen.manual_seed(int(seed))
        except Exception:
            pass

    def _split_latent_cond(x, latent_ch, cond_order):

        assert x.dim() in (4, 5), f"expect 4D/5D input, got {tuple(x.shape)}"
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            ch_dim = 2
            in_ch = C
            cond_ch = in_ch - latent_ch
            if cond_ch <= 0:
                # 没有条件通道（只剩 latent），交给上层旁路
                return None, None, ch_dim
            if cond_order == "latent_first":
                x_latent = x[:, :, :latent_ch, :, :]
                x_cond = x[:, :, latent_ch:, :, :]
            else:
                x_cond = x[:, :, :cond_ch, :, :]
                x_latent = x[:, :, cond_ch:, :, :]
            return x_latent, x_cond, ch_dim
        else:
            # 4D: [B, C, H, W]
            B, C, H, W = x.shape
            ch_dim = 1
            in_ch = C
            cond_ch = in_ch - latent_ch
            if cond_ch <= 0:
                return None, None, ch_dim
            if cond_order == "latent_first":
                x_latent = x[:, :latent_ch, :, :]
                x_cond = x[:, latent_ch:, :, :]
            else:
                x_cond = x[:, :cond_ch, :, :]
                x_latent = x[:, cond_ch:, :, :]
            return x_latent, x_cond, ch_dim

    def _merge_latent_cond(x_latent, x_cond, ch_dim, cond_order):
        if cond_order == "latent_first":
            return torch.cat([x_latent, x_cond], dim=ch_dim)
        else:
            return torch.cat([x_cond, x_latent], dim=ch_dim)

    def _noise_only_on_cond(x_cond):
        if mode == "gauss":
            noise = torch.randn_like(x_cond, generator=gen) * sigma
            return x_cond + noise
        elif mode == "dropout":
            mask = (torch.rand_like(x_cond, generator=gen) > dropout_p).to(x_cond.dtype)
            return x_cond * mask
        elif mode == "mask":
            mask = (torch.rand_like(x_cond, generator=gen) > mask_p).to(x_cond.dtype)
            return x_cond * mask
        else:
            return x_cond

    def _pre_hook(mod, inputs):
        if not inputs:
            return inputs
        x = inputs[0]
        if not isinstance(x, torch.Tensor):
            return inputs

        # —— 读取配置（建议在 setup 时就准备好这几个变量）——
        # 这些自由变量请确认在 setup_unet_input_noise_hook 里闭包捕获：
        # mode, sigma, dropout_p, mask_p, latent_ch, cond_order, gen
        # 若你还没做“自动读取 latent_ch”，可这样在 setup 里设：
        # latent_ch = int(cfg.get("latent_ch", getattr(getattr(pipeline, "vae", None), "config", type("C",(),{}))).__dict__.get("latent_channels", 8)))

        # 识别布局并取通道数
        if x.dim() == 5:  # [B, T, C, H, W] —— DD2 实际布局
            layout = "BTCHW"
            in_ch = x.shape[2]
        elif x.dim() == 4:  # [B, C, H, W]
            layout = "BCHW"
            in_ch = x.shape[1]
        else:
            return inputs  # 其他形状直接放过

        # 若没有条件通道（例如还没拼条件），自动旁路不报错
        if in_ch <= latent_ch:
            if not hasattr(mod, "_dd2_noise_warned"):
                print(f"[unet-input-noise] skip: layout={layout}, in_ch({in_ch}) <= latent_ch({latent_ch}); "
                      f"no cond channels concatenated yet.")
                mod._dd2_noise_warned = True
            return inputs

        # 首次日志
        if not hasattr(mod, "_dd2_noise_logged"):
            try:
                cond_ch = in_ch - latent_ch
                print(f"[unet-input-noise] layout={layout}, in_ch={in_ch}, latent_ch={latent_ch}, "
                      f"cond_ch={cond_ch}, mode={mode}, order={cond_order}")
            except Exception:
                pass
            mod._dd2_noise_logged = True

        # 切分 → 只对 cond 通道加噪 → 合并
        x_latent, x_cond, ch_dim = _split_latent_cond(x, latent_ch, cond_order)
        if x_latent is None:  # 理论上不会走到（前面已判断），冗余保护
            return inputs

        if mode == "gauss":
            noise = torch.randn_like(x_cond, generator=gen) * sigma
            x_cond_noised = x_cond + noise
        elif mode == "dropout":
            mask = (torch.rand_like(x_cond, generator=gen) > dropout_p).to(x_cond.dtype)
            x_cond_noised = x_cond * mask
        elif mode == "mask":
            mask = (torch.rand_like(x_cond, generator=gen) > mask_p).to(x_cond.dtype)
            x_cond_noised = x_cond * mask
        else:
            x_cond_noised = x_cond

        x2 = _merge_latent_cond(x_latent, x_cond_noised, ch_dim, cond_order)

        # 替换第一个位置参数
        return (x2,) + tuple(inputs[1:])

    # 注册 pre-hook
    handle = unet.register_forward_pre_hook(_pre_hook, with_kwargs=False)
    print(f"[unet-input-noise] hook registered on: {unet.__class__.__name__}")
    return handle