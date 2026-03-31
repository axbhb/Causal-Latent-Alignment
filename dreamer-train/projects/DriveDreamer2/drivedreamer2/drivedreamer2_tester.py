import copy
import os
import math
import shutil
import time
import imageio
import numpy as np
import torch
import torch.utils.checkpoint
from PIL import Image
from diffusers import DDIMScheduler, UniPCMultistepScheduler, LMSDiscreteScheduler, EulerDiscreteScheduler,AutoencoderKLTemporalDecoder

from dreamer_datasets import DefaultCollator, load_dataset, DefaultSampler,CLIPTextTransform
from dreamer_models import DriveDreamer2Pipeline
from dreamer_train import Tester
from . import drivedreamer2_transforms
from .drivedreamer2_utils import GLIGEN_WEIGHT_NAME, VideoSampler, VideoCollator, draw_mv_video,draw_mv_video_v2
from dreamer_train.utils.utils import setup_unet_input_noise_hook

CAM_NAMES = ['CAM_FRONT',
'CAM_FRONT_LEFT',
'CAM_FRONT_RIGHT',
'CAM_BACK',
'CAM_BACK_LEFT',
'CAM_BACK_RIGHT']
from torchvision import transforms

class DriveDreamer2_Tester(Tester):
    def get_dataloaders(self, data_config):
        self.data_config = data_config
        dataset = load_dataset(data_config.data_or_config)
        transform = getattr(drivedreamer2_transforms, data_config.transform.pop('type'))(**data_config.transform)
        dataset.set_transform(transform)

        self.fps = data_config.fps
        self.cam_num = data_config.cam_num
        self.frame_num = data_config.frame_num
        batch_size_per_gpu = self.frame_num * self.cam_num
        cam_names = data_config.get('cam_names', None)

        dataloader = torch.utils.data.DataLoader(
            dataset,
            sampler=VideoSampler(
                dataset,
                batch_size=batch_size_per_gpu,
                frame_num=self.frame_num,
                cam_num=self.cam_num,
                video_split_rate=data_config.get('video_split_rate', 1),
                hz_factor=data_config.hz_factor,
                mv_video=data_config.is_multiview,
                view=data_config.view,
                shuffle=data_config.shuffle,
                logger=self.logger),
            collate_fn=VideoCollator(
                frame_num=self.frame_num,
                img_mask_type=data_config.img_mask_type,
                img_mask_num=data_config.img_mask_num)
            if 'Video' in data_config.type else DefaultCollator(),
            batch_size=batch_size_per_gpu,
            num_workers=data_config.num_workers, )

        return dataloader

    def get_models(self, model_config):
        local_files_only = model_config.get('local_files_only', True)
        pipeline_name = model_config.pipeline_name
        text_encoder_pretrained = model_config.get('text_encoder_pretrained', None)
        variant = 'fp16' if self.mixed_precision == 'fp16' else None
        if pipeline_name == 'DriveDreamer2Pipeline':
            model = DriveDreamer2Pipeline.from_pretrained(
                model_config.pretrained,
                torch_dtype=self.dtype,
                variant=variant,
                local_files_only=local_files_only,
                safety_checker=None,
            )
            if text_encoder_pretrained is None:
                assert False
            self.text_encoder = CLIPTextTransform(
                model_path=text_encoder_pretrained,
                device=self.device,
                dtype=self.dtype,
            )
            setattr(model, 'frame_num', 8)
            # setattr(model, 'cam_num', self.cam_num)
            # model.load_clipTextTransformer()
        else:
            assert False

        self.mode = model_config.get('mode', 'img_cond')

        assert self.mode in ['img_cond', 'video_cond', 'wo_img']

        self.num_inf_steps = model_config.get('num_inf_steps', 50)

        weight_path = model_config.get('weight_path', None)
        if weight_path is None:
            checkpoint = self.get_checkpoint()
            weight_path = os.path.join(checkpoint, GLIGEN_WEIGHT_NAME)
        elif os.path.isdir(weight_path):
            weight_path = os.path.join(weight_path, GLIGEN_WEIGHT_NAME)

        assert weight_path is not None
        self.logger.info('load from {}'.format(weight_path))
        model.load_weights(weight_path)
        model.to(self.device)
        return model

    def test(self):
        if self.is_main_process:
            save_dir = self.kwargs.get('save_dir', None)
            os.makedirs(save_dir, exist_ok=True)
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.seed)

            # [NEW] 读取 img_cond 输入图像保存相关配置
            save_img_cond_inputs = bool(self.kwargs.get('save_img_cond_inputs', False))
            img_cond_inputs_dir = self.kwargs.get('img_cond_inputs_dir', None)

            # [NEW] 最大视频数量上限（可在 config 的 test.kwargs 覆盖）
            max_videos = int(self.kwargs.get('max_videos', 100))  # 0 或负数表示不限制
            self.logger.info(f"[tester] max_videos = {max_videos} (<=0 means unlimited)")

            # === UNet 输入加噪 hook（保持不变） ===
            noise_cfg = self.kwargs.get('unet_input_noise', None)
            noise_hook = None
            if noise_cfg and noise_cfg.get('enable', False):
                noise_hook = setup_unet_input_noise_hook(self.model, noise_cfg)

            # === Box 输入加噪：读取配置（新增） ===
            box_noise_cfg = self.kwargs.get('box_input_noise', None)

            def _noisify_box(x, cfg, gen):
                """仅对 box_downsampler_input 加噪；原张量范围通常在 [-1,1]。"""
                if not cfg or not cfg.get('enable', False):
                    return x
                mode = cfg.get('mode', 'gauss')
                sigma = float(cfg.get('sigma', 0.05))
                p = float(cfg.get('p', 0.1))
                clamp_after = bool(cfg.get('clamp_after', True))
                # 兼容旧版 PyTorch：使用 rand/randn + 显式 shape（支持 generator）
                use_gen = gen if cfg.get('seed', None) is not None else None
                if mode == 'gauss':
                    noise = torch.randn(x.shape, dtype=torch.float32, device=x.device, generator=use_gen)
                    x2 = x + noise.to(x.dtype) * sigma
                elif mode in ('dropout', 'mask'):
                    u = torch.rand(x.shape, dtype=torch.float32, device=x.device, generator=use_gen)
                    mask = (u > p).to(x.dtype)
                    x2 = x * mask
                else:
                    x2 = x
                if clamp_after:
                    x2 = torch.clamp(x2, -1.0, 1.0)
                if not hasattr(self, "_box_noise_logged"):
                    with torch.no_grad():
                        delta = (x2 - x).abs().mean().item()
                    print(f"[box_input_noise] mode={mode}, sigma={sigma}, p={p}, delta(mean_abs)={delta:.6f}")
                    self._box_noise_logged = True
                return x2

            # === NEW: 解析 img_cond 输入保存的根目录 ===
            def _resolve_img_cond_base_dir():
                """
                返回用于保存 img_cond 输入图像的根目录。
                解析规则：
                  - None  -> (save_dir or CWD)/'img_cond'
                  - 相对路径 -> (save_dir or CWD)/相对路径
                  - 绝对路径 -> 原样使用
                """
                root_dir = save_dir or os.getcwd()
                base_dir = img_cond_inputs_dir
                if not base_dir:
                    return os.path.join(root_dir, 'img_cond')
                if not os.path.isabs(base_dir):
                    return os.path.join(root_dir, base_dir)
                return base_dir

            # === NEW: 保存本次 img_cond 的 6 个相机首帧 ===
            def _save_img_cond_views(batch_dict, base_dir, idx: int):
                """
                将本次 img_cond 使用到的 6 个相机视角的首帧保存到：
                  {base_dir}/{idx:06d}/
                文件名：00_CAM_FRONT.png, 01_CAM_FRONT_LEFT.png, ...（若无 CAM_NAMES 则 CAM_0/1/...）
                """
                os.makedirs(base_dir, exist_ok=True)
                cond_dir = os.path.join(base_dir, f"{idx:06d}")
                os.makedirs(cond_dir, exist_ok=True)

                frame_num = getattr(self, 'frame_num', 1)
                cam_num   = getattr(self, 'cam_num', 6)
                images    = batch_dict['image']  # 推理期 transform 输出为 PIL

                # 相机名优先使用文件中已有的 CAM_NAMES（若不存在则退回 CAM_0/1/...）
                cam_names = globals().get('CAM_NAMES', [f"CAM_{i}" for i in range(cam_num)])

                for cam_idx in range(cam_num):
                    # 取首帧 i=0；索引规则 i + frame_num * cam_idx
                    img_obj = images[0 + frame_num * cam_idx]
                    if not isinstance(img_obj, Image.Image):
                        # 兜底：确保 PIL
                        img_obj = Image.fromarray(np.array(img_obj))

                    name = cam_names[cam_idx] if cam_idx < len(cam_names) else f"CAM_{cam_idx}"
                    out_path = os.path.join(cond_dir, f"{cam_idx:02d}_{name}.png")
                    try:
                        img_obj.save(out_path)
                    except Exception:
                        Image.fromarray(np.asarray(img_obj)).save(out_path)

            idx = 0
            prompts = [
                ['realistic autonomous driving scene, A car is waiting for the traffic light.'],
                ['rainy, realistic autonomous driving scene, A car is waiting for the traffic light.'],
                ['night, realistic autonomous driving scene, A car is waiting for the traffic light.'],#panoramic videos from different perspectives.
            ]
            for batch_dict in self.dataloader:
                grounding_downsampler_input = batch_dict.get('grounding_downsampler_input', None)
                grounding_downsampler_input = grounding_downsampler_input.reshape(
                    self.cam_num, self.frame_num, *grounding_downsampler_input.shape[1:]
                ).permute(1, 2, 3, 0, 4).flatten(3, 4)

                box_downsampler_input = batch_dict.get('box_downsampler_input', None)
                box_downsampler_input = box_downsampler_input.reshape(
                    self.cam_num, self.frame_num, *box_downsampler_input.shape[1:]
                ).permute(1, 2, 3, 0, 4).flatten(3, 4)

                # === 新增：仅对 box_downsampler_input 加噪 ===
                box_downsampler_input = _noisify_box(box_downsampler_input, box_noise_cfg, generator)

                img_cond = batch_dict.get('input_image', None)
                img_cond = img_cond.reshape(self.cam_num, self.frame_num, *img_cond.shape[1:]).permute(
                    1, 2, 3, 0, 4
                ).flatten(3, 4)

                input_dict = {
                    'grounding_downsampler_input': grounding_downsampler_input,
                    'box_downsampler_input': box_downsampler_input
                }

                if self.mode == 'img_cond':
                    input_dict.update({'img_cond': img_cond[:1]})

                    # === NEW: 若开启保存，则在三次推断前保存六个镜头的首帧 ===
                    if save_img_cond_inputs:
                        base_dir = _resolve_img_cond_base_dir()
                        _save_img_cond_views(batch_dict, base_dir, idx)

                elif self.mode == 'video_cond':
                    input_dict.update({'video_cond': img_cond})

                prompt_embed = batch_dict.get('prompt_embeds', None)
                if prompt_embed is None:
                    videos = []
                    for this_prompt in prompts:
                        this_prompt_embed = self.text_encoder(this_prompt, mode='after_pool', to_numpy=False)[:, None]
                        images = self.model(
                            this_prompt_embed,
                            scheduled_sampling_beta=1.0,
                            input_dict=copy.deepcopy(input_dict),
                            height=batch_dict['height'][0],
                            width=batch_dict['width'][0] * 6,
                            generator=generator,
                            min_guidance_scale=self.kwargs.get('min_guidance_scale', 1),
                            max_guidance_scale=self.kwargs.get('max_guidance_scale', 7.5),
                            num_inference_steps=self.num_inf_steps,
                            num_frames=self.frame_num,
                            first_frame=True,
                        )
                        images = images.frames[0]
                        videos.append(images)

                    if save_dir is not None:
                        images = draw_mv_video_v2(videos, batch_dict)
                        imageio.mimsave(os.path.join(save_dir, '{:06d}.mp4'.format(idx)), images, fps=self.fps)
                        idx += 1
                        # [NEW] 生成数量达到上限则停止
                        if max_videos > 0 and idx >= max_videos:
                            self.logger.info(f"[tester] Reached max_videos={max_videos}, stopping inference loop.")
                            break
                else:
                    images = self.model(
                        prompt_embed[0:1].half(),
                        scheduled_sampling_beta=1.0,
                        input_dict=copy.deepcopy(input_dict),
                        height=batch_dict['height'][0],
                        width=batch_dict['width'][0] * 6,
                        generator=generator,
                        min_guidance_scale=self.kwargs.get('min_guidance_scale', 1),
                        max_guidance_scale=self.kwargs.get('max_guidance_scale', 7.5),
                        num_inference_steps=self.num_inf_steps,
                        num_frames=self.frame_num,
                        first_frame=True,
                    )
                    images = images.frames[0]
                    if save_dir is not None:
                        images = draw_mv_video(images, batch_dict)
                        imageio.mimsave(os.path.join(save_dir, '{:06d}.mp4'.format(idx)), images, fps=self.fps)
                    idx += 1
                    # [NEW] 生成数量达到上限则停止
                    if max_videos > 0 and idx >= max_videos:
                        self.logger.info(f"[tester] Reached max_videos={max_videos}, stopping inference loop.")
                        break

            # === 结束后移除 hook，避免影响后续流程 ===
            if noise_hook is not None:
                try:
                    noise_hook.remove()
                except Exception:
                    pass

        self.accelerator.wait_for_everyone()
