# Copyright 2023 The HuggingFace Team. All rights ...
# （保留原版权与导入）
import inspect
from dataclasses import dataclass
from typing import Callable, Dict, Any, List, Optional, Union

import numpy as np
import PIL.Image
import torch
import copy

from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from diffusers.image_processor import VaeImageProcessor
from diffusers.models import AutoencoderKLTemporalDecoder, UNetSpatioTemporalConditionModel
from diffusers.models.attention import GatedSelfAttentionDense

from diffusers.schedulers import EulerDiscreteScheduler
from diffusers.utils import (
    BaseOutput,
    logging
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from .drivedreamer2_loaders import DriveDreamer2_LoaderMixin


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}, which is less")
    return x[(...,) + (None,) * dims_to_append]


def tensor2vid(video: torch.Tensor, processor, output_type="np"):
    batch_size, channels, num_frames, height, width = video.shape
    outputs = []
    for batch_idx in range(batch_size):
        batch_vid = video[batch_idx].permute(1, 0, 2, 3)
        batch_output = processor.postprocess(batch_vid, output_type)
        outputs.append(batch_output)
    return outputs


@dataclass
class DriveDreamer2PipelineOutput(BaseOutput):
    frames: Union[List[PIL.Image.Image], np.ndarray]


class DriveDreamer2Pipeline(DiffusionPipeline, DriveDreamer2_LoaderMixin):

    model_cpu_offload_seq = "image_encoder->unet->vae"
    _callback_tensor_inputs = ["latents"]

    def __init__(
        self,
        vae: AutoencoderKLTemporalDecoder,
        image_encoder: CLIPVisionModelWithProjection,
        unet: UNetSpatioTemporalConditionModel,
        scheduler: EulerDiscreteScheduler,
        feature_extractor: CLIPImageProcessor,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            image_encoder=image_encoder,
            unet=unet,
            scheduler=scheduler,
            feature_extractor=feature_extractor,
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def _encode_image(self, image, device, num_videos_per_prompt, do_classifier_free_guidance):
        dtype = next(self.image_encoder.parameters()).dtype

        if not isinstance(image, torch.Tensor):
            image = self.image_processor.pil_to_numpy(image)
            image = self.image_processor.numpy_to_pt(image)

            image = image * 2.0 - 1.0
            image = _resize_with_antialiasing(image, (224, 224))
            image = (image + 1.0) / 2.0

            image = self.feature_extractor(
                images=image,
                do_normalize=True,
                do_center_crop=False,
                do_resize=False,
                do_rescale=False,
                return_tensors="pt",
            ).pixel_values

        image = image.to(device=device, dtype=dtype)
        image_embeddings = self.image_encoder(image).image_embeds
        image_embeddings = image_embeddings.unsqueeze(1)

        bs_embed, seq_len, _ = image_embeddings.shape
        image_embeddings = image_embeddings.repeat(1, num_videos_per_prompt, 1)
        image_embeddings = image_embeddings.view(bs_embed * num_videos_per_prompt, seq_len, -1)

        if do_classifier_free_guidance:
            negative_image_embeddings = torch.zeros_like(image_embeddings)
            image_embeddings = torch.cat([negative_image_embeddings, image_embeddings])

        return image_embeddings

    def _encode_vae_image(
        self,
        image: torch.Tensor,
        device,
        num_videos_per_prompt,
        do_classifier_free_guidance,
    ):
        image = image.to(device=device)
        image_latents = self.vae.encode(image).latent_dist.mode()

        if do_classifier_free_guidance:
            negative_image_latents = torch.zeros_like(image_latents)
            image_latents = torch.cat([negative_image_latents, image_latents])

        image_latents = image_latents.repeat(num_videos_per_prompt, 1, 1, 1)
        return image_latents

    def _get_add_time_ids(
        self,
        fps,
        motion_bucket_id,
        noise_aug_strength,
        dtype,
        batch_size,
        num_videos_per_prompt,
        do_classifier_free_guidance,
    ):
        add_time_ids = [fps, motion_bucket_id, noise_aug_strength]
        passed_add_embed_dim = self.unet.config.addition_time_embed_dim * len(add_time_ids)
        expected_add_embed_dim = self.unet.add_embedding.linear_1.in_features

        if expected_add_embed_dim != passed_add_embed_dim:
            raise ValueError(
                f"Model expects an added time embedding vector of length {expected_add_embed_dim}, but a vector of {passed_add_embed_dim} was created. The model has an incorrect config. Please check `unet.config.time_embedding_type` and `text_encoder_2.config.projection_dim`."
            )

        add_time_ids = torch.tensor([add_time_ids], dtype=dtype)
        add_time_ids = add_time_ids.repeat(batch_size * num_videos_per_prompt, 1)
        if do_classifier_free_guidance:
            add_time_ids = torch.cat([add_time_ids, add_time_ids])
        return add_time_ids

    def decode_latents(self, latents, num_frames, decode_chunk_size=14, clip_latents=False):
        if clip_latents:
            batch, _, channels, height, width = latents.shape
            width = width // 6
            latents = latents.reshape(batch, num_frames, channels, height, 6, width).permute(0, 4, 1, 2, 3, 5).flatten(0, 2)
        else:
            latents = latents.flatten(0, 1)

        latents = 1 / self.vae.config.scaling_factor * latents

        accepts_num_frames = "num_frames" in set(inspect.signature(self.vae.forward).parameters.keys())
        frames = []
        for i in range(0, latents.shape[0], decode_chunk_size):
            num_frames_in = latents[i: i + decode_chunk_size].shape[0]
            decode_kwargs = {}
            if accepts_num_frames:
                decode_kwargs["num_frames"] = num_frames_in
            frame = self.vae.decode(latents[i: i + decode_chunk_size], **decode_kwargs).sample
            frames.append(frame)
        frames = torch.cat(frames, dim=0)

        frames = frames.reshape(-1, num_frames, *frames.shape[1:]).permute(0, 2, 1, 3, 4)
        frames = frames.float()
        return frames

    def check_inputs(self, height, width):
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

    def prepare_latents(
        self,
        batch_size,
        num_frames,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        shape = (
            batch_size,
            num_frames,
            num_channels_latents,  # TODO
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def enable_fuser(self, enabled=True):
        for module in self.unet.modules():
            if type(module) is GatedSelfAttentionDense:
                module.enabled = enabled

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @torch.no_grad()
    def __call__(
        self,
        prompt_embeddings: Optional[torch.FloatTensor] = None,
        input_dict: dict = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 25,
        min_guidance_scale: float = 1.0,
        max_guidance_scale: float = 3.0,
        fps: int = 7,
        motion_bucket_id: int = 127,
        noise_aug_strength: int = 0.02,
        decode_chunk_size: Optional[int] = None,
        num_videos_per_prompt: Optional[int] = 1,
        scheduled_sampling_beta: float = 0.3,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        video_condition: bool = False,
        clip_latents: bool = False,
        return_dict: bool = True,
        first_frame: bool = False,

        # ------------------------- NEW: 开关与力度参数 -------------------------
        img_cond_enable: bool = True,                 # 是否启用 img_cond
        img_cond_broadcast: bool = True,             # 是否把 img_cond 扩展到所有帧
        img_cond_decay_to: float = 0.1,               # 若广播，逐帧线性衰减到此值（1.0=不衰减）
        img_cond_scale: float = 1.0,                  # img_cond 注入强度
        enable_init_blend: bool = False,              # 是否把 img_cond latent 混入初始噪声
        init_blend_alpha: float = 0.0,                # 混入比例（0~1）
        init_blend_all_frames: bool = False,          # True 则把 img_cond 混入所有帧，否则只首帧

        gd_enable: bool = True,                       # 启停 HDMap
        box_enable: bool = True,                      # 启停 3D 框
        gd_scale: float = 0.5,#1.0                        # HDMap 注入强度
        box_scale: float = 0.5,#1.0                       # 3D 框 注入强度

        apply_cond_window: bool = False,              # 是否启用条件时间窗
        cond_stop_ratio: float = 1.0,                 # 超过该比例后将条件置零（0~1，1=不生效）
        window_apply_to_img_cond: bool = False,       # 时间窗是否作用到 img_cond

        fuser_mode: str = "schedule",                 # "schedule"|"always_on"|"always_off"
        # ----------------------------------------------------------------------
    ):
        # 0. Default height and width to unet
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        num_frames = num_frames if num_frames is not None else self.unet.config.num_frames
        decode_chunk_size = decode_chunk_size if decode_chunk_size is not None else num_frames

        # 1. Check inputs
        self.check_inputs(height, width)
        self._cross_attention_kwargs = cross_attention_kwargs

        # 2. Define call parameters
        batch_size = prompt_embeddings.shape[0]
        num_cams = batch_size
        device = self._execution_device
        do_classifier_free_guidance = max_guidance_scale > 1.0

        if do_classifier_free_guidance:
            negative_prompt_embeddings = torch.zeros_like(prompt_embeddings)
            prompt_embeddings = torch.cat([negative_prompt_embeddings, prompt_embeddings])

        # Stable Video: fps-1
        fps = fps - 1

        # 3. Added time ids
        added_time_ids = self._get_add_time_ids(
            fps,
            motion_bucket_id,
            noise_aug_strength,
            prompt_embeddings.dtype,
            batch_size,
            num_videos_per_prompt,
            do_classifier_free_guidance
        ).to(device)

        # 4. Timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 5. Prepare latents
        num_channels_latents = self.vae.config.latent_channels
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            self.frame_num,
            num_channels_latents,
            height,
            width,
            prompt_embeddings.dtype,
            device,
            generator,
            latents,
        )

        # ---------------- img_cond / video_cond 条件准备 ----------------
        condition_latents = None
        mask_condition = None

        img_cond = input_dict.get('img_cond', None)
        if img_cond_enable and (img_cond is not None):
            img_cond = img_cond.to(device=device, dtype=torch.float16)  # 与原代码保持 half()
            condition_latent = self.vae.encode(img_cond).latent_dist.sample()
            condition_latent = condition_latent * self.vae.config.scaling_factor
            condition_latent = condition_latent.to(self.dtype)  # [1, C, h, w]；随后加一维成为 [1,1,C,h,w]
            condition_latent = condition_latent[None]           # [1,1,C,h,w]

            if img_cond_broadcast:
                # 线性衰减权重：从 1.0 衰到 img_cond_decay_to（=1.0 表示无衰减）
                decay_to = float(max(0.0, min(1.0, img_cond_decay_to)))
                w = torch.linspace(1.0, decay_to, self.frame_num, device=device, dtype=self.dtype)  # [F]
                w = _append_dims(w[None], latents.ndim)  # [1,F,1,1,1]

                # 把单帧 latent 广播到所有帧，再乘逐帧权重
                cond_full = condition_latent[:, :1].repeat(1, self.frame_num, 1, 1, 1) * w  # [1,F,C,h',w']
                # 扩展到 batch（不复制数据）
                condition_latents = cond_full.expand(latents.shape[0], -1, -1, -1, -1).contiguous()
            else:
                # 原逻辑：只首帧生效
                condition_latents = torch.zeros_like(latents)
                condition_latents[0, 0] = condition_latent[0, 0]

            # CFG 情况下，保持与原实现一致（正负分支同样包含该通道）
            if do_classifier_free_guidance:
                condition_latents = torch.cat([condition_latents] * 2)

        video_cond = input_dict.get('video_cond', None)
        if video_condition and (video_cond is not None):
            video_cond = video_cond.to(device=device, dtype=torch.float16)
            mask_condition = torch.zeros((self.frame_num, 6, 1, height, width // 6), dtype=self.dtype, device=video_cond.device)
            mask_condition[:, 1] = 1
            mask_condition = mask_condition.permute(0, 2, 3, 1, 4).flatten(3, 4)
            mask_image = video_cond * mask_condition
            mask_condition = torch.nn.functional.interpolate(mask_condition, size=(height // 8, width // 8))[None]
            condition_from_video = self.vae.encode(mask_image).latent_dist.sample()
            condition_from_video = condition_from_video * self.vae.config.scaling_factor
            condition_from_video = condition_from_video.to(self.dtype)[None]
            # 这里沿用原逻辑：将 video 条件写入 condition_latents（若两者并存，可考虑叠加/覆盖，当前保持简单覆盖）
            condition_latents = condition_from_video
            if do_classifier_free_guidance:
                condition_latents = torch.cat([condition_latents] * 2)
                mask_condition = torch.cat([mask_condition] * 2)

        # ---------------- Grounding / Box 下采样器输出 ----------------
        grounding_downsampler_input = input_dict.get('grounding_downsampler_input', None)
        if grounding_downsampler_input is not None:
            grounding_downsampler_input = torch.tensor(
                grounding_downsampler_input, device=device, dtype=prompt_embeddings.dtype
            )
            gd_device = self.grounding_downsampler.device
            self.grounding_downsampler.to(device)
            grounding_downsampler_input = self.grounding_downsampler(grounding_downsampler_input)
            self.grounding_downsampler.to(gd_device)
            grounding_downsampler_input = grounding_downsampler_input.reshape(batch_size, self.frame_num, *grounding_downsampler_input.shape[1:])
            if do_classifier_free_guidance:
                negative_grounding_downsampler_input = torch.zeros_like(grounding_downsampler_input)
                grounding_downsampler_input = torch.cat([negative_grounding_downsampler_input, grounding_downsampler_input])

        box_downsampler_input = input_dict.get('box_downsampler_input', None)
        if box_downsampler_input is not None:
            box_downsampler_input = torch.tensor(
                box_downsampler_input, device=device, dtype=prompt_embeddings.dtype
            )
            bd_device = self.box_downsampler.device
            self.box_downsampler.to(device)
            box_downsampler_input = self.box_downsampler(box_downsampler_input)
            self.box_downsampler.to(bd_device)
            box_downsampler_input = box_downsampler_input.reshape(batch_size, self.frame_num, *box_downsampler_input.shape[1:])
            if do_classifier_free_guidance:
                negative_box_downsampler_input = torch.zeros_like(box_downsampler_input)
                box_downsampler_input = torch.cat([negative_box_downsampler_input, box_downsampler_input])

        # ---------------- NEW: init_blend，把 img_cond 混入初始噪声 ----------------
        if enable_init_blend and (condition_latents is not None) and (init_blend_alpha > 0.0):
            alpha = float(max(0.0, min(1.0, init_blend_alpha)))
            # 注意：此时的 condition_latents 维度与 latents 一致（且可能包含 CFG 拼接）
            if init_blend_all_frames:
                latents = (1.0 - alpha) * latents + alpha * condition_latents
            else:
                lat0 = latents[:, 0]
                ref0 = condition_latents[:, 0].to(lat0.dtype)
                latents[:, 0] = (1.0 - alpha) * lat0 + alpha * ref0

        # ---------------- Fuser 开关策略 ----------------
        num_grounding_steps = int(scheduled_sampling_beta * len(timesteps))
        if fuser_mode == "always_on":
            self.enable_fuser(True)
            # 设置为一个超界值，循环里不会触发关闭
            num_grounding_steps_internal = len(timesteps) + 1
        elif fuser_mode == "always_off":
            self.enable_fuser(False)
            num_grounding_steps_internal = 0
        else:
            # 原 schedule 模式
            self.enable_fuser(True)
            num_grounding_steps_internal = num_grounding_steps

        # 7. Prepare guidance scale (逐帧 ramp)
        guidance_scale = torch.linspace(min_guidance_scale, max_guidance_scale, num_frames).unsqueeze(0)
        guidance_scale = guidance_scale.to(device, latents.dtype)
        guidance_scale = guidance_scale.repeat(batch_size * num_videos_per_prompt, 1)
        guidance_scale = _append_dims(guidance_scale, latents.ndim)
        self._guidance_scale = guidance_scale

        # 8. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        # clamp 窗口参数
        cond_stop_ratio = float(max(0.0, min(1.0, cond_stop_ratio)))
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                # fuser 关闭点（仅 schedule 模式生效）
                if (fuser_mode == "schedule") and (i == num_grounding_steps_internal):
                    self.enable_fuser(False)

                # expand latents for CFG
                latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                # ---- per-step 条件时间窗 gating & 强度缩放 ----
                step_ratio = (i + 1) / len(timesteps)
                # 构造零通道占位（当某条件缺失时仍可参与 cat）
                zero_channels = latent_model_input[:, :, :0]

                # mask_condition（仅在提供 video_cond 时才有）
                if mask_condition is not None:
                    mc = mask_condition
                else:
                    mc = None  # 保持与原逻辑一致：不存在就不拼接

                # img_cond（可广播 + 可时间窗）
                if (condition_latents is not None) and img_cond_enable:
                    cond_img = condition_latents
                    if apply_cond_window and (step_ratio > cond_stop_ratio) and window_apply_to_img_cond:
                        cond_img = torch.zeros_like(cond_img)
                    cond_img = cond_img * float(img_cond_scale)
                else:
                    cond_img = None  # 原逻辑：不存在就不拼接

                # grounding / box（始终参与 cat；若不存在则用 0 通道填充）
                gd_feat = grounding_downsampler_input if (grounding_downsampler_input is not None) else zero_channels
                bx_feat = box_downsampler_input if (box_downsampler_input is not None) else zero_channels

                # 启停 & 时间窗
                if not gd_enable:
                    gd_feat = torch.zeros_like(gd_feat)
                if not box_enable:
                    bx_feat = torch.zeros_like(bx_feat)
                if apply_cond_window and (step_ratio > cond_stop_ratio):
                    gd_feat = torch.zeros_like(gd_feat)
                    bx_feat = torch.zeros_like(bx_feat)

                # 强度旋钮
                gd_feat = gd_feat * float(gd_scale)
                bx_feat = bx_feat * float(box_scale)

                # ---- 按原先顺序拼接 ----
                if mc is not None:
                    latent_model_input = torch.cat([latent_model_input, mc], dim=2)
                if cond_img is not None:
                    latent_model_input = torch.cat([latent_model_input, cond_img], dim=2)
                latent_model_input = torch.cat([latent_model_input, gd_feat, bx_feat], dim=2)

                # UNet 前向
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeddings,
                    added_time_ids=added_time_ids,
                    num_cams=num_cams,
                    return_dict=False,
                )[0]

                # CFG 组合
                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_cond - noise_pred_uncond)

                # update latents
                latents = self.scheduler.step(noise_pred, t, latents).prev_sample

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        if not output_type == "latent":
            frames = self.decode_latents(latents, num_frames, decode_chunk_size, clip_latents)
            frames = tensor2vid(frames, self.image_processor, output_type=output_type)
        else:
            frames = latents

        self.maybe_free_model_hooks()
        if not return_dict:
            return frames
        return DriveDreamer2PipelineOutput(frames=frames)


# resizing utils（原样保留）
def _resize_with_antialiasing(input, size, interpolation="bicubic", align_corners=True):
    h, w = input.shape[-2:]
    factors = (h / size[0], w / size[1])
    sigmas = (
        max((factors[0] - 1.0) / 2.0, 0.001),
        max((factors[1] - 1.0) / 2.0, 0.001),
    )
    ks = int(max(2.0 * 2 * sigmas[0], 3)), int(max(2.0 * 2 * sigmas[1], 3))
    if (ks[0] % 2) == 0:
        ks = ks[0] + 1, ks[1]
    if (ks[1] % 2) == 0:
        ks = ks[0], ks[1] + 1
    input = _gaussian_blur2d(input, ks, sigmas)
    output = torch.nn.functional.interpolate(input, size=size, mode=interpolation, align_corners=align_corners)
    return output


def _compute_padding(kernel_size):
    if len(kernel_size) < 2:
        raise AssertionError(kernel_size)
    computed = [k - 1 for k in kernel_size]
    out_padding = 2 * len(kernel_size) * [0]
    for i in range(len(kernel_size)):
        computed_tmp = computed[-(i + 1)]
        pad_front = computed_tmp // 2
        pad_rear = computed_tmp - pad_front
        out_padding[2 * i + 0] = pad_front
        out_padding[2 * i + 1] = pad_rear
    return out_padding


def _filter2d(input, kernel):
    b, c, h, w = input.shape
    tmp_kernel = kernel[:, None, ...].to(device=input.device, dtype=input.dtype)
    tmp_kernel = tmp_kernel.expand(-1, c, -1, -1)
    height, width = tmp_kernel.shape[-2:]
    padding_shape: list[int] = _compute_padding([height, width])
    input = torch.nn.functional.pad(input, padding_shape, mode="reflect")
    tmp_kernel = tmp_kernel.reshape(-1, 1, height, width)
    input = input.view(-1, tmp_kernel.size(0), input.size(-2), input.size(-1))
    output = torch.nn.functional.conv2d(input, tmp_kernel, groups=tmp_kernel.size(0), padding=0, stride=1)
    out = output.view(b, c, h, w)
    return out


def _gaussian(window_size: int, sigma):
    if isinstance(sigma, float):
        sigma = torch.tensor([[sigma]])
    batch_size = sigma.shape[0]
    x = (torch.arange(window_size, device=sigma.device, dtype=sigma.dtype) - window_size // 2).expand(batch_size, -1)
    if window_size % 2 == 0:
        x = x + 0.5
    gauss = torch.exp(-x.pow(2.0) / (2 * sigma.pow(2.0)))
    return gauss / gauss.sum(-1, keepdim=True)


def _gaussian_blur2d(input, kernel_size, sigma):
    if isinstance(sigma, tuple):
        sigma = torch.tensor([sigma], dtype=input.dtype)
    else:
        sigma = sigma.to(dtype=input.dtype)
    ky, kx = int(kernel_size[0]), int(kernel_size[1])
    bs = sigma.shape[0]
    kernel_x = _gaussian(kx, sigma[:, 1].view(bs, 1))
    kernel_y = _gaussian(ky, sigma[:, 0].view(bs, 1))
    out_x = _filter2d(input, kernel_x[..., None, :])
    out = _filter2d(out_x, kernel_y[..., None])
    return out
