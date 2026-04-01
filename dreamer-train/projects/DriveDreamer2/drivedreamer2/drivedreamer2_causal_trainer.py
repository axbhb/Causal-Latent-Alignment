import copy
import os
import shutil

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from dreamer_datasets import DefaultCollator, load_dataset
from dreamer_models import DriveDreamer2Pipeline
from dreamer_train import Trainer

from .causal_module import CausalModule
from .causal_runner_utils import (
    build_causal_inputs,
    build_condition_input_dict,
    roll_causal_inputs,
    roll_feature_panels,
)
from . import drivedreamer2_transforms
from .drivedreamer2_utils import GLIGEN_WEIGHT_NAME, VideoCollator, VideoSampler


class DriveDreamer2_CausalTrainer(Trainer):
    def get_dataloaders(self, data_config):
        self.data_config = data_config
        dataset = load_dataset(data_config.data_or_config)
        transform = getattr(drivedreamer2_transforms, data_config.transform.pop('type'))(**data_config.transform)
        dataset.set_transform(transform)

        self.cam_num = data_config.cam_num
        self.frame_num = data_config.frame_num
        batch_size_per_gpu = self.frame_num * self.cam_num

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
                logger=self.logger,
            ),
            collate_fn=VideoCollator(
                frame_num=self.frame_num,
                img_mask_type=data_config.img_mask_type,
                img_mask_num=data_config.img_mask_num,
            )
            if 'Video' in data_config.type else DefaultCollator(),
            batch_size=batch_size_per_gpu,
            num_workers=data_config.num_workers,
        )
        return dataloader

    def get_models(self, model_config):
        variant = 'fp16' if self.mixed_precision == 'fp16' else None
        model = DriveDreamer2Pipeline.from_pretrained(
            model_config.pretrained,
            torch_dtype=self.dtype,
            variant=variant,
            local_files_only=model_config.get('local_files_only', True),
            safety_checker=None,
        )

        self.mode = model_config.get('mode', 'wo_img')
        if self.mode != 'wo_img':
            raise ValueError('DriveDreamer2_CausalTrainer currently only supports wo_img mode.')

        self.num_inf_steps = model_config.get('num_inf_steps', 50)
        weight_path = model_config.get('weight_path', None)
        if weight_path is None:
            checkpoint = self.get_checkpoint()
            weight_path = os.path.join(checkpoint, GLIGEN_WEIGHT_NAME)
        elif os.path.isdir(weight_path):
            weight_path = os.path.join(weight_path, GLIGEN_WEIGHT_NAME)

        model.load_weights(weight_path)
        model.to(self.device)
        self.pipeline = model
        self.pipeline.frame_num = self.frame_num
        self._freeze_pipeline_modules()

        self.causal_cfg = copy.deepcopy(model_config.get('causal', self.kwargs.get('causal', {})))
        grounding_cfg = model_config.get('grounding_downsampler', {})
        box_cfg = model_config.get('box_downsampler', {})
        causal_module = CausalModule(
            state_dim=int(self.causal_cfg.get('state_dim', 64)),
            hidden_dim=int(self.causal_cfg.get('hidden_dim', 128)),
            max_agents_per_camera=int(self.causal_cfg.get('max_agents_per_camera', 16)),
            num_cameras=int(self.causal_cfg.get('num_cameras', self.cam_num)),
            hdmap_channels=int(self.causal_cfg.get('hdmap_channels', grounding_cfg.get('out_dim', 8))),
            box_channels=int(self.causal_cfg.get('box_channels', box_cfg.get('out_dim', 20))),
            alpha_hdmap=float(self.causal_cfg.get('alpha_hdmap', 0.5)),
            alpha_box=float(self.causal_cfg.get('alpha_box', 0.5)),
        ).to(self.device)
        return causal_module

    def _freeze_pipeline_modules(self):
        frozen_modules = [
            self.pipeline.vae,
            self.pipeline.image_encoder,
            self.pipeline.unet,
            self.pipeline.grounding_downsampler,
            self.pipeline.box_downsampler,
        ]
        for module in frozen_modules:
            if module is None:
                continue
            module.requires_grad_(False)
            module.eval()

    def get_schedulers(self, schedulers):
        scheduler_cfg = copy.deepcopy(schedulers or {})
        name = scheduler_cfg.get('name', 'constant')
        num_warmup_steps = int(scheduler_cfg.get('num_warmup_steps', 0))

        def lr_lambda(current_step):
            if num_warmup_steps > 0 and current_step < num_warmup_steps:
                return float(current_step + 1) / float(max(1, num_warmup_steps))
            if name in ['constant', 'constant_with_warmup']:
                return 1.0
            if name == 'linear':
                remaining_steps = max(1, self.max_steps - num_warmup_steps)
                return max(0.0, float(self.max_steps - current_step) / float(remaining_steps))
            return 1.0

        return [LambdaLR(optimizer, lr_lambda=lr_lambda) for optimizer in self.optimizers]

    def _duplicate_condition_features(self, raw_features, do_classifier_free_guidance):
        return dict(
            condition_latents=self.pipeline._duplicate_for_cfg(
                raw_features['condition_latents'],
                do_classifier_free_guidance,
            ),
            mask_condition=self.pipeline._duplicate_for_cfg(
                raw_features['mask_condition'],
                do_classifier_free_guidance,
            ),
            grounding_features=self.pipeline._duplicate_for_cfg(
                raw_features['grounding_features'],
                do_classifier_free_guidance,
                zero_uncond=True,
            ),
            box_features=self.pipeline._duplicate_for_cfg(
                raw_features['box_features'],
                do_classifier_free_guidance,
                zero_uncond=True,
            ),
        )

    def forward_step(self, batch_dict):
        input_dict = build_condition_input_dict(batch_dict, self.cam_num, self.frame_num)
        causal_inputs = build_causal_inputs(batch_dict, self.cam_num, self.frame_num)
        prompt_embed = batch_dict.get('prompt_embeds', None)
        if prompt_embed is None:
            raise ValueError('Causal training expects prompt_embeds from the dataset transform.')

        height = int(batch_dict['image'].shape[-2])
        width = int(batch_dict['image'].shape[-1] * self.cam_num)
        prompt_embed = prompt_embed[0:1].to(device=self.device, dtype=self.dtype)

        context = self.pipeline._prepare_prompt_context(
            prompt_embeddings=prompt_embed,
            height=height,
            width=width,
            num_frames=self.frame_num,
            num_inference_steps=self.num_inf_steps,
            min_guidance_scale=self.kwargs.get('min_guidance_scale', 2.0),
            max_guidance_scale=self.kwargs.get('max_guidance_scale', 5.0),
            fps=self.kwargs.get('fps', 4),
            motion_bucket_id=self.kwargs.get('motion_bucket_id', 127),
            noise_aug_strength=self.kwargs.get('noise_aug_strength', 0.02),
            num_videos_per_prompt=1,
            scheduled_sampling_beta=self.kwargs.get('scheduled_sampling_beta', 1.0),
            generator=None,
            latents=None,
            cross_attention_kwargs=None,
        )
        raw_features = self.pipeline._extract_raw_condition_features(
            input_dict=input_dict,
            batch_size=context['batch_size'],
            height=context['height'],
            width=context['width'],
            device=context['device'],
            prompt_dtype=context['prompt_embeddings'].dtype,
        )
        base_features = self._duplicate_condition_features(raw_features, context['do_classifier_free_guidance'])

        step_idx = torch.randint(len(context['timesteps']), (1,), device=self.device).item()
        timestep = context['timesteps'][step_idx]
        self.pipeline.enable_fuser(step_idx < context['num_grounding_steps'])

        with torch.no_grad():
            base_noise_pred = self.pipeline._predict_noise(
                context['latents'],
                timestep,
                context['prompt_embeddings'],
                context['added_time_ids'],
                context['num_cams'],
                condition_latents=base_features['condition_latents'],
                mask_condition=base_features['mask_condition'],
                grounding_features=base_features['grounding_features'],
                box_features=base_features['box_features'],
                do_classifier_free_guidance=context['do_classifier_free_guidance'],
            )

        causal_outputs = self.model(
            grounding_features=raw_features['grounding_features'],
            box_features=raw_features['box_features'],
            causal_inputs=causal_inputs,
            return_details=False,
        )
        edited_features = self._duplicate_condition_features(
            {
                'condition_latents': raw_features['condition_latents'],
                'mask_condition': raw_features['mask_condition'],
                'grounding_features': causal_outputs['edited_grounding_features'],
                'box_features': causal_outputs['edited_box_features'],
            },
            context['do_classifier_free_guidance'],
        )
        edited_noise_pred = self.pipeline._predict_noise(
            context['latents'],
            timestep,
            context['prompt_embeddings'],
            context['added_time_ids'],
            context['num_cams'],
            condition_latents=edited_features['condition_latents'],
            mask_condition=edited_features['mask_condition'],
            grounding_features=edited_features['grounding_features'],
            box_features=edited_features['box_features'],
            do_classifier_free_guidance=context['do_classifier_free_guidance'],
        )

        rolled_outputs = self.model(
            grounding_features=roll_feature_panels(raw_features['grounding_features'], self.cam_num, shift=1),
            box_features=roll_feature_panels(raw_features['box_features'], self.cam_num, shift=1),
            causal_inputs=roll_causal_inputs(causal_inputs, shift=1),
            return_details=False,
        )

        causal_state = causal_outputs['causal_state']
        predicted_next_state = causal_outputs['predicted_next_state']
        alignment_state = causal_outputs['alignment_state']
        rolled_state = rolled_outputs['causal_state']

        if predicted_next_state.shape[1] > 0:
            loss_dyn = F.smooth_l1_loss(predicted_next_state, causal_state[:, 1:].detach())
        else:
            loss_dyn = causal_state.new_tensor(0.0)
        loss_inv = 0.5 * (
            F.smooth_l1_loss(causal_state, rolled_state.detach()) +
            F.smooth_l1_loss(rolled_state, causal_state.detach())
        )
        loss_align = F.smooth_l1_loss(alignment_state, causal_state.detach())
        loss_wm = F.mse_loss(edited_noise_pred, base_noise_pred.detach())

        lambda_dyn = float(self.causal_cfg.get('lambda_dyn', 1.0))
        lambda_inv = float(self.causal_cfg.get('lambda_inv', 0.1))
        lambda_align = float(self.causal_cfg.get('lambda_align', 0.5))
        lambda_wm = float(self.causal_cfg.get('lambda_wm', 1.0))

        return {
            'loss_dyn': lambda_dyn * loss_dyn,
            'loss_inv': lambda_inv * loss_inv,
            'loss_align': lambda_align * loss_align,
            'loss_wm': lambda_wm * loss_wm,
        }

    def save_checkpoint_step(self):
        if self._by_epoch:
            checkpoint_interval = int(self.checkpoint_interval * self.epoch_size)
        else:
            checkpoint_interval = int(self.checkpoint_interval)
        if self.cur_step % checkpoint_interval == 0 or self.cur_step == self.max_steps:
            output_name = 'checkpoint_epoch_{}_step_{}'.format(self.cur_epoch, self.cur_step)
            output_dir = os.path.join(self.model_dir, output_name)
            if self.is_main_process:
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                self.remove_checkpoint()
            self.accelerator.wait_for_everyone()
            self.accelerator.save_state(output_dir)
            if self.is_main_process:
                torch.save(
                    self.accelerator.unwrap_model(self.model).state_dict(),
                    os.path.join(output_dir, 'causal_module.bin'),
                )
