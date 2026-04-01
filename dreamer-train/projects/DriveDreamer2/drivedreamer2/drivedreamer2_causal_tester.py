import copy
import os

import imageio
import torch

from .causal_module import CausalModule
from .causal_runner_utils import build_causal_inputs, build_condition_input_dict
from .drivedreamer2_tester import DriveDreamer2_Tester
from .drivedreamer2_utils import draw_mv_video


class DriveDreamer2_CausalTester(DriveDreamer2_Tester):
    def get_models(self, model_config):
        model = super().get_models(model_config)
        causal_cfg = copy.deepcopy(model_config.get('causal', self.kwargs.get('causal', {})))
        self.causal_cfg = causal_cfg
        self.causal_module = None
        if bool(causal_cfg.get('enable', False)):
            grounding_cfg = model_config.get('grounding_downsampler', {})
            box_cfg = model_config.get('box_downsampler', {})
            self.causal_module = CausalModule(
                state_dim=int(causal_cfg.get('state_dim', 64)),
                hidden_dim=int(causal_cfg.get('hidden_dim', 128)),
                max_agents_per_camera=int(causal_cfg.get('max_agents_per_camera', 16)),
                num_cameras=int(causal_cfg.get('num_cameras', self.cam_num)),
                hdmap_channels=int(causal_cfg.get('hdmap_channels', grounding_cfg.get('out_dim', 8))),
                box_channels=int(causal_cfg.get('box_channels', box_cfg.get('out_dim', 20))),
                alpha_hdmap=float(causal_cfg.get('alpha_hdmap', 0.5)),
                alpha_box=float(causal_cfg.get('alpha_box', 0.5)),
            ).to(self.device, dtype=self.dtype)
            self._load_causal_weights()
            self.causal_module.eval()
        return model

    def _resolve_causal_weight_path(self):
        weight_path = self.causal_cfg.get('weight_path', '') or self.kwargs.get('causal', {}).get('weight_path', '')
        if weight_path:
            if os.path.isdir(weight_path):
                candidate = os.path.join(weight_path, 'causal_module.bin')
                return candidate if os.path.exists(candidate) else None
            return weight_path if os.path.exists(weight_path) else None

        checkpoint = self.get_checkpoint()
        if checkpoint is None:
            return None
        candidate = os.path.join(checkpoint, 'causal_module.bin')
        return candidate if os.path.exists(candidate) else None

    def _load_causal_weights(self):
        weight_path = self._resolve_causal_weight_path()
        if weight_path is None:
            self.logger.info('[causal tester] No causal_module.bin found, using zero-initialized CAWM/LAM.')
            return
        state_dict = torch.load(weight_path, map_location='cpu')
        self.causal_module.load_state_dict(state_dict, strict=True)
        self.logger.info(f'[causal tester] Loaded causal weights from {weight_path}')

    def test(self):
        if self.is_main_process:
            save_dir = self.kwargs.get('save_dir', None)
            os.makedirs(save_dir, exist_ok=True)
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.seed)
            max_videos = int(self.kwargs.get('max_videos', 100))

            idx = 0
            for batch_dict in self.dataloader:
                if max_videos > 0 and idx >= max_videos:
                    self.logger.info(f"[causal tester] Reached max_videos={max_videos}, stopping inference loop.")
                    break

                input_dict = build_condition_input_dict(batch_dict, self.cam_num, self.frame_num)
                causal_inputs = build_causal_inputs(batch_dict, self.cam_num, self.frame_num)
                prompt_embed = batch_dict.get('prompt_embeds', None)
                if prompt_embed is None:
                    raise ValueError('Causal testing expects prompt_embeds from the dataset transform.')

                images = self.model(
                    prompt_embed[0:1].to(device=self.device, dtype=self.dtype),
                    input_dict=copy.deepcopy(input_dict),
                    height=batch_dict['height'][0],
                    width=batch_dict['width'][0] * self.cam_num,
                    generator=generator,
                    min_guidance_scale=self.kwargs.get('min_guidance_scale', 1),
                    max_guidance_scale=self.kwargs.get('max_guidance_scale', 7.5),
                    num_inference_steps=self.num_inf_steps,
                    num_frames=self.frame_num,
                    scheduled_sampling_beta=1.0,
                    causal_module=self.causal_module,
                    causal_inputs=causal_inputs,
                    first_frame=True,
                )
                images = images.frames[0]
                if save_dir is not None:
                    images = draw_mv_video(images, batch_dict)
                    imageio.mimsave(os.path.join(save_dir, '{:06d}.mp4'.format(idx)), images, fps=self.fps)
                idx += 1

        self.accelerator.wait_for_everyone()
