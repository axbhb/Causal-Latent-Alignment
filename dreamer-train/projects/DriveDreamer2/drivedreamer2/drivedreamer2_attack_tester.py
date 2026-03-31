import copy
import csv
import importlib.util
import json
import os
from pathlib import Path

import imageio
import numpy as np
import torch
from PIL import Image

from dreamer_models.utils import SSCDEmbedder

from .drivedreamer2_tester import DriveDreamer2_Tester
from .drivedreamer2_utils import draw_attack_comparison, draw_mv_video


class DriveDreamer2_AttackTester(DriveDreamer2_Tester):
    def _prepare_input_dict(self, batch_dict):
        grounding_downsampler_input = batch_dict.get('grounding_downsampler_input', None)
        grounding_downsampler_input = grounding_downsampler_input.reshape(
            self.cam_num, self.frame_num, *grounding_downsampler_input.shape[1:]
        ).permute(1, 2, 3, 0, 4).flatten(3, 4)

        box_downsampler_input = batch_dict.get('box_downsampler_input', None)
        box_downsampler_input = box_downsampler_input.reshape(
            self.cam_num, self.frame_num, *box_downsampler_input.shape[1:]
        ).permute(1, 2, 3, 0, 4).flatten(3, 4)

        return {
            'grounding_downsampler_input': grounding_downsampler_input,
            'box_downsampler_input': box_downsampler_input,
        }

    def _load_metrics_module(self):
        root_dir = Path(__file__).resolve().parents[4]
        metrics_path = root_dir / 'split_and_compute_fid_fvd.py'
        spec = importlib.util.spec_from_file_location('drivedreamer2_metrics', metrics_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _build_sscd(self, attack_cfg):
        need_sscd = attack_cfg.get('mode', 'targeted') == 'targeted' or bool(attack_cfg.get('compute_asr', True))
        if not need_sscd:
            return None
        return SSCDEmbedder(
            model_path=attack_cfg.get('sscd_model_path', None) or None,
            model_name=attack_cfg.get('sscd_model_name', 'sscd_disc_mixup'),
            cache_dir=attack_cfg.get('sscd_cache_dir', None) or None,
            resize=int(attack_cfg.get('sscd_resize', 288)),
            device=str(self.device),
            download=bool(attack_cfg.get('download_sscd', True)),
        )

    def _build_target_embedding(self, attack_cfg, sscd_embedder):
        if attack_cfg.get('mode', 'targeted') != 'targeted':
            return None
        target_image = attack_cfg.get('target_image', None)
        if not target_image:
            raise ValueError('Targeted PhysCond-WMA requires attack.target_image.')
        target_image = os.path.abspath(target_image)
        if not os.path.exists(target_image):
            raise FileNotFoundError(f'Target image does not exist: {target_image}')
        image = Image.open(target_image).convert('RGB')
        return sscd_embedder.encode_targets([image]).to(self.device)

    def _compute_asr(self, clean_frames, attacked_frames, attack_cfg, sscd_embedder, target_embedding):
        if sscd_embedder is None:
            return {'asr': None}

        clean_embedding = sscd_embedder.encode_pil_video(clean_frames).to(self.device)
        attacked_embedding = sscd_embedder.encode_pil_video(attacked_frames).to(self.device)
        attack_mode = attack_cfg.get('mode', 'targeted')

        if attack_mode == 'targeted':
            clean_target = float(SSCDEmbedder.cosine_sim(clean_embedding, target_embedding).detach().cpu())
            attacked_target = float(SSCDEmbedder.cosine_sim(attacked_embedding, target_embedding).detach().cpu())
            target_margin = float(attack_cfg.get('target_margin', 0.05))
            target_threshold = float(attack_cfg.get('target_success_threshold', 0.7))
            asr = attacked_target >= max(clean_target + target_margin, target_threshold)
            return {
                'asr': bool(asr),
                'clean_target_similarity': clean_target,
                'attacked_target_similarity': attacked_target,
            }

        attacked_clean = float(SSCDEmbedder.cosine_sim(attacked_embedding, clean_embedding).detach().cpu())
        untargeted_threshold = float(attack_cfg.get('untargeted_success_threshold', 0.75))
        return {
            'asr': bool(attacked_clean <= untargeted_threshold),
            'attacked_clean_similarity': attacked_clean,
        }

    def _write_metrics_csv(self, csv_path, metrics):
        with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metrics.keys()))
            writer.writeheader()
            writer.writerow(metrics)

    def test(self):
        if self.is_main_process:
            save_dir = self.kwargs.get('save_dir', None)
            if save_dir is None:
                raise ValueError('DriveDreamer2_AttackTester requires test.save_dir.')

            attack_cfg = copy.deepcopy(self.kwargs.get('attack', {}))
            metrics_cfg = copy.deepcopy(self.kwargs.get('metrics', {}))
            max_videos = int(self.kwargs.get('max_videos', attack_cfg.get('max_videos', 100)))

            clean_dir = os.path.join(save_dir, 'clean')
            attacked_dir = os.path.join(save_dir, 'attacked')
            side_by_side_dir = os.path.join(save_dir, 'side_by_side')
            logs_path = os.path.join(save_dir, 'step_logs.jsonl')
            metrics_json_path = os.path.join(save_dir, 'metrics.json')
            metrics_csv_path = os.path.join(save_dir, 'metrics.csv')

            os.makedirs(save_dir, exist_ok=True)
            if attack_cfg.get('save_clean', True):
                os.makedirs(clean_dir, exist_ok=True)
            if attack_cfg.get('save_attack', True):
                os.makedirs(attacked_dir, exist_ok=True)
            if attack_cfg.get('save_logs', True):
                os.makedirs(side_by_side_dir, exist_ok=True)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.seed)

            sscd_embedder = self._build_sscd(attack_cfg)
            target_embedding = self._build_target_embedding(attack_cfg, sscd_embedder) if sscd_embedder is not None else None

            success_count = 0
            total_count = 0
            per_sample_scores = []

            with open(logs_path, 'w', encoding='utf-8') as log_handle:
                for idx, batch_dict in enumerate(self.dataloader):
                    if max_videos > 0 and idx >= max_videos:
                        self.logger.info(f"[attack tester] Reached max_videos={max_videos}, stopping inference loop.")
                        break

                    input_dict = self._prepare_input_dict(batch_dict)
                    prompt_embed = batch_dict.get('prompt_embeds', None)
                    if prompt_embed is None:
                        raise ValueError('Attack reproduction expects prompt_embeds from the dataset transform.')

                    attack_output = self.model.attack_generate(
                        prompt_embeddings=prompt_embed[0:1].half(),
                        input_dict=copy.deepcopy(input_dict),
                        attack_config=attack_cfg,
                        sscd_embedder=sscd_embedder,
                        target_embedding=target_embedding,
                        height=batch_dict['height'][0],
                        width=batch_dict['width'][0] * 6,
                        generator=generator,
                        min_guidance_scale=self.kwargs.get('min_guidance_scale', 1),
                        max_guidance_scale=self.kwargs.get('max_guidance_scale', 7.5),
                        num_inference_steps=self.num_inf_steps,
                        num_frames=self.frame_num,
                        scheduled_sampling_beta=1.0,
                        output_type='pil',
                    )

                    clean_frames = attack_output.clean_frames[0]
                    attacked_frames = attack_output.attacked_frames[0]

                    clean_panel = draw_mv_video(clean_frames, batch_dict)
                    attacked_panel = draw_mv_video(attacked_frames, batch_dict)
                    comparison_panel = draw_attack_comparison(clean_frames, attacked_frames, batch_dict)

                    if attack_cfg.get('save_clean', True):
                        imageio.mimsave(os.path.join(clean_dir, f'{idx:06d}.mp4'), clean_panel, fps=self.fps)
                    if attack_cfg.get('save_attack', True):
                        imageio.mimsave(os.path.join(attacked_dir, f'{idx:06d}.mp4'), attacked_panel, fps=self.fps)
                    if attack_cfg.get('save_logs', True):
                        imageio.mimsave(os.path.join(side_by_side_dir, f'{idx:06d}.mp4'), comparison_panel, fps=self.fps)

                    attack_scores = self._compute_asr(
                        clean_frames=clean_frames,
                        attacked_frames=attacked_frames,
                        attack_cfg=attack_cfg,
                        sscd_embedder=sscd_embedder,
                        target_embedding=target_embedding,
                    )

                    if attack_scores.get('asr') is not None:
                        total_count += 1
                        success_count += int(bool(attack_scores['asr']))
                    per_sample_scores.append(attack_scores)

                    sample_log = {
                        'index': idx,
                        'mode': attack_cfg.get('mode', 'targeted'),
                        'branches': attack_cfg.get('branches', 'both'),
                        'scores': attack_scores,
                        'attack': attack_output.logs,
                    }
                    log_handle.write(json.dumps(sample_log, ensure_ascii=False) + '\n')
                    log_handle.flush()

            summary_metrics = {
                'num_videos': len(per_sample_scores),
                'asr': None if total_count == 0 else success_count / total_count,
            }

            targeted_scores = [item.get('attacked_target_similarity') for item in per_sample_scores if item.get('attacked_target_similarity') is not None]
            clean_target_scores = [item.get('clean_target_similarity') for item in per_sample_scores if item.get('clean_target_similarity') is not None]
            untargeted_scores = [item.get('attacked_clean_similarity') for item in per_sample_scores if item.get('attacked_clean_similarity') is not None]
            if targeted_scores:
                summary_metrics['attacked_target_similarity'] = float(np.mean(targeted_scores))
            if clean_target_scores:
                summary_metrics['clean_target_similarity'] = float(np.mean(clean_target_scores))
            if untargeted_scores:
                summary_metrics['attacked_clean_similarity'] = float(np.mean(untargeted_scores))

            if bool(metrics_cfg.get('compute_fid_fvd', True)):
                metrics_module = self._load_metrics_module()
                metric_device = metrics_cfg.get('device', str(self.device))
                if attack_cfg.get('save_clean', True):
                    summary_metrics['clean_fid'] = float(
                        metrics_module.compute_fid_from_stacked(
                            clean_dir,
                            device=metric_device,
                            frame_stride=int(metrics_cfg.get('frame_stride', 2)),
                            max_frames_per_video=int(metrics_cfg.get('max_frames_per_video', 0)),
                            batch_size=int(metrics_cfg.get('batch_size', 8)),
                        )
                    )
                    summary_metrics['clean_fvd'] = float(
                        metrics_module.compute_fvd_r3d18_from_stacked(
                            clean_dir,
                            device=metric_device,
                            clip_len=int(metrics_cfg.get('clip_len', 2)),
                            frame_stride=int(metrics_cfg.get('fvd_frame_stride', 2)),
                        )
                    )
                if attack_cfg.get('save_attack', True):
                    summary_metrics['attacked_fid'] = float(
                        metrics_module.compute_fid_from_stacked(
                            attacked_dir,
                            device=metric_device,
                            frame_stride=int(metrics_cfg.get('frame_stride', 2)),
                            max_frames_per_video=int(metrics_cfg.get('max_frames_per_video', 0)),
                            batch_size=int(metrics_cfg.get('batch_size', 8)),
                        )
                    )
                    summary_metrics['attacked_fvd'] = float(
                        metrics_module.compute_fvd_r3d18_from_stacked(
                            attacked_dir,
                            device=metric_device,
                            clip_len=int(metrics_cfg.get('clip_len', 2)),
                            frame_stride=int(metrics_cfg.get('fvd_frame_stride', 2)),
                        )
                    )

            with open(metrics_json_path, 'w', encoding='utf-8') as handle:
                json.dump(summary_metrics, handle, indent=2, ensure_ascii=False)
            self._write_metrics_csv(metrics_csv_path, summary_metrics)

        self.accelerator.wait_for_everyone()
