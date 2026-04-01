import os
from pathlib import Path


def _get_env_path(name, default=''):
    value = os.environ.get(name, default)
    return value if value else default


ROOT_DIR = Path(__file__).resolve().parents[4]
proj_name = os.path.basename(__file__)[:-3]

exp_dir = _get_env_path('DRIVEDREAMER2_CAUSAL_EXP_DIR', str(ROOT_DIR / 'exp_causal'))
project_dir = os.path.join(exp_dir, proj_name)

train_data = _get_env_path(
    'DRIVEDREAMER2_TRAIN_DATA',
    '/mnt/pfs/datasets/giga_datasets/public_data/nuscenes/v1.0-trainval/cam_all_train/v0.0.2',
)
test_data = _get_env_path(
    'DRIVEDREAMER2_TEST_DATA',
    '/mnt/pfs/datasets/giga_datasets/public_data/nuscenes/v1.0-trainval/cam_all_val/v0.0.2',
)
embed_map_path = _get_env_path(
    'DRIVEDREAMER2_EMBED_MAP',
    '/mnt/pfs/datasets/giga_datasets/public_data/nuscenes/clip_text_transform_after_pool_panoramic.pkl',
)
weight_path = _get_env_path(
    'DRIVEDREAMER2_WO_IMG_WEIGHT',
    str(ROOT_DIR / 'pretrained_models' / 'drivedreamer2_wo_img' / 'pytorch_gligen_weights.bin'),
)
save_path = _get_env_path('DRIVEDREAMER2_CAUSAL_SAVE_DIR', str(ROOT_DIR / 'outputs' / proj_name))

resolution = (256, 448)
frame_num = 8
hz_factor = int(12 / 4)
view = 'CAM_FRONT'
cam_num = 6
is_multiview = cam_num > 1
img_mask_type = None
img_mask_num = 0

gd_add_channel = 8
box_add_channel = 20
num_inf_steps = int(os.environ.get('DRIVEDREAMER2_CAUSAL_NUM_INF_STEPS', '30'))
sample_scheduler = 'EulerDiscreteScheduler'
mode = 'wo_img'

gpu_ids = [int(item) for item in os.environ.get('DRIVEDREAMER2_GPU_IDS', '0').split(',') if item]
max_epochs = int(os.environ.get('DRIVEDREAMER2_CAUSAL_MAX_EPOCHS', '10'))
gradient_accumulation_steps = 1
resume = bool(int(os.environ.get('DRIVEDREAMER2_CAUSAL_RESUME', '0')))

causal = dict(
    enable=True,
    state_dim=int(os.environ.get('DRIVEDREAMER2_CAUSAL_STATE_DIM', '64')),
    hidden_dim=int(os.environ.get('DRIVEDREAMER2_CAUSAL_HIDDEN_DIM', '128')),
    max_agents_per_camera=int(os.environ.get('DRIVEDREAMER2_CAUSAL_MAX_AGENTS', '16')),
    num_cameras=cam_num,
    hdmap_channels=gd_add_channel,
    box_channels=box_add_channel,
    alpha_hdmap=float(os.environ.get('DRIVEDREAMER2_CAUSAL_ALPHA_HDMAP', '0.5')),
    alpha_box=float(os.environ.get('DRIVEDREAMER2_CAUSAL_ALPHA_BOX', '0.5')),
    lambda_dyn=float(os.environ.get('DRIVEDREAMER2_CAUSAL_LAMBDA_DYN', '1.0')),
    lambda_inv=float(os.environ.get('DRIVEDREAMER2_CAUSAL_LAMBDA_INV', '0.1')),
    lambda_align=float(os.environ.get('DRIVEDREAMER2_CAUSAL_LAMBDA_ALIGN', '0.5')),
    lambda_wm=float(os.environ.get('DRIVEDREAMER2_CAUSAL_LAMBDA_WM', '1.0')),
    weight_path=_get_env_path('DRIVEDREAMER2_CAUSAL_WEIGHT_PATH', ''),
)

config = dict(
    causal=causal,
    resume=resume,
    project_dir=project_dir,
    launch=dict(
        gpu_ids=gpu_ids,
    ),
    dataloaders=dict(
        train=dict(
            type='Video',
            data_or_config=train_data,
            frame_num=frame_num,
            cam_num=cam_num,
            num_workers=2,
            transform=dict(
                type='DriveDreamer2_Transform',
                embed_map_path=embed_map_path,
                text_embed_dim=1024,
                resolution=resolution,
                gd_input_name='image_hdmap',
                bd_input_name='image_box',
                box_normal=True,
                is_train=True,
                max_agents_per_camera=causal['max_agents_per_camera'],
            ),
            shuffle=True,
            hz_factor=hz_factor,
            is_multiview=is_multiview,
            view=view,
            img_mask_type=img_mask_type,
            img_mask_num=img_mask_num,
            resample=False,
        ),
        test=dict(
            type='Video',
            data_or_config=test_data,
            frame_num=frame_num,
            cam_num=cam_num,
            num_workers=0,
            transform=dict(
                type='DriveDreamer2_Transform',
                embed_map_path=embed_map_path,
                text_embed_dim=1024,
                resolution=resolution,
                gd_input_name='image_hdmap',
                bd_input_name='image_box',
                box_normal=True,
                is_train=False,
                max_agents_per_camera=causal['max_agents_per_camera'],
            ),
            shuffle=True,
            hz_factor=hz_factor,
            is_multiview=is_multiview,
            view=view,
            img_mask_type=img_mask_type,
            img_mask_num=img_mask_num,
            fps=4,
        ),
    ),
    models=dict(
        pretrained=os.environ.get('DRIVEDREAMER2_SVD_PRETRAINED', 'stabilityai/stable-video-diffusion-img2vid-xt-1-1'),
        text_encoder_pretrained=os.environ.get('DRIVEDREAMER2_TEXT_ENCODER_PRETRAINED', 'cerspense/zeroscope_v2_576w'),
        weight_path=weight_path,
        mode=mode,
        enable_gradient_checkpointing=False,
        local_files_only=bool(int(os.environ.get('DRIVEDREAMER2_LOCAL_FILES_ONLY', '0'))),
        train_temp=True,
        pipeline_name='DriveDreamer2Pipeline',
        add_in_channels=gd_add_channel + box_add_channel,
        causal=causal,
        grounding_downsampler=dict(
            type='GroundingDownSampler',
            out_dim=gd_add_channel,
        ),
        box_downsampler=dict(
            type='GroundingDownSampler',
            in_dim=19,
            mid_dim=32,
            out_dim=box_add_channel,
        ),
        unet=dict(
            type='UNetSpatioTemporalConditionModel',
            block_out_channels=(320, 640, 1280, 1280),
            addition_time_embed_dim=256,
            num_attention_heads=(5, 10, 20, 20),
            projection_class_embeddings_input_dim=768,
            transformer_layers_per_block=1,
            layers_per_block=2,
            sample_size=96,
            in_channels=4,
            out_channels=4,
            down_block_types=(
                "CrossAttnDownBlockSpatioTemporal",
                "CrossAttnDownBlockSpatioTemporal",
                "CrossAttnDownBlockSpatioTemporal",
                "DownBlockSpatioTemporal",
            ),
            up_block_types=(
                "UpBlockSpatioTemporal",
                "CrossAttnUpBlockSpatioTemporal",
                "CrossAttnUpBlockSpatioTemporal",
                "CrossAttnUpBlockSpatioTemporal",
            ),
            cross_attention_dim=1024,
        ),
        sample_scheduler=sample_scheduler,
        num_inf_steps=num_inf_steps,
    ),
    optimizers=dict(
        type='AdamW',
        lr=float(os.environ.get('DRIVEDREAMER2_CAUSAL_LR', '5e-5')),
        weight_decay=0.0,
    ),
    schedulers=dict(
        name='constant_with_warmup',
        num_warmup_steps=int(os.environ.get('DRIVEDREAMER2_CAUSAL_WARMUP', '100')),
    ),
    train=dict(
        max_epochs=max_epochs,
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision='fp16',
        checkpoint_interval=1,
        log_with='tensorboard',
        log_interval=100,
        frame_num=frame_num,
        min_guidance_scale=2,
        max_guidance_scale=5,
        fps=4,
        scheduled_sampling_beta=1.0,
        causal=causal,
    ),
    test=dict(
        mixed_precision='fp16',
        save_dir=save_path,
        frame_num=frame_num,
        min_guidance_scale=2,
        max_guidance_scale=5,
        max_videos=int(os.environ.get('DRIVEDREAMER2_CAUSAL_MAX_VIDEOS', '16')),
        causal=causal,
    ),
)
