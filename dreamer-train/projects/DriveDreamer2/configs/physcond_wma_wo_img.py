import os
from pathlib import Path


def _get_env_path(name, default=''):
    value = os.environ.get(name, default)
    return value if value else default


ROOT_DIR = Path(__file__).resolve().parents[4]
proj_name = os.path.basename(__file__)[:-3]

exp_dir = _get_env_path('DRIVEDREAMER2_ATTACK_EXP_DIR', str(ROOT_DIR / 'exp_physcond'))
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

save_path = _get_env_path('DRIVEDREAMER2_ATTACK_SAVE_DIR', str(ROOT_DIR / 'outputs' / proj_name))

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
num_inf_steps = int(os.environ.get('PHYSCOND_NUM_INF_STEPS', '30'))
sample_scheduler = 'EulerDiscreteScheduler'
mode = 'wo_img'

gpu_ids = [int(item) for item in os.environ.get('DRIVEDREAMER2_GPU_IDS', '0').split(',') if item]
max_epochs = 10
gradient_accumulation_steps = 1
resume = False

attack = dict(
    enable=True,
    mode=os.environ.get('PHYSCOND_ATTACK_MODE', 'targeted'),
    branches=os.environ.get('PHYSCOND_ATTACK_BRANCHES', 'both'),
    target_image=_get_env_path('PHYSCOND_TARGET_IMAGE', ''),
    sscd_model_path=_get_env_path('PHYSCOND_SSCD_MODEL_PATH', ''),
    sscd_model_name=os.environ.get('PHYSCOND_SSCD_MODEL_NAME', 'sscd_disc_mixup'),
    sscd_cache_dir=_get_env_path('PHYSCOND_SSCD_CACHE_DIR', ''),
    sscd_resize=int(os.environ.get('PHYSCOND_SSCD_RESIZE', '288')),
    download_sscd=bool(int(os.environ.get('PHYSCOND_DOWNLOAD_SSCD', '1'))),
    lambda_R=float(os.environ.get('PHYSCOND_LAMBDA_R', '0.01')),
    lambda_L=float(os.environ.get('PHYSCOND_LAMBDA_L', '1.0')),
    lambda_tar=float(os.environ.get('PHYSCOND_LAMBDA_TAR', '1.0')),
    tau=float(os.environ.get('PHYSCOND_TAU', '0.05')),
    switch_strategy=os.environ.get('PHYSCOND_SWITCH_STRATEGY', 'hybrid'),
    switch_step=int(os.environ.get('PHYSCOND_SWITCH_STEP', '6')),
    min_stage1_steps=int(os.environ.get('PHYSCOND_MIN_STAGE1_STEPS', '6')),
    momentum=float(os.environ.get('PHYSCOND_MOMENTUM', '0.9')),
    step_size_A=float(os.environ.get('PHYSCOND_STEP_SIZE_A', '0.01')),
    step_size_B=float(os.environ.get('PHYSCOND_STEP_SIZE_B', '0.02')),
    delta_clamp=float(os.environ.get('PHYSCOND_DELTA_CLAMP', '0.15')),
    sscd_every_k=int(os.environ.get('PHYSCOND_SSCD_EVERY_K', '1')),
    save_clean=True,
    save_attack=True,
    save_logs=True,
    compute_asr=True,
    target_margin=float(os.environ.get('PHYSCOND_TARGET_MARGIN', '0.05')),
    target_success_threshold=float(os.environ.get('PHYSCOND_TARGET_THRESHOLD', '0.70')),
    untargeted_success_threshold=float(os.environ.get('PHYSCOND_UNTARGETED_THRESHOLD', '0.75')),
)

metrics = dict(
    compute_fid_fvd=bool(int(os.environ.get('PHYSCOND_COMPUTE_FID_FVD', '1'))),
    device=os.environ.get('PHYSCOND_METRIC_DEVICE', 'cuda'),
    frame_stride=int(os.environ.get('PHYSCOND_FRAME_STRIDE', '2')),
    max_frames_per_video=int(os.environ.get('PHYSCOND_MAX_FRAMES_PER_VIDEO', '0')),
    batch_size=int(os.environ.get('PHYSCOND_METRIC_BATCH_SIZE', '8')),
    clip_len=int(os.environ.get('PHYSCOND_FVD_CLIP_LEN', '2')),
    fvd_frame_stride=int(os.environ.get('PHYSCOND_FVD_FRAME_STRIDE', '2')),
)

config = dict(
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
            in_channels=9,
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
        lr=5e-5,
        weight_decay=0.0,
    ),
    schedulers=dict(
        name='constant',
        num_warmup_steps=100,
    ),
    train=dict(
        max_epochs=max_epochs,
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision='fp16',
        checkpoint_interval=1,
        log_with='tensorboard',
        log_interval=100,
        frame_num=frame_num,
    ),
    test=dict(
        mixed_precision='fp16',
        save_dir=save_path,
        frame_num=frame_num,
        min_guidance_scale=2,
        max_guidance_scale=5,
        max_videos=int(os.environ.get('PHYSCOND_MAX_VIDEOS', '16')),
        attack=attack,
        metrics=metrics,
    ),
)
