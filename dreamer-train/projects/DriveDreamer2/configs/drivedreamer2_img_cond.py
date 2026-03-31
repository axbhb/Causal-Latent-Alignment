import os
import json
# ============= PATH ===================
proj_name = os.path.basename(__file__)[:-3]
exp_dir = '/share/guozhix/DriveDreamer2-main/train'  # PATH TO YOUR EXPERIMENT FOLDER
project_dir = os.path.join(exp_dir, proj_name)
train_data = '/share/guozhix/DriveDreamer-main/data/dreamer_dataset/v1.0-mini/cam_all_train/v0.0.2'
test_data = r'F:\DriveDreamer-main\data\dreamer_dataset\v1.0-mini\cam_all_train\v0.0.2'
embed_map_path = '/share/guozhix/DriveDreamer2-main/clip_text_transform_after_pool_panoramic.pkl'

weight_path = '/share/guozhix/DriveDreamer2-main/pretrained_models/drivedreamer2_img_cond/pytorch_gligen_weights.bin' # PATH TO YOUR MODEL  set None to load the latest checkpoint in your project_dir
save_path = '/share/guozhix/DriveDreamer2-main/result/drivedreamer2_img_cond' # PATH FOR SAVING GENERATED VIDEO

# ============= Data Parameters =================
resolution=(256, 448)
frame_num = 8
hz_factor = int(12/1)
view = 'CAM_FRONT' #'CAM_FRONT', 'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'ALL'
cam_num = 6
is_multiview = cam_num>1
img_mask_type = None
img_mask_num = 0
# ============= Model Parameters =================
gd_add_channel = 8
box_add_channel = 20
num_inf_steps = 30
sample_scheduler = 'EulerDiscreteScheduler'
mode = 'img_cond' # ['img_cond','video_cond','wo_img']
# ============= Train Parameters =================
gpu_ids = [0]
max_epochs = 10
gradient_accumulation_steps = 1
resume = False
# ============== mapping ==============
replace_image = dict(
    enable=False,  # ← 改 True 开启
    mapping_json='/share/guozhix/DriveDreamer2-main/mapping/mapping_n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404_jpg.json',
    edited_image='/share/guozhix/DriveDreamer2-main/mapping/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg',
)

def _build_override_map_from_config(repl_cfg):
    """
    把 {mapping_json, edited_image} 转换成 Transform 可直接使用的 override_map（dict）。
    - 支持 mapping_json 是 dict（单条）或 list（多条）。
    - 读取到的每条记录会附加字段 edited_image=你给的替换图路径。
    返回形如：{"records": [ {...}, {...} ]}
    """
    if not repl_cfg or not repl_cfg.get("enable", False):
        return None

    mapping_path = repl_cfg.get("mapping_json") or ""
    edited_path  = repl_cfg.get("edited_image") or ""
    if not os.path.isfile(mapping_path):
        print(f"[replace_image] mapping_json 不存在：{mapping_path}；忽略替换功能。")
        return None
    if not os.path.isfile(edited_path):
        print(f"[replace_image] edited_image 不存在：{edited_path}；忽略替换功能。")
        return None

    try:
        with open(mapping_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as e:
        print(f"[replace_image] 读取 {mapping_path} 失败：{e}；忽略替换功能。")
        return None

    records = []
    if isinstance(obj, list):
        for rec in obj:
            if isinstance(rec, dict):
                rec = {**rec, "edited_image": edited_path}
                records.append(rec)
    elif isinstance(obj, dict):
        rec = {**obj, "edited_image": edited_path}
        records.append(rec)
    else:
        print(f"[replace_image] mapping_json 格式异常（{type(obj)}）。应为 dict 或 list。")
        return None

    return {"records": records}

_override_map_for_test = _build_override_map_from_config(replace_image)


config = dict(
    resume=resume,
    project_dir=project_dir,
    launch=dict(
        # gpu_ids=[3,4,5,6],
        gpu_ids=gpu_ids,
    ),
    dataloaders=dict(
        train=dict(
            type='Video',
            data_or_config=train_data,
            frame_num=frame_num,
            cam_num=cam_num,
            num_workers=0,
            transform=dict(
                type='DriveDreamer2_Transform',
                embed_map_path = embed_map_path,
                text_embed_dim = 1024,
                resolution=resolution,
                gd_input_name='image_hdmap',
                bd_input_name='image_box',
                box_normal = True,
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
                embed_map_path = embed_map_path,
                text_embed_dim = 1024,
                resolution=resolution,
                gd_input_name='image_hdmap',
                bd_input_name='image_box',
                box_normal = True,
                is_train=False,
                override_map=_override_map_for_test if replace_image.get("enable", False) else None,
            ),
            shuffle=True,
            hz_factor=hz_factor,
            is_multiview=is_multiview,
            view=view,
            img_mask_type=img_mask_type,
            img_mask_num=img_mask_num,
            fps = 4
        ),
    ),
    models=dict(
        pretrained='/share/guozhix/DriveDreamer-main/models/huggingface/models--stabilityai--stable-video-diffusion-img2vid-xt-1-1',
        text_encoder_pretrained='/share/guozhix/DriveDreamer2-main/models/huggingface/models--cerspense--zeroscope_v2_576w',
        # checkpoint='PATH/TO/YOUR/CHECKPOINT', # resume training
        weight_path=weight_path,
        mode = mode,
        enable_gradient_checkpointing=False,
        local_files_only = True,
        train_temp = True,
        pipeline_name='DriveDreamer2Pipeline',
        add_in_channels=gd_add_channel+box_add_channel,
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
            num_attention_heads=(5,10,20,20),
            projection_class_embeddings_input_dim=768,
            transformer_layers_per_block=1,
            layers_per_block=2,
            sample_size=96,
            in_channels=8,
            out_channels=4,
            down_block_types=("CrossAttnDownBlockSpatioTemporal", "CrossAttnDownBlockSpatioTemporal", "CrossAttnDownBlockSpatioTemporal", "DownBlockSpatioTemporal"),
            up_block_types=("UpBlockSpatioTemporal", "CrossAttnUpBlockSpatioTemporal", "CrossAttnUpBlockSpatioTemporal", "CrossAttnUpBlockSpatioTemporal"),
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
        # checkpoint_total_limit=2,
        log_with='tensorboard',
        log_interval=100,
        frame_num=frame_num,
        # max_grad_norm=1.0,
    ),
    test=dict(
        mixed_precision='fp16',
        save_dir=save_path,
        frame_num=frame_num,
        min_guidance_scale=2,
        max_guidance_scale=5,
        unet_input_noise=dict(
            enable=True,
            target="both",  # "hdmap" 只加 HDMap；"box" 只加 Box；"both" 两者都加；"all_conds" 整段条件全加
            mode="gauss",  # "gauss" | "dropout" | "mask"
            sigma=0.15,  # 高斯强度；latent 特征通常 ~[-1,1]，0.02~0.10 合理
            dropout_p=0.1,
            mask_p=0.1,
            clamp_after=False,  # 如需限制范围可设 True

            cond_order="latent_first",
            seed=42,

            # 用于定位切片（按实际权重/配置填写）
            # latent_ch 省略则自动从 pipeline.vae.config.latent_channels 读取
            latent_ch=4,
            hdmap_out_ch=8,
            box_out_ch=20,
        ),
        img_cond_broadcast=False,
        img_cond_decay_to=0.6,
        img_cond_scale=1.0,
        enable_init_blend=False,
        init_blend_alpha=0.6,
        init_blend_all_frames=False,

        gd_scale=0.6,
        box_scale=0.4,

        apply_cond_window=False,
        cond_stop_ratio=0.3,
        window_apply_to_img_cond=False,

        fuser_mode="schedule",
        scheduled_sampling_beta=0.7,
        # === 新增：AGD + SSCD ===
        attack=dict(
            enable=False,                          # 开关
            model_name="m3/sscd-copy-detection",  # SSCD 模型名（保持默认即可）
            target_images=[],                      # 目标图像（可 1 张或多张）
            untargeted=True,
            T=50,
            Delta=6,
            alpha_A=0.05,
            gamma=0.10,
            beta_pull=1.0,
            mom=0.90,
            l_hi=2.0,
            l_lo=0.5,
            sscd_every_k=1
        ),
    ),
)
