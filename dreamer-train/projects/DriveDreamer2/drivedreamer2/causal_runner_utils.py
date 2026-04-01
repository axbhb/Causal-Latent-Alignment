import copy

import torch


def build_condition_input_dict(batch_dict, cam_num, frame_num):
    grounding_downsampler_input = batch_dict.get('grounding_downsampler_input', None)
    grounding_downsampler_input = grounding_downsampler_input.reshape(
        cam_num, frame_num, *grounding_downsampler_input.shape[1:]
    ).permute(1, 2, 3, 0, 4).flatten(3, 4)

    box_downsampler_input = batch_dict.get('box_downsampler_input', None)
    box_downsampler_input = box_downsampler_input.reshape(
        cam_num, frame_num, *box_downsampler_input.shape[1:]
    ).permute(1, 2, 3, 0, 4).flatten(3, 4)

    return {
        'grounding_downsampler_input': grounding_downsampler_input,
        'box_downsampler_input': box_downsampler_input,
    }


def build_causal_inputs(batch_dict, cam_num, frame_num):
    if 'agent_tokens' not in batch_dict or 'agent_mask' not in batch_dict:
        return None

    agent_tokens = batch_dict['agent_tokens'].reshape(
        cam_num, frame_num, *batch_dict['agent_tokens'].shape[1:]
    ).permute(1, 0, 2, 3).contiguous()
    agent_mask = batch_dict['agent_mask'].reshape(
        cam_num, frame_num, *batch_dict['agent_mask'].shape[1:]
    ).permute(1, 0, 2).contiguous()
    ego_motion = batch_dict['ego_motion'].reshape(
        cam_num, frame_num, *batch_dict['ego_motion'].shape[1:]
    )[0].contiguous()
    scene_token = batch_dict['scene_token'].reshape(cam_num, frame_num)[0].contiguous()

    return {
        'agent_tokens': agent_tokens.unsqueeze(0),
        'agent_mask': agent_mask.unsqueeze(0),
        'ego_motion': ego_motion.unsqueeze(0),
        'scene_token': scene_token.unsqueeze(0),
    }


def roll_feature_panels(feature, num_cameras, shift=1):
    if feature is None:
        return None
    if feature.shape[-1] % num_cameras != 0:
        return torch.roll(feature, shifts=shift, dims=-1)
    cam_width = feature.shape[-1] // num_cameras
    reshaped = feature.reshape(*feature.shape[:-1], num_cameras, cam_width)
    rolled = torch.roll(reshaped, shifts=shift, dims=-2)
    return rolled.reshape(*feature.shape)


def roll_causal_inputs(causal_inputs, shift=1):
    if causal_inputs is None:
        return None
    rolled = copy.deepcopy(causal_inputs)
    rolled['agent_tokens'] = torch.roll(rolled['agent_tokens'], shifts=shift, dims=2)
    rolled['agent_mask'] = torch.roll(rolled['agent_mask'], shifts=shift, dims=2)
    return rolled
