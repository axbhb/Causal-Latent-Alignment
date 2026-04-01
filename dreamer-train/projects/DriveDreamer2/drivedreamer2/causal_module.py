import torch
import torch.nn as nn


def _ensure_batch_dim(value, expected_dims):
    if value is None:
        return None
    if value.dim() == expected_dims - 1:
        return value.unsqueeze(0)
    return value


class CausalModule(nn.Module):
    def __init__(
        self,
        state_dim=64,
        hidden_dim=128,
        max_agents_per_camera=16,
        num_cameras=6,
        agent_token_dim=12,
        hdmap_channels=8,
        box_channels=20,
        alpha_hdmap=0.5,
        alpha_box=0.5,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.max_agents_per_camera = max_agents_per_camera
        self.num_cameras = num_cameras
        self.agent_token_dim = agent_token_dim
        self.hdmap_channels = hdmap_channels
        self.box_channels = box_channels
        self.alpha_hdmap = alpha_hdmap
        self.alpha_box = alpha_box

        self.agent_token_encoder = nn.Sequential(
            nn.Linear(agent_token_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.map_encoder = nn.Sequential(
            nn.Linear(hdmap_channels + box_channels, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.ego_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.scene_embedding = nn.Embedding(3, hidden_dim)
        self.camera_fuser = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.frame_fuser = nn.Sequential(
            nn.Linear(hidden_dim * num_cameras, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.temporal_model = nn.GRU(
            input_size=hidden_dim,
            hidden_size=state_dim,
            num_layers=1,
            batch_first=True,
        )
        self.transition_head = nn.Sequential(
            nn.Linear(state_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.hdmap_adapter = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hdmap_channels * 2),
        )
        self.box_adapter = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, box_channels * 2),
        )
        self.alignment_projector = nn.Sequential(
            nn.Linear(hdmap_channels + box_channels, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self._init_adapters()

    def _init_adapters(self):
        for head in [self.hdmap_adapter[-1], self.box_adapter[-1]]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _masked_mean(self, values, mask, dim):
        weighted = values * mask
        denom = mask.sum(dim=dim, keepdim=False).clamp(min=1.0)
        return weighted.sum(dim=dim) / denom

    def _panel_pool(self, feature, batch_size, num_frames, device, dtype, channels):
        if feature is None:
            return torch.zeros(
                (batch_size, num_frames, self.num_cameras, channels),
                device=device,
                dtype=dtype,
            )
        if feature.shape[-1] % self.num_cameras != 0:
            pooled = feature.mean(dim=(-2, -1))
            return pooled.unsqueeze(2).expand(-1, -1, self.num_cameras, -1)
        cam_width = feature.shape[-1] // self.num_cameras
        feature = feature.reshape(batch_size, num_frames, channels, feature.shape[-2], self.num_cameras, cam_width)
        feature = feature.permute(0, 1, 4, 2, 3, 5)
        return feature.mean(dim=(-1, -2))

    def _prepare_causal_inputs(self, causal_inputs, batch_size, num_frames, device, dtype):
        causal_inputs = causal_inputs or {}
        agent_tokens = _ensure_batch_dim(causal_inputs.get('agent_tokens', None), 5)
        agent_mask = _ensure_batch_dim(causal_inputs.get('agent_mask', None), 4)
        ego_motion = _ensure_batch_dim(causal_inputs.get('ego_motion', None), 3)
        scene_token = _ensure_batch_dim(causal_inputs.get('scene_token', None), 2)

        if agent_tokens is None:
            agent_tokens = torch.zeros(
                (batch_size, num_frames, self.num_cameras, self.max_agents_per_camera, self.agent_token_dim),
                device=device,
                dtype=dtype,
            )
        else:
            agent_tokens = agent_tokens.to(device=device, dtype=dtype)

        if agent_mask is None:
            agent_mask = torch.zeros(
                (batch_size, num_frames, self.num_cameras, self.max_agents_per_camera),
                device=device,
                dtype=dtype,
            )
        else:
            agent_mask = agent_mask.to(device=device, dtype=dtype)

        if ego_motion is None:
            ego_motion = torch.zeros((batch_size, num_frames, 3), device=device, dtype=dtype)
        else:
            ego_motion = ego_motion.to(device=device, dtype=dtype)

        if scene_token is None:
            scene_token = torch.zeros((batch_size, num_frames), device=device, dtype=torch.long)
        else:
            scene_token = scene_token.to(device=device, dtype=torch.long)

        return agent_tokens, agent_mask, ego_motion, scene_token

    def _apply_adapter(self, feature, params, alpha):
        if feature is None:
            return None
        gamma, beta = params.chunk(2, dim=-1)
        gamma = gamma.to(dtype=feature.dtype).unsqueeze(-1).unsqueeze(-1)
        beta = beta.to(dtype=feature.dtype).unsqueeze(-1).unsqueeze(-1)
        return feature + alpha * (gamma * feature + beta)

    def forward(self, grounding_features=None, box_features=None, causal_inputs=None, return_details=False):
        sample_feature = grounding_features if grounding_features is not None else box_features
        if sample_feature is None:
            raise ValueError('CausalModule requires at least one condition feature tensor.')

        batch_size, num_frames = sample_feature.shape[:2]
        device = sample_feature.device
        dtype = sample_feature.dtype

        agent_tokens, agent_mask, ego_motion, scene_token = self._prepare_causal_inputs(
            causal_inputs=causal_inputs,
            batch_size=batch_size,
            num_frames=num_frames,
            device=device,
            dtype=dtype,
        )

        agent_context = self.agent_token_encoder(agent_tokens)
        agent_context = self._masked_mean(agent_context, agent_mask.unsqueeze(-1), dim=-2)

        pooled_hdmap = self._panel_pool(
            grounding_features,
            batch_size=batch_size,
            num_frames=num_frames,
            device=device,
            dtype=dtype,
            channels=self.hdmap_channels,
        )
        pooled_box = self._panel_pool(
            box_features,
            batch_size=batch_size,
            num_frames=num_frames,
            device=device,
            dtype=dtype,
            channels=self.box_channels,
        )
        map_context = self.map_encoder(torch.cat([pooled_hdmap, pooled_box], dim=-1))

        ego_context = self.ego_encoder(ego_motion).unsqueeze(2).expand(-1, -1, self.num_cameras, -1)
        scene_context = self.scene_embedding(scene_token).unsqueeze(2).expand(-1, -1, self.num_cameras, -1)
        camera_context = self.camera_fuser(torch.cat([agent_context, map_context, ego_context, scene_context], dim=-1))
        temporal_input = self.frame_fuser(camera_context.reshape(batch_size, num_frames, self.num_cameras * self.hidden_dim))
        causal_state, _ = self.temporal_model(temporal_input)

        edited_grounding = self._apply_adapter(
            grounding_features,
            self.hdmap_adapter(causal_state),
            self.alpha_hdmap,
        )
        edited_box = self._apply_adapter(
            box_features,
            self.box_adapter(causal_state),
            self.alpha_box,
        )

        pooled_edited_hdmap = (
            edited_grounding.mean(dim=(-2, -1))
            if edited_grounding is not None
            else torch.zeros((batch_size, num_frames, self.hdmap_channels), device=device, dtype=dtype)
        )
        pooled_edited_box = (
            edited_box.mean(dim=(-2, -1))
            if edited_box is not None
            else torch.zeros((batch_size, num_frames, self.box_channels), device=device, dtype=dtype)
        )
        alignment_state = self.alignment_projector(torch.cat([pooled_edited_hdmap, pooled_edited_box], dim=-1))

        if num_frames > 1:
            transition_input = torch.cat([causal_state[:, :-1], ego_motion[:, 1:]], dim=-1)
            predicted_next_state = self.transition_head(transition_input)
        else:
            predicted_next_state = causal_state.new_zeros((batch_size, 0, self.state_dim))

        outputs = {
            'edited_grounding_features': edited_grounding,
            'edited_box_features': edited_box,
            'causal_state': causal_state,
            'predicted_next_state': predicted_next_state,
            'alignment_state': alignment_state,
        }
        if return_details:
            outputs.update(
                {
                    'agent_context': agent_context,
                    'map_context': map_context,
                    'camera_context': camera_context,
                    'temporal_input': temporal_input,
                }
            )
        return outputs
