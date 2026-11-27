#!/usr/bin/env python3
"""Install Prefix-DSRL + generate 4090 train/eval configs + run GPU smoke test."""

import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys

REPO = Path("/root/autodl-tmp/RLinf") if Path("/root/autodl-tmp/RLinf").exists() else Path(__file__).resolve().parent
VENV_PY = REPO / ".venv/bin/python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

MODEL_PATH = "/root/autodl-tmp/models/RLinf-Pi05-LIBERO-SFT"


def backup_once(p: Path) -> None:
    bak = p.with_suffix(p.suffix + ".orig_bak")
    if not bak.exists():
        shutil.copy2(p, bak)


def patch_file(rel: str, marker: str, replacements: list[tuple[str, str]]) -> None:
    p = REPO / rel
    backup_once(p)
    text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if marker in text:
        print(f"[SKIP] Already patched: {rel}")
        return
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Target block not found in {rel}:\n{old[:160]}")
        text = text.replace(old, new, 1)
    p.write_text(text, encoding="utf-8", newline="\n")
    print(f"[OK] Patched: {rel}")


DSRL_PY = r'''# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.modules.compact_encoders import (
    CompactMultiQHead,
    CompactStateEncoder,
    LightweightImageEncoder64,
)
from rlinf.models.embodiment.modules.gaussian_policy import GaussianPolicy
from rlinf.models.embodiment.openpi.env_io import EnvIO
from rlinf.models.embodiment.openpi.modules import gemma, model as pi0_model
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config


class CompactPrefixEncoder(nn.Module):
    """Task-guided FiLM bottleneck over decoupled VLM vision & language prefix pools."""

    def __init__(self, vlm_dim: int = 2048, latent_dim: int = 128):
        super().__init__()
        assert latent_dim % 2 == 0, f"latent_dim must be even, got {latent_dim}"
        half_dim = latent_dim // 2
        self.vlm_dim = vlm_dim
        self.latent_dim = latent_dim

        self.vis_norm = nn.LayerNorm(vlm_dim)
        self.lang_norm = nn.LayerNorm(vlm_dim)
        self.vis_proj = nn.Sequential(
            nn.Linear(vlm_dim, half_dim),
            nn.LayerNorm(half_dim),
            nn.Tanh(),
        )
        self.lang_proj = nn.Sequential(
            nn.Linear(vlm_dim, half_dim),
            nn.LayerNorm(half_dim),
            nn.Tanh(),
        )
        self.film_gen = nn.Linear(half_dim, 2 * half_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.vis_proj[0], self.lang_proj[0]):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

    def forward(self, vlm_prefix: torch.Tensor) -> torch.Tensor:
        weight_dtype = self.vis_proj[0].weight.dtype
        x = vlm_prefix.to(dtype=weight_dtype)
        h_vis, h_lang = x.chunk(2, dim=-1)
        z_vis = self.vis_proj(self.vis_norm(h_vis))
        z_lang = self.lang_proj(self.lang_norm(h_lang))
        gamma, beta = self.film_gen(z_lang).chunk(2, dim=-1)
        z_vis_mod = z_vis * (1.0 + gamma) + beta
        return torch.cat([z_vis_mod, z_lang], dim=-1)


@dataclasses.dataclass(frozen=True)
class Pi0DSRLConfig:
    state_dim: int = 8
    action_noise_dim: int = 32
    num_q_heads: int = 10
    image_latent_dim: int = 64
    state_latent_dim: int = 64
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    use_vlm_prefix: bool = False
    prefix_latent_dim: int = 128


class Pi0DSRL(EnvIO, Pi0):
    """Off-policy DSRL: SAC in noise space with a frozen Pi0 decoder."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_env_dim: int | None = None,
        action_chunk: int | None = None,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
        dsrl_cfg: Pi0DSRLConfig | None = None,
    ):
        super().__init__(
            config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            config_name=config_name,
            state_indices=state_indices,
        )
        cfg = dsrl_cfg or Pi0DSRLConfig()
        self.dsrl_cfg = cfg
        self.use_vlm_prefix = bool(cfg.use_vlm_prefix)

        if self.use_vlm_prefix:
            dsrl_dtype = torch.float32
            vlm_dim = gemma.get_config(config.paligemma_variant).width
            obs_latent_dim = cfg.prefix_latent_dim
            self.actor_prefix_encoder = CompactPrefixEncoder(
                vlm_dim=vlm_dim, latent_dim=obs_latent_dim
            ).to(dtype=dsrl_dtype)
            self.critic_prefix_encoder = CompactPrefixEncoder(
                vlm_dim=vlm_dim, latent_dim=obs_latent_dim
            ).to(dtype=dsrl_dtype)
        else:
            dsrl_dtype = torch.bfloat16
            obs_latent_dim = cfg.image_latent_dim
            self.actor_image_encoder = LightweightImageEncoder64(
                num_images=1, latent_dim=cfg.image_latent_dim, image_size=64
            ).to(dtype=dsrl_dtype)
            self.critic_image_encoder = LightweightImageEncoder64(
                num_images=1, latent_dim=cfg.image_latent_dim, image_size=64
            ).to(dtype=dsrl_dtype)

        self.dsrl_dtype = dsrl_dtype
        input_dim = cfg.state_latent_dim + obs_latent_dim
        self.dsrl_action_noise_net = GaussianPolicy(
            input_dim=input_dim,
            output_dim=cfg.action_noise_dim,
            hidden_dims=cfg.hidden_dims,
            low=None,
            high=None,
            action_horizon=self.action_horizon,
        ).to(dtype=dsrl_dtype)
        self.actor_state_encoder = CompactStateEncoder(
            state_dim=cfg.state_dim, hidden_dim=cfg.state_latent_dim
        ).to(dtype=dsrl_dtype)
        self.critic_state_encoder = CompactStateEncoder(
            state_dim=cfg.state_dim, hidden_dim=cfg.state_latent_dim
        ).to(dtype=dsrl_dtype)
        self.q_head = CompactMultiQHead(
            state_dim=cfg.state_latent_dim,
            image_dim=obs_latent_dim,
            action_dim=cfg.action_noise_dim,
            hidden_dims=cfg.hidden_dims,
            num_q_heads=cfg.num_q_heads,
            output_dim=1,
        ).to(dtype=dsrl_dtype)
        self._mark_fsdp_wrap_names()

    @property
    def _no_split_modules(self) -> list[str] | None:
        names = super()._no_split_modules or []
        enc_cls = (
            "CompactPrefixEncoder"
            if self.use_vlm_prefix
            else "LightweightImageEncoder64"
        )
        return list(names) + [
            "GaussianPolicy",
            "CompactMultiQHead",
            enc_cls,
            "CompactStateEncoder",
        ]

    def _pool_vlm_prefix(
        self,
        prefix_out: torch.Tensor,
        prefix_mask: torch.Tensor,
        prep_obs: pi0_model.Observation,
    ) -> torch.Tensor:
        prompt_len = (
            prep_obs.tokenized_prompt.shape[1]
            if prep_obs.tokenized_prompt is not None
            else 0
        )
        img_len = prefix_out.shape[1] - prompt_len
        vis_mask = prefix_mask[:, :img_len].unsqueeze(-1).float()
        h_vis = (prefix_out[:, :img_len].float() * vis_mask).sum(
            dim=1
        ) / vis_mask.sum(dim=1).clamp(min=1.0)
        if prompt_len > 0:
            lang_mask = prefix_mask[:, img_len:].unsqueeze(-1).float()
            h_lang = (prefix_out[:, img_len:].float() * lang_mask).sum(
                dim=1
            ) / lang_mask.sum(dim=1).clamp(min=1.0)
        else:
            h_lang = torch.zeros_like(h_vis)
        return torch.cat([h_vis, h_lang], dim=-1).to(dtype=torch.bfloat16)

    @torch.no_grad()
    def extract_vlm_prefix(self, env_obs: dict[str, Any]) -> torch.Tensor:
        observation = self.env_obs_to_observation(env_obs)
        prep_obs = pi0_model.preprocess_observation(observation, train=False)
        prefix_out, prefix_mask, _ = self.build_prefix_cache(prep_obs)
        return self._pool_vlm_prefix(prefix_out, prefix_mask, prep_obs)

    def _sample_actions_from_cache(
        self,
        prep_obs: pi0_model.Observation,
        prefix_mask: torch.Tensor,
        kv_cache: tuple,
        *,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        dt = -1.0 / self.num_steps
        B = prep_obs.state.shape[0]
        device = prep_obs.state.device
        x_t = noise
        t = 1.0
        if self._config.pytorch_numerics:
            t = torch.tensor(t, device=device, dtype=torch.float32)
            dt = torch.tensor(dt, device=device, dtype=torch.float32)
        while t >= -dt / 2:
            t_tensor = (
                t.expand(B)
                if self._config.pytorch_numerics
                else torch.full((B,), t, device=device, dtype=torch.float32)
            )
            suffix_out_act = self.run_suffix(
                prep_obs, x_t, t_tensor, kv_cache, prefix_mask
            )
            v_t = self.velocity_from_suffix(suffix_out_act)
            x_t = x_t + dt * v_t
            t = t + dt
        return x_t

    def _normalize_dsrl_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        if "images" in obs:
            return obs
        if "main_images" in obs:
            return {"images": [obs["main_images"]], "states": obs["states"]}
        raise ValueError(
            f"Invalid DSRL obs format: {obs.keys()}. Expected 'images' or 'main_images'."
        )

    def _preprocess_dsrl_images(self, images, train=False):
        del train
        agentview_img = images[0] if isinstance(images, list) else images
        if agentview_img.shape[-1] == 3:
            agentview_img = agentview_img.permute(0, 3, 1, 2)
        if agentview_img.dtype == torch.uint8:
            agentview_img = agentview_img.float() / 255.0
        elif agentview_img.min() < 0:
            agentview_img = (agentview_img + 1.0) / 2.0
        agentview_img = agentview_img.clamp(0.0, 1.0)
        resized = F.interpolate(
            agentview_img, size=(64, 64), mode="bilinear", align_corners=False
        )
        return (resized * 2.0 - 1.0).unsqueeze(1)

    def _preprocess_states(self, states, dtype: torch.dtype = torch.bfloat16):
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)
        return states.to(dtype)

    def _actor_features(self, obs: dict[str, Any], train: bool = False):
        if self.use_vlm_prefix:
            device = next(self.actor_prefix_encoder.parameters()).device
            vlm_prefix = obs["vlm_prefix"].to(device=device, dtype=torch.float32)
            states = self._preprocess_states(obs["states"], dtype=torch.float32).to(
                device=device
            )
            prefix_features = self.actor_prefix_encoder(vlm_prefix)
            state_features = self.actor_state_encoder(states)
            return torch.cat([state_features, prefix_features], dim=-1)

        obs = self._normalize_dsrl_obs(obs)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"], dtype=torch.bfloat16)
        device = next(self.actor_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)
        image_features = self.actor_image_encoder(images)
        state_features = self.actor_state_encoder(states)
        return torch.cat([state_features, image_features], dim=-1)

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del kwargs
        if self.use_vlm_prefix:
            observation = self.env_obs_to_observation(env_obs)
            prep_obs = pi0_model.preprocess_observation(observation, train=False)
            prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(prep_obs)
            vlm_prefix = self._pool_vlm_prefix(prefix_out, prefix_mask, prep_obs)
            dsrl_obs = {"vlm_prefix": vlm_prefix, "states": env_obs["states"]}
            noise_actions, noise_logprob, _ = self.sac_forward(
                obs=dsrl_obs, train=False, mode=mode
            )
            noise = noise_actions.to(dtype=torch.float32)
            if noise.shape[-1] != self.action_dim:
                pad = self.action_dim - noise.shape[-1]
                noise = (
                    noise[..., : self.action_dim]
                    if pad < 0
                    else F.pad(noise, (0, pad))
                )
            model_actions = self._sample_actions_from_cache(
                prep_obs, prefix_mask, kv_cache, noise=noise
            )
            actions = self.decode_actions(model_actions, observation.state)
            B = actions.shape[0]
            forward_inputs: dict[str, Any] = {
                "action": noise_actions,
                "model_action": model_actions.reshape(B, -1).contiguous(),
            }
            if mode == "train":
                forward_inputs["curr_vlm_prefix"] = (
                    vlm_prefix.detach().cpu().contiguous()
                )
            return actions, {
                "prev_logprobs": noise_logprob,
                "prev_values": None,
                "forward_inputs": forward_inputs,
                "model_actions": model_actions,
            }

        dsrl_obs = {"images": [env_obs["main_images"]], "states": env_obs["states"]}
        noise_actions, noise_logprob, _ = self.sac_forward(
            obs=dsrl_obs, train=False, mode=mode
        )
        observation = self.env_obs_to_observation(env_obs)
        noise = noise_actions.to(dtype=torch.float32)
        if noise.shape[-1] != self.action_dim:
            pad = self.action_dim - noise.shape[-1]
            if pad < 0:
                noise = noise[..., : self.action_dim]
            else:
                noise = F.pad(noise, (0, pad))
        actions, result = self._predict_eval(observation, noise=noise)
        result["prev_logprobs"] = noise_logprob
        result["forward_inputs"]["action"] = noise_actions
        return actions, result

    def forward(self, forward_type: ForwardType = ForwardType.SAC, **kwargs):
        if kwargs.pop("extract_prefix", False):
            return self.extract_vlm_prefix(kwargs["env_obs"])
        if forward_type == ForwardType.SAC:
            return self.sac_forward(**kwargs)
        if forward_type == ForwardType.SAC_Q:
            return self.sac_q_forward(**kwargs)
        raise NotImplementedError(
            f"{type(self).__name__} only supports SAC / SAC_Q; got {forward_type!r}."
        )

    def sac_forward(
        self, obs=None, data=None, train=False, return_dist_params=False, **kwargs
    ):
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})
        features = self._actor_features(obs, train=train)
        deterministic = kwargs.get("mode", "train") == "eval"
        action_noise, logprobs = self.dsrl_action_noise_net.sample(
            features, deterministic=deterministic
        )
        dist_params = None
        if return_dist_params:
            dist = self.dsrl_action_noise_net.forward(features)
            dist_params = (dist.mean, dist.stddev)
        return action_noise, logprobs, dist_params

    def sac_q_forward(
        self,
        obs=None,
        data=None,
        actions=None,
        detach_encoder=False,
        train=False,
        **kwargs,
    ):
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})
        if actions is None:
            actions = kwargs.get("actions")

        if self.use_vlm_prefix:
            device = next(self.critic_prefix_encoder.parameters()).device
            vlm_prefix = obs["vlm_prefix"].to(device=device, dtype=torch.float32)
            states = self._preprocess_states(obs["states"], dtype=torch.float32).to(
                device=device
            )
            actions = actions.to(device=device, dtype=torch.float32)
            prefix_features = self.critic_prefix_encoder(vlm_prefix)
            state_features = self.critic_state_encoder(states)
            if detach_encoder:
                prefix_features = prefix_features.detach()
                state_features = state_features.detach()
            if actions.dim() == 3:
                actions = actions[:, 0, :]
            return self.q_head(state_features, prefix_features, actions)

        obs = self._normalize_dsrl_obs(obs)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"], dtype=torch.bfloat16)
        device = next(self.critic_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)
        actions = actions.to(device=device, dtype=torch.bfloat16)
        image_features = self.critic_image_encoder(images)
        state_features = self.critic_state_encoder(states)
        if detach_encoder:
            image_features = image_features.detach()
            state_features = state_features.detach()
        if actions.dim() == 3:
            actions = actions[:, 0, :]
        return self.q_head(state_features, image_features, actions)
'''


def apply_all_patches() -> None:
    # 1. embodied_types.py
    patch_file(
        "rlinf/data/schema/embodied_types.py",
        "def encode_prompt_bytes(",
        [
            (
                "from rlinf.envs.policy_obs import PolicyObsSpec\n"
                "from rlinf.utils.nested_dict_process import (\n"
                "    put_tensor_device,\n"
                "    split_dict,\n"
                "    stack_list_of_dict_tensor,\n"
                ")",
                "from rlinf.envs.policy_obs import PolicyObsSpec\n"
                "from rlinf.utils.nested_dict_process import (\n"
                "    put_tensor_device,\n"
                "    split_dict,\n"
                "    stack_list_of_dict_tensor,\n"
                ")\n\n"
                "_PROMPT_BYTES_WIDTH = 256\n\n\n"
                "def encode_prompt_bytes(\n"
                "    descriptions: list[str] | tuple[str, ...], width: int = _PROMPT_BYTES_WIDTH\n"
                ") -> torch.Tensor:\n"
                '    """Pack per-env prompt strings into a uint8 tensor of shape ``[B, width]``."""\n'
                "    out = torch.zeros((len(descriptions), width), dtype=torch.uint8)\n"
                "    for i, text in enumerate(descriptions):\n"
                '        raw = str(text).encode("utf-8")[:width]\n'
                "        if raw:\n"
                "            out[i, : len(raw)] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)\n"
                "    return out\n\n\n"
                "def decode_prompt_bytes(tensor: torch.Tensor) -> list[str]:\n"
                '    """Unpack a ``[B, width]`` uint8 tensor back into UTF-8 prompt strings."""\n'
                "    rows = tensor.detach().cpu().numpy()\n"
                "    prompts: list[str] = []\n"
                "    for row in rows:\n"
                '        nz = row.tobytes().rstrip(b"\\x00")\n'
                '        prompts.append(nz.decode("utf-8", errors="replace"))\n'
                "    return prompts",
            ),
            (
                "        # Task strings are rollout metadata, not tensor training inputs.\n"
                "        self.curr_obs = {\n"
                "            key: value\n"
                "            for key, value in current_obs.items()\n"
                '            if key != "task_descriptions"\n'
                "        }\n"
                "        self.next_obs = {\n"
                '            key: value for key, value in next_obs.items() if key != "task_descriptions"\n'
                "        }",
                "        # Task strings are rollout metadata, not tensor training inputs.\n"
                "        self.curr_obs = {\n"
                "            key: value\n"
                "            for key, value in current_obs.items()\n"
                '            if key != "task_descriptions"\n'
                "        }\n"
                '        if isinstance(current_obs.get("task_descriptions"), (list, tuple)):\n'
                '            self.curr_obs["prompt_bytes"] = encode_prompt_bytes(\n'
                '                current_obs["task_descriptions"]\n'
                "            )\n"
                "        self.next_obs = {\n"
                '            key: value for key, value in next_obs.items() if key != "task_descriptions"\n'
                "        }\n"
                '        if isinstance(next_obs.get("task_descriptions"), (list, tuple)):\n'
                '            self.next_obs["prompt_bytes"] = encode_prompt_bytes(\n'
                '                next_obs["task_descriptions"]\n'
                "            )",
            ),
        ],
    )

    # 2. openpi/__init__.py
    patch_file(
        "rlinf/models/embodiment/openpi/__init__.py",
        "use_vlm_prefix=bool(",
        [
            (
                "            hidden_dims=tuple(int(x) for x in hidden),\n        )",
                "            hidden_dims=tuple(int(x) for x in hidden),\n"
                "            use_vlm_prefix=bool(\n"
                '                OmegaConf.select(model_cfg, "use_vlm_prefix", default=False)\n'
                "            ),\n"
                "            prefix_latent_dim=int(\n"
                '                OmegaConf.select(model_cfg, "dsrl_prefix_latent_dim", default=128)\n'
                "            ),\n"
                "        )",
            )
        ],
    )

    # 3. openpi/tasks/dsrl.py
    dsrl_path = REPO / "rlinf/models/embodiment/openpi/tasks/dsrl.py"
    backup_once(dsrl_path)
    dsrl_path.write_text(DSRL_PY.lstrip("\n"), encoding="utf-8", newline="\n")
    print("[OK] Wrote: rlinf/models/embodiment/openpi/tasks/dsrl.py")

    # 4. fsdp_sac_policy_worker.py
    patch_file(
        "rlinf/workers/actor/fsdp_sac_policy_worker.py",
        "use_vlm_prefix_dsrl",
        [
            (
                "from rlinf.config import SupportedModel\n"
                "from rlinf.data.schema.embodied_types import Trajectory",
                "from rlinf.config import SupportedModel\n"
                "from rlinf.data.schema.embodied_types import Trajectory, decode_prompt_bytes",
            ),
            (
                "        self.use_dsrl = _openpi_is_dsrl(self.cfg)\n"
                "        use_dsrl = self.use_dsrl\n"
                "        if use_dsrl:\n"
                "            # DSRL: separate actor/critic encoders into different optimizer groups\n"
                "            param_filters = {\n"
                '                "critic": ["critic_image_encoder", "critic_state_encoder", "q_head"]\n'
                "            }",
                "        self.use_dsrl = _openpi_is_dsrl(self.cfg)\n"
                "        self.use_vlm_prefix_dsrl = self.use_dsrl and bool(\n"
                '            (self.cfg.actor.model.get("openpi", {}) or {}).get("use_vlm_prefix", False)\n'
                "        )\n"
                "        use_dsrl = self.use_dsrl\n"
                "        if use_dsrl:\n"
                "            # DSRL: separate actor/critic encoders into different optimizer groups\n"
                "            param_filters = {\n"
                '                "critic": [\n'
                '                    "critic_image_encoder",\n'
                '                    "critic_prefix_encoder",\n'
                '                    "critic_state_encoder",\n'
                '                    "q_head",\n'
                "                ]\n"
                "            }",
            ),
            (
                "        self.entropy_temp = EntropyTemperature(\n"
                '            initial_alpha=self.cfg.algorithm.entropy_tuning.get("initial_alpha", 0.01),\n'
                "            alpha_type=alpha_type,\n"
                "            device=self.device,\n"
                "            dtype=self.torch_dtype,\n"
                "            num_temperatures=len(self._rollout_geometry.layout.specs),\n"
                "        )",
                "        self.entropy_temp = EntropyTemperature(\n"
                '            initial_alpha=self.cfg.algorithm.entropy_tuning.get("initial_alpha", 0.01),\n'
                "            alpha_type=alpha_type,\n"
                "            device=self.device,\n"
                "            dtype=torch.float32,\n"
                "            num_temperatures=len(self._rollout_geometry.layout.specs),\n"
                "        )",
            ),
            (
                '    @Worker.timer("actor/recv_traj")\n'
                "    async def recv_rollout_trajectories(self, input_channel) -> None:\n"
                '        """\n'
                "        Receive rollout trajectories from rollout workers.\n\n"
                "        Args:\n"
                "            input_channel: The input channel to read from.\n"
                '        """\n'
                "        clear_memory(sync=False)\n\n"
                "        split_num = self._rollout_geometry.shards_per_actor()\n\n"
                "        recv_list = []\n\n"
                "        for _ in range(split_num):\n"
                "            trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()\n"
                "            recv_list.append(trajectory)\n\n"
                "        self.replay_buffer.add_trajectories(recv_list)",
                "    def _convert_trajectories_to_vlm_prefix(self, traj_list: list[Trajectory]) -> None:\n"
                "        if self.is_weight_offloaded:\n"
                "            self.load_param_and_grad(self.device)\n"
                "            self.is_weight_offloaded = False\n"
                "        with torch.no_grad():\n"
                "            for traj in traj_list:\n"
                '                curr_prefix = traj.forward_inputs.pop("curr_vlm_prefix")\n'
                "                T, B, _ = curr_prefix.shape\n"
                "                next_prefix = torch.empty_like(curr_prefix)\n"
                "                if T > 1:\n"
                "                    next_prefix[:-1] = curr_prefix[1:]\n"
                "                need_compute = torch.zeros((T, B), dtype=torch.bool)\n"
                "                need_compute[-1, :] = True\n"
                "                if T > 1:\n"
                "                    state_diff = (\n"
                '                        traj.next_obs["states"][:-1] != traj.curr_obs["states"][1:]\n'
                "                    ).any(dim=-1)\n"
                '                    if "prompt_bytes" in traj.next_obs and "prompt_bytes" in traj.curr_obs:\n'
                "                        prompt_diff = (\n"
                '                            traj.next_obs["prompt_bytes"][:-1]\n'
                '                            != traj.curr_obs["prompt_bytes"][1:]\n'
                "                        ).any(dim=-1)\n"
                "                        need_compute[:-1] = state_diff | prompt_diff\n"
                "                    else:\n"
                "                        need_compute[:-1] = state_diff\n"
                "                t_idx, b_idx = torch.nonzero(need_compute, as_tuple=True)\n"
                "                total_needed = int(t_idx.numel())\n"
                "                for start in range(0, total_needed, 32):\n"
                "                    ts = t_idx[start : start + 32]\n"
                "                    bs = b_idx[start : start + 32]\n"
                "                    sub_obs = {\n"
                '                        "main_images": traj.next_obs["main_images"][ts, bs],\n'
                '                        "states": traj.next_obs["states"][ts, bs],\n'
                '                        "task_descriptions": decode_prompt_bytes(\n'
                '                            traj.next_obs["prompt_bytes"][ts, bs]\n'
                "                        ),\n"
                "                    }\n"
                '                    if "wrist_images" in traj.next_obs:\n'
                '                        sub_obs["wrist_images"] = traj.next_obs["wrist_images"][ts, bs]\n'
                "                    computed = self.model(\n"
                "                        forward_type=ForwardType.SAC,\n"
                "                        extract_prefix=True,\n"
                "                        env_obs=sub_obs,\n"
                "                    )\n"
                "                    next_prefix[ts, bs] = computed.detach().cpu()\n"
                "                traj.curr_obs = {\n"
                '                    "vlm_prefix": curr_prefix.cpu().contiguous(),\n'
                '                    "states": traj.curr_obs["states"].cpu().contiguous(),\n'
                "                }\n"
                "                traj.next_obs = {\n"
                '                    "vlm_prefix": next_prefix.cpu().contiguous(),\n'
                '                    "states": traj.next_obs["states"].cpu().contiguous(),\n'
                "                }\n\n"
                '    @Worker.timer("actor/recv_traj")\n'
                "    async def recv_rollout_trajectories(self, input_channel) -> None:\n"
                '        """\n'
                "        Receive rollout trajectories from rollout workers.\n\n"
                "        Args:\n"
                "            input_channel: The input channel to read from.\n"
                '        """\n'
                "        clear_memory(sync=False)\n\n"
                "        split_num = self._rollout_geometry.shards_per_actor()\n\n"
                "        recv_list = []\n\n"
                "        for _ in range(split_num):\n"
                "            trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()\n"
                "            recv_list.append(trajectory)\n\n"
                "        if self.use_vlm_prefix_dsrl:\n"
                "            self._convert_trajectories_to_vlm_prefix(recv_list)\n\n"
                "        self.replay_buffer.add_trajectories(recv_list)",
            ),
            (
                "        gamma = self._env_values(\"gamma\", batch.get(\"env_index\"), torch.float32)\n"
                "        if use_dsrl:\n"
                "            num_action_chunks = self.cfg.actor.model.get(\"num_action_chunks\", 1)\n"
                "            discount = gamma**num_action_chunks\n"
                "            rewards_for_bootstrap = batch[\"rewards\"][:, 0:1].to(self.torch_dtype)\n"
                "        else:\n"
                "            discount = gamma\n"
                "            rewards_for_bootstrap = (\n"
                "                batch[\"rewards\"].sum(dim=-1, keepdim=True).to(self.torch_dtype)\n"
                "            )\n"
                "        if isinstance(discount, torch.Tensor):\n"
                "            discount = discount.to(self.torch_dtype)\n"
                "        terminations = batch[\"terminations\"].to(self.torch_dtype)",
                "        backup_dtype = (\n"
                "            torch.float32 if self.use_vlm_prefix_dsrl else self.torch_dtype\n"
                "        )\n"
                "        gamma = self._env_values(\"gamma\", batch.get(\"env_index\"), torch.float32)\n"
                "        if use_dsrl:\n"
                "            num_action_chunks = self.cfg.actor.model.get(\"num_action_chunks\", 1)\n"
                "            discount = gamma**num_action_chunks\n"
                "            rewards_for_bootstrap = batch[\"rewards\"][:, 0:1].to(backup_dtype)\n"
                "        else:\n"
                "            discount = gamma\n"
                "            rewards_for_bootstrap = (\n"
                "                batch[\"rewards\"].sum(dim=-1, keepdim=True).to(backup_dtype)\n"
                "            )\n"
                "        if isinstance(discount, torch.Tensor):\n"
                "            discount = discount.to(backup_dtype)\n"
                "        terminations = batch[\"terminations\"].to(backup_dtype)",
            ),
            (
                "                    qf_next_target = qf_next_target.to(dtype=self.torch_dtype)",
                "                    qf_next_target = qf_next_target.to(dtype=backup_dtype)",
            ),
            (
                "                qf_next = qf_next.to(dtype=self.torch_dtype)",
                "                qf_next = qf_next.to(dtype=backup_dtype)",
            ),
        ],
    )


def write_configs() -> None:
    try:
        import yaml
    except ImportError:
        print("[INFO] PyYAML not installed in this Python; skipping YAML generation.")
        return
    cfg_dir = REPO / "examples/embodiment/config"
    base_dsrl = yaml.safe_load((cfg_dir / "libero_spatial_dsrl_openpi_pi05.yaml").read_text(encoding="utf-8"))

    # 1) Prefix-DSRL training config (80 epochs = 320 trajs, 16,000 SAC updates, val@20, save@40)
    train_cfg = yaml.safe_load(yaml.safe_dump(base_dsrl))
    train_cfg["runner"]["logger"]["experiment_name"] = "libero_spatial_prefix_dsrl_pi05"
    train_cfg["runner"].update(max_epochs=80, val_check_interval=20, save_interval=40)
    train_cfg["env"]["train"].update(total_num_envs=4, specific_reset_id=None)
    train_cfg["env"]["eval"].update(total_num_envs=4, rollout_epoch=5, specific_reset_id=None)
    train_cfg["env"]["eval"]["video_cfg"]["save_video"] = False
    train_cfg["algorithm"]["replay_buffer"].update(cache_size=500, sample_window_size=500)
    train_cfg["algorithm"]["entropy_tuning"].update(
        alpha_type="exp",
        initial_alpha=0.1,
        target_entropy=-16,
    )
    train_cfg["algorithm"]["entropy_tuning"]["optim"]["lr"] = 1.0e-3
    train_cfg["rollout"]["model"]["model_path"] = MODEL_PATH
    train_cfg["actor"].update(micro_batch_size=32, global_batch_size=256)
    train_cfg["actor"]["model"]["model_path"] = MODEL_PATH
    train_cfg["actor"]["model"]["openpi"].update(
        torch_compile=False,
        use_vlm_prefix=True,
        dsrl_prefix_latent_dim=128,
    )
    (cfg_dir / "libero_spatial_prefix_dsrl_pi05_4090.yaml").write_text(
        yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8", newline="\n"
    )

    # 2) Same-protocol 100-episode eval configs for Vanilla DSRL & Prefix-DSRL
    def make_eval100(use_prefix: bool, exp_name: str) -> dict:
        openpi_cfg = dict(base_dsrl["actor"]["model"]["openpi"])
        openpi_cfg.update(
            config_name="pi05_libero",
            torch_compile=False,
            use_vlm_prefix=use_prefix,
            dsrl_prefix_latent_dim=128,
        )
        return {
            "defaults": [
                "env/libero_spatial@env.eval",
                "model/pi0_5@rollout.model",
                {"override hydra/job_logging": "stdout"},
            ],
            "hydra": {
                "run": {"dir": "."},
                "output_subdir": None,
                "searchpath": ["file://${oc.env:EMBODIED_PATH}/config/"],
            },
            "cluster": {"num_nodes": 1, "component_placement": {"env, rollout": 0}},
            "runner": {
                "task_type": "embodied_eval",
                "only_eval": True,
                "max_epochs": 1,
                "max_steps": -1,
                "val_check_interval": -1,
                "save_interval": -1,
                "resume_dir": None,
                "ckpt_path": None,
                "logger": {
                    "log_path": f"/root/autodl-tmp/logs/{exp_name}",
                    "project_name": "rlinf",
                    "experiment_name": exp_name,
                    "logger_backends": ["tensorboard"],
                },
            },
            "algorithm": {
                "reward_type": "chunk_level",
                "logprob_type": "chunk_level",
                "entropy_type": "token_level",
                "group_size": 1,
            },
            "env": {
                "group_name": "EnvGroup",
                "enable_offload": False,
                "eval": {
                    "rollout_epoch": 10,
                    "total_num_envs": 10,
                    "auto_reset": True,
                    "ignore_terminations": True,
                    "max_episode_steps": 240,
                    "max_steps_per_rollout_epoch": 240,
                    "is_eval": True,
                    "group_size": 1,
                    "specific_reset_id": None,
                    "use_ordered_reset_state_ids": True,
                    "video_cfg": {
                        "save_video": False,
                        "video_base_dir": "${runner.logger.log_path}/video/eval",
                    },
                },
            },
            "rollout": {
                "group_name": "RolloutGroup",
                "rollout_backend": "huggingface",
                "recompute_logprobs": False,
                "unnorm_key": "libero_10",
                "enable_offload": False,
                "pipeline_stage_num": 1,
                "collect_transitions": False,
                "collect_prev_infos": False,
                "model": {
                    "model_path": MODEL_PATH,
                    "precision": None,
                    "num_action_chunks": 5,
                    "num_steps": 3,
                    "add_value_head": False,
                    "add_q_head": True,
                    "q_head_type": "default",
                    "openpi": openpi_cfg,
                },
            },
        }

    (cfg_dir / "libero_spatial_eval100_dsrl_4090.yaml").write_text(
        yaml.safe_dump(make_eval100(False, "eval100_dsrl_vanilla"), sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    (cfg_dir / "libero_spatial_eval100_prefix_dsrl_4090.yaml").write_text(
        yaml.safe_dump(make_eval100(True, "eval100_prefix_dsrl"), sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    print("[OK] Generated train & eval100 YAML configs.")


def verify() -> None:
    targets = [
        "rlinf/data/schema/embodied_types.py",
        "rlinf/models/embodiment/openpi/__init__.py",
        "rlinf/models/embodiment/openpi/tasks/dsrl.py",
        "rlinf/workers/actor/fsdp_sac_policy_worker.py",
    ]
    for rel in targets:
        py_compile.compile(str(REPO / rel), doraise=True)
    print("[OK] Syntax verification passed on all 4 files.")

    try:
        import sys
        sys.path.insert(0, str(REPO))
        import torch
        from rlinf.data.schema.embodied_types import decode_prompt_bytes, encode_prompt_bytes
        from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature
        from rlinf.models.embodiment.openpi.tasks.dsrl import CompactPrefixEncoder

        prompts = ["pick up the black bowl next to the ramekin and place it on the plate", "task 2"]
        assert decode_prompt_bytes(encode_prompt_bytes(prompts)) == prompts

        device = "cuda" if torch.cuda.is_available() else "cpu"
        enc = CompactPrefixEncoder(vlm_dim=2048, latent_dim=128).to(device)
        dummy_prefix = torch.randn(4, 4096, device=device, dtype=torch.bfloat16)
        out = enc(dummy_prefix)
        assert out.shape == (4, 128) and out.dtype == torch.float32
        out.sum().backward()

        et = EntropyTemperature(initial_alpha=0.1, alpha_type="exp", device=device, dtype=torch.float32)
        opt = torch.optim.Adam(et.parameters(), lr=1e-3)
        a0 = et.alpha
        loss = -(et.compute_alpha() * (-21.0 + (-16.0)))
        loss.backward()
        opt.step()
        assert et.alpha < a0, f"Alpha failed to update: {a0} -> {et.alpha}"
        print(f"[OK] PyTorch/{device} smoke test passed (alpha moved {a0:.6f} -> {et.alpha:.6f}).")
    except ImportError:
        print("[INFO] Torch not in current Python env; skipped runtime smoke test.")


if __name__ == "__main__":
    apply_all_patches()
    if (REPO / "examples/embodiment/config/libero_spatial_dsrl_openpi_pi05.yaml").exists():
        write_configs()
    verify()
    if Path("/root/autodl-tmp").exists():
        subprocess.run(["df", "-h", "/root/autodl-tmp"], check=False)
        ckpts = sorted(REPO.glob("logs/*dsrl_pi05_4090*/**/global_step_50/**/full_weights.pt"))
        if ckpts:
            print(f"[FOUND Vanilla DSRL Step 50]: {ckpts[-1]}")
