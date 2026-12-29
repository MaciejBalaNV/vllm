# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 checkpoint prefixes and the projections packed by the loader."""

# Keep shard names available to configuration checks before workers import
# the model classes. The VLM uses the Qwen3-VL packing convention.
TEXT_PACKED_MODULES: dict[str, list[str]] = {
    "gate_up_proj": ["gate_proj", "up_proj"],
}
VLM_PACKED_MODULES: dict[str, list[str]] = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    **TEXT_PACKED_MODULES,
    "qkv": ["qkv"],  # Already packed in the vision tower.
}

# Checkpoint prefix -> prefix inside ``Cosmos4ForConditionalGeneration``.
CHECKPOINT_PREFIXES: dict[str, str] = {
    "model.language_model.": "language_model.model.",
    "lm_head.": "language_model.lm_head.",
    "model.visual.": "visual.",
    "sound_und_model.encoder.encoder.": "audio_tower.",
    "sound_und_model.projector.": "audio_projector.",
}
