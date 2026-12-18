# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Modified for FSAIL.

from collections.abc import Mapping
from functools import partial

import torch
from torch.nn import functional as F

from .modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer


def build_sam_vit_h(image_size, num_classes, pixel_mean=[123.675, 116.28, 103.53], pixel_std=[58.395, 57.12, 57.375],
                    checkpoint=None):
    return _build_sam(
        encoder_embed_dim=1280,
        encoder_depth=32,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
        checkpoint=checkpoint,
        num_classes=num_classes,
        image_size=image_size,
        pixel_mean=pixel_mean,
        pixel_std=pixel_std
    )


build_sam = build_sam_vit_h


def build_sam_vit_l(image_size, num_classes, pixel_mean=[123.675, 116.28, 103.53], pixel_std=[58.395, 57.12, 57.375],
                    checkpoint=None):
    return _build_sam(
        encoder_embed_dim=1024,
        encoder_depth=24,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[5, 11, 17, 23],
        checkpoint=checkpoint,
        num_classes=num_classes,
        image_size=image_size,
        pixel_mean=pixel_mean,
        pixel_std=pixel_std
    )


def build_sam_vit_b(image_size, num_classes, pixel_mean=[123.675, 116.28, 103.53], pixel_std=[58.395, 57.12, 57.375],
                    checkpoint=None):
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
        # adopt global attention at [3, 6, 9, 12] transform layer, else window attention layer
        checkpoint=checkpoint,
        num_classes=num_classes,
        image_size=image_size,
        pixel_mean=pixel_mean,
        pixel_std=pixel_std
    )


sam_model_registry = {
    "default": build_sam_vit_h,
    "vit_h": build_sam_vit_h,
    "vit_l": build_sam_vit_l,
    "vit_b": build_sam_vit_b,
}


def _build_sam(
        encoder_embed_dim,
        encoder_depth,
        encoder_num_heads,
        encoder_global_attn_indexes,
        num_classes,
        image_size,
        pixel_mean,
        pixel_std,
        checkpoint=None,
):
    prompt_embed_dim = 256
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=num_classes,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=pixel_mean,
        pixel_std=pixel_std
    )
    sam.train()
    if checkpoint is not None:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        load_sam_weights(sam, weights)
    return sam, image_embedding_size


def load_sam_weights(sam, weights):
    """Adapt SAM's positional grids before attaching LoRA to the image encoder."""
    if not isinstance(weights, Mapping):
        raise ValueError("Expected a SAM state dictionary")
    target = sam.state_dict()
    prefix = "image_encoder."
    expected = {k for k in target if k.startswith(prefix)}
    supplied = {k for k in weights if isinstance(k, str) and k.startswith(prefix)}
    if expected != supplied:
        raise ValueError(
            f"SAM image encoder mismatch: missing {sorted(expected - supplied)[:3]}, "
            f"unexpected {sorted(supplied - expected)[:3]}"
        )

    adapted = {}
    for key in sorted(expected):
        value = weights[key]
        shape = target[key].shape
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"Expected floating-point weights for {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite SAM weights for {key}")
        if value.shape != shape:
            if key == "image_encoder.pos_embed" and value.ndim == 4:
                value = F.interpolate(
                    value.permute(0, 3, 1, 2).float(), size=shape[1:3],
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)
            elif key.endswith((".attn.rel_pos_h", ".attn.rel_pos_w")) and value.ndim == 2:
                value = F.interpolate(
                    value.T[None].float(), size=shape[0], mode="linear", align_corners=False,
                )[0].T
        if value.shape != shape:
            raise ValueError(f"SAM shape mismatch for {key}: {value.shape} vs {shape}")
        adapted[key] = value

    # SAM-E uses the image encoder. Preserve compatible segmentation layers for SAM callers.
    for key, ref in target.items():
        if key not in expected and key in weights and weights[key].shape == ref.shape:
            adapted[key] = weights[key]
    sam.load_state_dict({**target, **adapted}, strict=True)
