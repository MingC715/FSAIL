import math
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
from samE.mvt.segment_anything.modeling import Sam


class _LoRA_qkv(nn.Module):
    """Add low-rank updates to the query and value projections."""

    def __init__(
        self,
        qkv: nn.Module,
        linear_a_q: nn.Module,
        linear_b_q: nn.Module,
        linear_a_v: nn.Module,
        linear_b_v: nn.Module,
    ):
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features

    def forward(self, x):
        qkv = self.qkv(x)
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        qkv[:, :, :, : self.dim] += new_q
        qkv[:, :, :, -self.dim :] += new_v
        return qkv


class _LoRA_qkv_a(nn.Module):
    """Add low-rank updates to the query, key and value projections."""

    def __init__(
        self,
        qkv: nn.Module,
        linear_a_q: nn.Module,
        linear_b_q: nn.Module,
        linear_a_v: nn.Module,
        linear_b_v: nn.Module,
        linear_a_k: nn.Module,
        linear_b_k: nn.Module,
    ):
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v

        self.linear_a_k = linear_a_k
        self.linear_b_k = linear_b_k

        self.dim = qkv.in_features

    def forward(self, x):
        qkv = self.qkv(x)
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))

        new_k = self.linear_b_k(self.linear_a_k(x))

        qkv[:, :, :, : self.dim] += new_q
        qkv[:, :, :, -self.dim :] += new_v

        qkv[:, :, :, self.dim : -self.dim] += new_k

        return qkv


class _LoRAWeights(nn.Module):
    def _select_layers(self, encoder, rank, layers):
        if type(rank) is not int or rank <= 0:
            raise ValueError("LoRA rank must be a positive integer.")
        count = len(encoder.blocks)
        indices = list(range(count)) if layers is None else list(layers)
        if not indices or any(type(i) is not int or not 0 <= i < count for i in indices):
            raise ValueError(f"Choose LoRA layers between 0 and {count - 1}.")
        if len(set(indices)) != len(indices):
            raise ValueError("LoRA layer indices must be unique.")
        self.lora_layer = sorted(indices)

    def _adapter_weights(self):
        weights = {}
        for index, (down, up) in enumerate(zip(self.w_As, self.w_Bs)):
            weights[f"w_a_{index:03d}"] = down.weight
            weights[f"w_b_{index:03d}"] = up.weight
        if hasattr(self, "sam"):
            sam = getattr(self.sam, "module", self.sam)
            for name, value in sam.state_dict(keep_vars=True).items():
                if name.startswith(("prompt_encoder.", "mask_decoder.")):
                    weights[name] = value
        return weights

    def save_lora_parameters(self, filename: str) -> None:
        """Save LoRA weights and any SAM prompt encoder and mask decoder in PyTorch format."""
        path = Path(filename)
        if path.suffix not in {".pt", ".pth"}:
            raise ValueError("Expected a .pt or .pth encoder adapter checkpoint.")
        state = {key: weight.detach().cpu() for key, weight in self._adapter_weights().items()}
        state["lora_layers"] = sorted(set(self.lora_layer))
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(state, temporary_path)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @torch.no_grad()
    def load_lora_parameters(self, filename: str) -> None:
        """Restore weights in place to preserve the optimizer references, device and dtype."""
        path = Path(filename)
        if path.suffix not in {".pt", ".pth"}:
            raise ValueError("Expected a .pt or .pth encoder adapter checkpoint.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise ValueError("Expected a dictionary of encoder adapter weights.")
        if "lora_layers" in state:
            layers = state["lora_layers"]
            if not isinstance(layers, (list, tuple)) or list(layers) != sorted(set(self.lora_layer)):
                raise ValueError("Checkpoint and encoder target different LoRA layers.")

        weights = self._adapter_weights()
        prefixes = ("w_a_", "w_b_")
        if hasattr(self, "sam"):
            prefixes += ("prompt_encoder.", "mask_decoder.")
        stored_keys = {key for key in state if key.startswith(prefixes)}
        if stored_keys != weights.keys():
            missing = sorted(weights.keys() - stored_keys)
            extra = sorted(stored_keys - weights.keys())
            raise ValueError(f"Adapter keys differ. Missing {missing}, unexpected {extra}.")

        restored = {}
        for key, weight in weights.items():
            saved = state[key]
            if (
                not isinstance(saved, torch.Tensor)
                or saved.layout != torch.strided
                or saved.is_floating_point() != weight.is_floating_point()
                or saved.shape != weight.shape
            ):
                raise ValueError(
                    f"Invalid tensor {key}. Expected compatible weights of shape {tuple(weight.shape)}."
                )
            value = saved.to(device=weight.device, dtype=weight.dtype)
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite adapter weight: {key}")
            restored[key] = value
        for key, weight in weights.items():
            weight.copy_(restored[key])

    def reset_parameters(self) -> None:
        for w_A in self.w_As:
            nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
        for w_B in self.w_Bs:
            nn.init.zeros_(w_B.weight)


class LoRA_Sam(_LoRAWeights):
    """Apply rank-r LoRA adapters to the selected attention layers in the SAM image encoder."""

    def __init__(self, sam_model: Sam, r: int, lora_layer=None):
        super(LoRA_Sam, self).__init__()

        self._select_layers(sam_model.image_encoder, r, lora_layer)
        self.w_As = []
        self.w_Bs = []

        for param in sam_model.image_encoder.parameters():
            param.requires_grad = False

        for t_layer_i, blk in enumerate(sam_model.image_encoder.blocks):
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)
            self.w_As.append(w_a_linear_q)
            self.w_Bs.append(w_b_linear_q)
            self.w_As.append(w_a_linear_v)
            self.w_Bs.append(w_b_linear_v)
            blk.attn.qkv = _LoRA_qkv(
                w_qkv_linear,
                w_a_linear_q,
                w_b_linear_q,
                w_a_linear_v,
                w_b_linear_v,
            )
        self.reset_parameters()
        self.sam = sam_model

    def forward(self, batched_input, multimask_output, image_size):
        return self.sam(batched_input, multimask_output, image_size)


class LoRA_Sam_encoder(_LoRAWeights):
    """Apply rank-r LoRA adapters to the selected attention layers in the SAM image encoder."""

    def __init__(self, sam_encoder, r: int, lora_layer=None):
        super(LoRA_Sam_encoder, self).__init__()

        self._select_layers(sam_encoder, r, lora_layer)
        self.w_As = []
        self.w_Bs = []

        for param in sam_encoder.parameters():
            param.requires_grad = False

        for t_layer_i, blk in enumerate(sam_encoder.blocks):
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)
            self.w_As.append(w_a_linear_q)
            self.w_Bs.append(w_b_linear_q)
            self.w_As.append(w_a_linear_v)
            self.w_Bs.append(w_b_linear_v)
            blk.attn.qkv = _LoRA_qkv(
                w_qkv_linear,
                w_a_linear_q,
                w_b_linear_q,
                w_a_linear_v,
                w_b_linear_v,
            )
        self.reset_parameters()
        self.sam_encoder = sam_encoder

    def forward(self, batched_input, multimask_output=None, image_size=None):
        return self.sam_encoder(batched_input)


class LoRA_Sam_a(_LoRAWeights):
    """Apply rank-r LoRA adapters to the selected attention layers in the SAM image encoder."""

    def __init__(self, sam_model: Sam, r: int, lora_layer=None):
        super(LoRA_Sam_a, self).__init__()

        self._select_layers(sam_model.image_encoder, r, lora_layer)
        self.w_As = []
        self.w_Bs = []

        for param in sam_model.image_encoder.parameters():
            param.requires_grad = False

        for t_layer_i, blk in enumerate(sam_model.image_encoder.blocks):
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)

            w_a_linear_k = nn.Linear(self.dim, r, bias=False)
            w_b_linear_k = nn.Linear(r, self.dim, bias=False)

            self.w_As.append(w_a_linear_q)
            self.w_Bs.append(w_b_linear_q)
            self.w_As.append(w_a_linear_v)
            self.w_Bs.append(w_b_linear_v)

            self.w_As.append(w_a_linear_k)
            self.w_Bs.append(w_b_linear_k)

            blk.attn.qkv = _LoRA_qkv_a(
                w_qkv_linear,
                w_a_linear_q,
                w_b_linear_q,
                w_a_linear_v,
                w_b_linear_v,
                w_a_linear_k,
                w_b_linear_k,
            )
        self.reset_parameters()
        self.sam = sam_model

    def forward(self, batched_input, multimask_output, image_size):
        return self.sam(batched_input, multimask_output, image_size)
