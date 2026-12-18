"""SAM-E/TOPIC model adapter for task-incremental training and evaluation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from samE.mvt.mvtc_sam_tu import MVTC_Sam

if __package__:
    from .ces import DEFAULT_ACTION_HEAD_KEYS
    from .task_library import route_queries, validate_library
else:
    from ces import DEFAULT_ACTION_HEAD_KEYS
    from task_library import route_queries, validate_library


class PromptRepresentationEMA:
    """Track an exponential moving average of the refined prompt tokens."""

    def __init__(self, decay: float = 0.95):
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0,1)")
        self.decay = decay
        self._value: torch.Tensor | None = None
        self.updates = 0

    @torch.no_grad()
    def update(self, refined_prompts: torch.Tensor) -> None:
        if refined_prompts.ndim != 3:
            raise ValueError("refined prompts must have shape [batch,num_prompts,dim]")
        sample = refined_prompts.detach().float().mean(dim=(0, 1)).cpu()
        if self._value is None:
            self._value = sample
        else:
            self._value.mul_(self.decay).add_(sample, alpha=1.0 - self.decay)
        self._value = F.normalize(self._value, dim=0)
        self.updates += 1

    def value(self) -> torch.Tensor:
        if self._value is None:
            raise RuntimeError("prompt representation has no observations")
        return self._value.clone()


def balanced_multimodal_query(
    tokens: torch.Tensor, *, num_prompt: int, num_language: int
) -> torch.Tensor:
    """Normalize the pooled language and vision features separately, then normalize their sum."""
    if tokens.ndim != 3:
        raise ValueError(f"tokens must have shape [batch,tokens,dim]: {tokens.shape}")
    first_visual = num_prompt + num_language
    if num_prompt <= 0 or num_language <= 0 or first_visual >= tokens.shape[1]:
        raise ValueError("expected positive prompt/language counts and at least one visual token")
    language = F.normalize(tokens[:, num_prompt:first_visual].detach().float().mean(dim=1), dim=1)
    vision = F.normalize(tokens[:, first_visual:].detach().float().mean(dim=1), dim=1)
    return F.normalize(language + vision, dim=1)


class RoutedMVTC_Sam(MVTC_Sam):
    """Match inputs to refined prompts and apply the TOPIC session head (Eq. 11)."""

    implementation_version = "topic-prompt-cosine"

    def __init__(self, *args: Any, method: str = "topic", **kwargs: Any):
        if method not in ("topic", "tsp"):
            raise ValueError(f"Unknown method: {method}")
        super().__init__(*args, **kwargs)
        self.method = method
        self.action_head_mode = "session" if method == "topic" else "task"
        self._r2_library: dict[str, Any] | None = None
        self._r2_active_task: str | None = None
        self._r2_last_route: list[str] = []
        self._r2_last_similarities: torch.Tensor | None = None
        self._r2_loaded_head_task: str | None = None
        self._r2_route_counts: dict[str, int] = {}
        self._r2_prompt_ema = PromptRepresentationEMA()

        if self.mvt1.self_cross_ver != 1 or len(self.mvt1.layers) == 0:
            raise ValueError("TOPIC routing requires a joint visual-language-prompt attention block")
        self._r2_capture_handle = self.mvt1.layers[-1][1].register_forward_hook(
            self._capture_prompt_hook
        )

    def set_task_library(
        self, library: dict[str, Any] | None
    ) -> None:
        if library is not None:
            validate_library(library)
            expected_prompt_shape = tuple(self.mvt1.mutimodel_prompt.shape)
            expected_dim = expected_prompt_shape[-1]
            for task in library["task_order"]:
                entry = library["tasks"][task]
                prompt_shape = tuple(entry["learned_prompt"].shape)
                if prompt_shape != expected_prompt_shape:
                    raise ValueError(
                        f"prompt shape mismatch for {task}: {prompt_shape} != {expected_prompt_shape}"
                    )
                if entry["ces_representation"].numel() != expected_dim:
                    raise ValueError(f"prompt-node dimension mismatch for {task}")
        self._r2_active_task = None
        self._r2_library = library
        self._r2_loaded_head_task = None
        self.reset_route_statistics()

    def set_active_task(
        self,
        task: str | None,
        *,
        load_stored_prompt: bool = True,
        load_stored_head: bool = True,
    ) -> None:
        load_stored_head = load_stored_head and self.action_head_mode == "task"
        if task is not None and (load_stored_prompt or load_stored_head):
            if self._r2_library is None or task not in self._r2_library["tasks"]:
                raise KeyError(f"task is not available in the R2 library: {task}")
        if task is not None and load_stored_head:
            self._load_tsp_head(task)
        if task is not None and load_stored_prompt:
            with torch.no_grad():
                prompt = self._r2_library["tasks"][task]["learned_prompt"].to(
                    device=self.mvt1.mutimodel_prompt.device,
                    dtype=self.mvt1.mutimodel_prompt.dtype,
                )
                self.mvt1.mutimodel_prompt.copy_(prompt)
        self._r2_active_task = task

    @torch.no_grad()
    def _load_tsp_head(self, task: str) -> None:
        if self._r2_library is None or task not in self._r2_library["tasks"]:
            raise KeyError(f"task is not available in the R2 library: {task}")
        if self._r2_loaded_head_task == task:
            return
        parameters = dict(self.named_parameters())
        stored = self._r2_library["tasks"][task]["raw_action_head"]
        replacements = []
        for canonical in DEFAULT_ACTION_HEAD_KEYS:
            if canonical not in parameters:
                raise KeyError(f"model action-head parameter is missing: {canonical}")
            source = stored[canonical].to(
                device=parameters[canonical].device,
                dtype=parameters[canonical].dtype,
            )
            if source.shape != parameters[canonical].shape:
                raise ValueError(f"policy-head shape mismatch for {task}/{canonical}")
            replacements.append((parameters[canonical], source))
        for target, value in replacements:
            target.copy_(value)
        self._r2_loaded_head_task = task

    def reset_prompt_representation(self, decay: float = 0.95) -> None:
        self._r2_prompt_ema = PromptRepresentationEMA(decay=decay)

    def reset_route_statistics(self) -> None:
        self._r2_route_counts = {}
        self._r2_last_route = []
        self._r2_last_similarities = None

    def route_statistics(self) -> dict[str, Any]:
        return {
            "counts": dict(sorted(self._r2_route_counts.items())),
            "total": sum(self._r2_route_counts.values()),
            "last_route": list(self._r2_last_route),
            "last_similarities": (
                self._r2_last_similarities.tolist() if self._r2_last_similarities is not None else None
            ),
        }

    def prompt_representation(self) -> torch.Tensor:
        return self._r2_prompt_ema.value()

    def _route_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        num_prompt = int(self.mvt1.num_prompt)
        if tokens.ndim != 3 or tokens.shape[1] <= num_prompt:
            raise RuntimeError(f"unexpected joint token shape: {tokens.shape}")
        if self._r2_active_task is not None:
            self._r2_last_route = [self._r2_active_task] * tokens.shape[0]
            self._r2_last_similarities = None
            return tokens
        if self._r2_library is None or not self._r2_library["task_order"]:
            self._r2_last_route = []
            self._r2_last_similarities = None
            return tokens

        query = balanced_multimodal_query(
            tokens, num_prompt=num_prompt, num_language=self.mvt1.lang_max_seq_len
        )
        tasks, similarities = route_queries(query, self._r2_library, already_validated=True)
        if self.action_head_mode == "task":
            if len(set(tasks)) != 1:
                raise RuntimeError("TSP task heads require a single task per batch")
            self._load_tsp_head(tasks[0])
        prompt_batch = torch.stack(
            [self._r2_library["tasks"][task]["learned_prompt"] for task in tasks],
            dim=0,
        ).to(device=tokens.device, dtype=tokens.dtype)
        routed_tokens = torch.cat((prompt_batch, tokens[:, num_prompt:]), dim=1)
        self._r2_last_route = tasks
        self._r2_last_similarities = similarities.detach().cpu()
        for task in tasks:
            self._r2_route_counts[task] = self._r2_route_counts.get(task, 0) + 1
        return routed_tokens

    def _capture_prompt_hook(self, module, inputs, output):
        if self._r2_active_task is None:
            return output
        tokens_after_residual = inputs[0] + output
        num_prompt = int(self.mvt1.num_prompt)
        self._r2_prompt_ema.update(tokens_after_residual[:, :num_prompt])
        return output

    def forward(
        self,
        pc,
        img_feat,
        proprio=None,
        lang_emb=None,
        img_aug=0,
        **kwargs,
    ):
        self.verify_inp(pc, img_feat, proprio, lang_emb, img_aug)
        img = self.render(pc, img_feat, img_aug, dyn_cam_info=None)
        return self.mvt1(
            img=img,
            proprio=proprio,
            lang_emb=lang_emb,
            route_joint_tokens=self._route_tokens,
            **kwargs,
        )


def configure_trainability(model: torch.nn.Module, mode: str) -> dict[str, int]:
    """Select the trainable backbone, prompt and action-head parameters for the adaptation mode."""
    if mode not in {"prompt_only", "frozen", "lora", "unfreeze_last2"}:
        raise ValueError(f"unknown trainability mode: {mode}")
    for parameter in model.parameters():
        parameter.requires_grad = False

    mvt = model.module.mvt1 if hasattr(model, "module") else model.mvt1
    mvt.mutimodel_prompt.requires_grad = True
    if mode != "prompt_only":
        for module in (mvt.trans_decoder, mvt.feat_fc):
            for parameter in module.parameters():
                parameter.requires_grad = True

    if mode == "lora":
        matched = 0
        for name, parameter in mvt.sam_image_encoder.named_parameters():
            lowered = name.lower()
            if any(token in lowered for token in ("lora", "w_a", "w_b", "linear_a_", "linear_b_")):
                parameter.requires_grad = True
                matched += parameter.numel()
        if matched == 0:
            raise RuntimeError("LoRA mode selected but no LoRA parameters were found")
    elif mode == "unfreeze_last2":
        if len(mvt.layers) < 2:
            raise RuntimeError("transformer has fewer than two layers")
        for block in mvt.layers[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}
