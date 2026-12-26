"""Outcome reward model on the same LoRA-injected decoder as the generative arms."""

import torch
from peft import PeftModelForCausalLM
from torch import Tensor, nn


class ScalarORM(nn.Module):
    """Score the last unmasked token without invoking the vocabulary projection."""

    def __init__(self, backbone: PeftModelForCausalLM) -> None:
        super().__init__()
        self.backbone = backbone
        device = backbone.get_input_embeddings().weight.device
        self.head = nn.Linear(backbone.config.hidden_size, 1, device=device, dtype=torch.float32)
        self.register_buffer("temperature", torch.ones((), device=device, dtype=torch.float32))

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return unscaled [batch] logits for BCEWithLogitsLoss, even after calibration."""
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or not input_ids.numel():
            raise ValueError("expected matching nonempty [batch, time] inputs")
        valid = attention_mask.bool()
        if not ((attention_mask == valid).all() & valid.any(dim=1).all()):
            raise ValueError("expected a binary mask with a visible token in each sequence")

        # LoRA projections live inside the decoder. Reindex positions after padding.
        decoder = self.backbone.get_base_model().model
        hidden = decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=(valid.long().cumsum(1) - 1).clamp_min(0),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        indices = torch.arange(input_ids.size(1), device=input_ids.device)
        last = torch.where(valid, indices, -1).amax(dim=1)
        pooled = hidden[torch.arange(len(last), device=last.device), last]
        return self.head(pooled.to(self.head.weight.dtype)).squeeze(-1).float()

    def probabilities(self, logits: Tensor) -> Tensor:
        """Return calibrated P(PASS) without changing the classification threshold."""
        return torch.sigmoid(logits.float() / self.temperature)

    @torch.no_grad()
    def fit_temperature(self, logits: Tensor, labels: Tensor) -> float:
        """Minimize validation BCE by bisection in inverse temperature on [0.01, 100]."""
        if logits.ndim != 1 or logits.shape != labels.shape or not logits.numel():
            raise ValueError("expected nonempty vectors of logits and labels")
        x = logits.to(device="cpu", dtype=torch.float64)
        y = labels.to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(x).all() or not ((y == 0) | (y == 1)).all():
            raise ValueError("expected finite logits and binary labels")
        # BCE = mean(softplus(z / T)). Its derivative in 1/T is monotone.
        z = x * (1 - 2 * y)
        low, high, scale = 0.01, 100.0, 1.0
        for _ in range(40):
            slope = (z * torch.sigmoid(z * scale)).mean().item()
            if slope == 0:
                break
            if slope < 0:
                low = scale
            else:
                high = scale
            scale = (low + high) / 2
        self.temperature.fill_(1.0 / scale)
        return self.temperature.item()
