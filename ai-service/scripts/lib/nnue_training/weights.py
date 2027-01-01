"""Averaging, exporting and shrinking the weights of an NNUE network."""

from __future__ import annotations

import copy
import logging
import os

import torch
import torch.nn as nn

from app.ai.nnue import without_spectral_norm

logger = logging.getLogger("train_nnue")


class ModelEMA:
    """Exponential Moving Average of model weights.

    Maintains a shadow copy of model weights updated as:
        ema_weights = decay * ema_weights + (1 - decay) * model_weights

    The EMA model often generalizes better than the final training model.
    Typical accuracy improvement: 1-2%.

    The first updates use a smaller decay, (1 + n) / (10 + n) after n updates,
    until it reaches ``decay``. A fixed 0.999 would leave 82% of the untrained
    starting weights in the average after 200 steps, and 37% after 1,000.

    Reference: 'Averaging Weights Leads to Wider Optima' (UAI 2018)
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, device: torch.device | None = None):
        self.decay = decay
        self.device = device
        self.updates = 0
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
                if device is not None:
                    self.shadow[name] = self.shadow[name].to(device)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA weights after each training step."""
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(decay).add_(param.data, alpha=1 - decay)

    def apply_shadow(self, model: nn.Module) -> None:
        """Apply EMA weights to model (for evaluation)."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module) -> None:
        """Restore original weights after evaluation."""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def get_shadow_model_state(self) -> dict[str, torch.Tensor]:
        """Get EMA weights as state dict."""
        return {k: v.clone() for k, v in self.shadow.items()}


def companion_path(save_path: str, suffix: str) -> str:
    """Name of a second file saved beside the network: net.pt and _ema give net_ema.pt.

    Only the ending of the file name counts. Without .pt or .pth, .pt is added,
    so that the result is never save_path itself.
    """
    root, ending = os.path.splitext(save_path)
    return f"{root}{suffix}{ending}" if ending in (".pt", ".pth") else f"{save_path}{suffix}.pt"


def exported_states(
    model: nn.Module, model_ema: ModelEMA | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """The trained and the averaged weights, in the plain form players load."""
    # Quantization-aware training adds helper entries that a plain network refuses.
    state = {
        key: value for key, value in model.state_dict().items()
        if "fake_quant" not in key and "activation_post_process" not in key
    }
    if model_ema is None:
        return without_spectral_norm(state), None
    # Averaging runs on the multi-GPU wrapper, which prefixes every name.
    averaged = {key.removeprefix("module."): value for key, value in model_ema.get_shadow_model_state().items()}
    # Validation ran the averaged weights with the model's own buffers: the
    # spectral-norm vectors and the batch-norm statistics.
    return without_spectral_norm(state), without_spectral_norm({**state, **averaged})


def transfer_source_name(name: str, source_state: dict[str, torch.Tensor]) -> str:
    """Where a parameter is in a source file: spectral-norm models are saved plain."""
    return name if name in source_state else name.removesuffix("_orig")


class QuantizedInference:
    """Quantized model for fast inference during training evaluation.

    Uses dynamic int8 quantization for ~2-3x faster inference.
    """

    def __init__(self, model: nn.Module):
        self.original_model = model
        self.quantized_model = None

    def prepare(self) -> nn.Module:
        """Prepare quantized model for inference."""
        if self.quantized_model is None:
            self.quantized_model = torch.quantization.quantize_dynamic(
                self.original_model,
                {nn.Linear},
                dtype=torch.qint8,
            )
        return self.quantized_model

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run quantized inference."""
        model = self.prepare()
        # Move to CPU for quantized inference (required)
        x_cpu = x.cpu() if x.is_cuda else x
        out = model(x_cpu)
        return out.to(x.device) if x.is_cuda else out


class StructuredPruning:
    """Structured pruning for inference speedup.

    Removes entire neurons/channels based on importance scores.
    """

    def __init__(
        self,
        prune_ratio: float = 0.3,
        importance_metric: str = "l1",  # l1, l2, gradient, taylor
    ):
        self.prune_ratio = prune_ratio
        self.importance_metric = importance_metric
        self.importance_scores: dict[str, torch.Tensor] = {}

    def compute_importance(self, model: nn.Module, dataloader=None) -> dict[str, torch.Tensor]:
        """Compute importance scores for each layer."""
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                weight = module.weight.data

                if self.importance_metric == "l1":
                    # L1 norm of output neurons
                    importance = weight.abs().sum(dim=1)
                elif self.importance_metric == "l2":
                    # L2 norm of output neurons
                    importance = weight.norm(dim=1)
                elif self.importance_metric == "gradient":
                    # Gradient-based (requires gradients)
                    if module.weight.grad is not None:
                        importance = (weight * module.weight.grad).abs().sum(dim=1)
                    else:
                        importance = weight.abs().sum(dim=1)
                else:  # taylor
                    # Taylor expansion: |weight * gradient|
                    if module.weight.grad is not None:
                        importance = (weight * module.weight.grad).abs().sum(dim=1)
                    else:
                        importance = weight.abs().sum(dim=1)

                self.importance_scores[name] = importance

        return self.importance_scores

    def prune_layer(self, module: nn.Linear, importance: torch.Tensor) -> nn.Linear:
        """Prune a linear layer based on importance scores."""
        n_keep = int(module.out_features * (1 - self.prune_ratio))
        _, indices = torch.topk(importance, n_keep)
        indices = indices.sort().values

        # Create new smaller layer
        new_layer = nn.Linear(module.in_features, n_keep, bias=module.bias is not None)
        new_layer.weight.data = module.weight.data[indices]
        if module.bias is not None:
            new_layer.bias.data = module.bias.data[indices]

        return new_layer, indices

    def prune_model(self, model: nn.Module) -> tuple[nn.Module, dict[str, float]]:
        """Prune entire model and return pruned version with statistics."""
        self.compute_importance(model)

        stats = {}
        pruned_model = copy.deepcopy(model)

        for name, module in list(pruned_model.named_modules()):
            if isinstance(module, nn.Linear) and name in self.importance_scores:
                # Skip output layers
                if 'value' in name.lower() or 'policy' in name.lower():
                    continue

                original_size = module.out_features
                new_layer, _kept_indices = self.prune_layer(module, self.importance_scores[name])

                # Replace module
                parent_name = '.'.join(name.split('.')[:-1])
                child_name = name.split('.')[-1]
                if parent_name:
                    parent = dict(pruned_model.named_modules())[parent_name]
                else:
                    parent = pruned_model
                setattr(parent, child_name, new_layer)

                stats[name] = 1 - (new_layer.out_features / original_size)

        return pruned_model, stats


def prepare_model_for_qat(model: nn.Module) -> nn.Module:
    """Prepare model for Quantization-Aware Training.

    Inserts fake quantization observers into the model for simulating
    quantization during training.
    """
    model.cpu()
    model.train()

    # Configure quantization for CPU inference
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')

    # Prepare for QAT (inserts fake quantization modules)
    torch.quantization.prepare_qat(model, inplace=True)

    logger.info("Model prepared for Quantization-Aware Training")
    return model


def convert_qat_model(model: nn.Module) -> nn.Module:
    """Convert QAT model to actual quantized model for inference."""
    model.cpu()
    model.eval()

    # Convert to quantized model
    quantized_model = torch.quantization.convert(model, inplace=False)

    logger.info("QAT model converted to quantized model")
    return quantized_model
