"""Optimizers and gradient treatments for NNUE training."""

from __future__ import annotations

import torch
import torch.optim as optim


class Lookahead(optim.Optimizer):
    """Lookahead optimizer wrapper for improved generalization.

    Maintains slow weights updated from fast weights every k steps.
    Reference: 'Lookahead Optimizer: k steps forward, 1 step back' (NeurIPS 2019)
    """

    def __init__(self, optimizer: optim.Optimizer, k: int = 5, alpha: float = 0.5):
        self.optimizer = optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = optimizer.param_groups
        self.state = optimizer.state
        self._step_count = 0
        self.slow_weights = []
        for group in self.param_groups:
            # One entry for every parameter: some may be frozen later, and released again.
            self.slow_weights.append([p.data.clone() for p in group['params']])

    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        self._step_count += 1
        if self._step_count % self.k == 0:
            for group, slow_group in zip(self.param_groups, self.slow_weights, strict=True):
                for p, slow in zip(group['params'], slow_group, strict=True):
                    if p.requires_grad:
                        slow.add_(p.data - slow, alpha=self.alpha)
                        p.data.copy_(slow)
        return loss

    def state_dict(self):
        return {'optimizer': self.optimizer.state_dict(), 'slow_weights': self.slow_weights, 'step_count': self._step_count}

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict['optimizer'])
        self.slow_weights = state_dict['slow_weights']
        self._step_count = state_dict['step_count']

    def zero_grad(self):
        self.optimizer.zero_grad()


class GradientNoiseInjector:
    """Gradient noise injection for escaping sharp minima.

    Adds decreasing Gaussian noise to gradients during training.
    Reference: 'Adding Gradient Noise Improves Learning' (2015)
    """

    def __init__(self, initial_variance: float = 0.01, gamma: float = 0.55, total_epochs: int = 100):
        self.initial_variance = initial_variance
        self.gamma = gamma
        self.total_epochs = total_epochs

    def get_noise_std(self, epoch: int) -> float:
        variance = self.initial_variance / (1 + epoch) ** self.gamma
        return variance ** 0.5

    def add_noise(self, parameters, epoch: int) -> None:
        std = self.get_noise_std(epoch)
        if std < 1e-8:
            return
        for p in parameters:
            if p.grad is not None:
                noise = torch.randn_like(p.grad) * std
                p.grad.add_(noise)


class LAMBOptimizer(optim.Optimizer):
    """LAMB optimizer for large batch distributed training.

    Layer-wise Adaptive Moments for Batch training.
    Better than LARS for transformer-like architectures.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.01,
        adam: bool = False,
    ):
        defaults = {'lr': lr, 'betas': betas, 'eps': eps, 'weight_decay': weight_decay, 'adam': adam}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('LAMB does not support sparse gradients')

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                exp_avg_corrected = exp_avg / bias_correction1
                exp_avg_sq_corrected = exp_avg_sq / bias_correction2

                # Adam update
                adam_step = exp_avg_corrected / (exp_avg_sq_corrected.sqrt() + group['eps'])

                # Weight decay
                if group['weight_decay'] != 0:
                    adam_step.add_(p, alpha=group['weight_decay'])

                # LAMB trust ratio
                if group['adam']:
                    trust_ratio = 1.0
                else:
                    weight_norm = p.norm(2).item()
                    adam_norm = adam_step.norm(2).item()

                    if weight_norm > 0 and adam_norm > 0:
                        trust_ratio = weight_norm / adam_norm
                    else:
                        trust_ratio = 1.0

                p.add_(adam_step, alpha=-group['lr'] * trust_ratio)

        return loss


class AsyncGradientCompressor:
    """Gradient compression for distributed training.

    Reduces communication overhead by compressing gradients.
    """

    def __init__(self, compression_ratio: float = 0.1):
        self.compression_ratio = compression_ratio
        self.error_feedback: dict[str, torch.Tensor] = {}

    def compress(self, name: str, gradient: torch.Tensor) -> torch.Tensor:
        """Compress gradient using top-k sparsification."""
        # Add error feedback from previous compression
        if name in self.error_feedback:
            gradient = gradient + self.error_feedback[name]

        # Top-k sparsification
        k = max(1, int(gradient.numel() * self.compression_ratio))
        _values, indices = torch.topk(gradient.abs().flatten(), k)
        mask = torch.zeros_like(gradient.flatten())
        mask[indices] = 1
        mask = mask.view_as(gradient)

        compressed = gradient * mask

        # Store error for feedback
        self.error_feedback[name] = gradient - compressed

        return compressed

    def decompress(self, gradient: torch.Tensor) -> torch.Tensor:
        """Decompress gradient (identity for top-k)."""
        return gradient


class LARS(optim.Optimizer):
    """Layer-wise Adaptive Rate Scaling optimizer.

    Scales learning rate per-layer based on the ratio of weight norm to gradient norm.
    Particularly effective for large batch distributed training.
    """

    def __init__(
        self,
        params,
        lr: float = 1.0,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        trust_coef: float = 0.001,
        eps: float = 1e-8,
    ):
        defaults = {
            'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay,
            'trust_coef': trust_coef, 'eps': eps
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                weight_norm = p.norm(2).item()
                grad_norm = grad.norm(2).item()

                # Compute local learning rate
                if weight_norm > 0 and grad_norm > 0:
                    local_lr = group['trust_coef'] * weight_norm / (
                        grad_norm + group['weight_decay'] * weight_norm + group['eps']
                    )
                else:
                    local_lr = 1.0

                # Apply weight decay
                if group['weight_decay'] > 0:
                    p.add_(p, alpha=-group['lr'] * group['weight_decay'])

                # Apply momentum
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(grad)

                # Apply update with LARS scaling
                p.add_(buf, alpha=-group['lr'] * local_lr)

        return loss


class SAMOptimizer(optim.Optimizer):
    """Sharpness-Aware Minimization optimizer.

    Seeks parameters in flat minima that generalize better.
    Wraps any base optimizer.
    """

    def __init__(self, params, base_optimizer: optim.Optimizer, rho: float = 0.05):
        defaults = {'rho': rho}
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.rho = rho

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        """First step: compute gradient at w + epsilon."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = self.rho / (grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is None:
                    continue
                # Store original params
                self.state[p]['old_p'] = p.data.clone()
                # Move to w + epsilon (ascent direction)
                e_w = p.grad * scale
                p.add_(e_w)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        """Second step: update at w + epsilon, then restore to updated w."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                # Restore original params
                p.data = self.state[p]['old_p']

        # Apply base optimizer update
        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    def _grad_norm(self) -> torch.Tensor:
        shared_device = self.param_groups[0]['params'][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group['params']
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def step(self, closure=None):
        """Standard step (for compatibility)."""
        raise NotImplementedError("Use first_step() and second_step() instead")
