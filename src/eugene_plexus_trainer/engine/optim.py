"""Optimizer factory plus a self-contained Muon composite optimizer."""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

log = logging.getLogger(__name__)


def build_optimizer(
    model: torch.nn.Module,
    *,
    kind: str,
    lr: float,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
    momentum: float = 0.95,
    ns_steps: int = 5,
) -> torch.optim.Optimizer:
    """Construct an optimizer for ``model`` selected by ``kind``."""
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "adamw":
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused and torch.cuda.is_available(),
        )
    if kind == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    if kind == "muon":
        return Muon(
            model,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            momentum=momentum,
            ns_steps=ns_steps,
        )
    raise ValueError(f"unknown optimizer kind: {kind!r}")


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Compute an orthogonalization of ``G`` via the quintic Newton-Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() / (G.norm() + 1e-7)
    transposed = G.shape[0] > G.shape[1]
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    out: torch.Tensor = X.to(G.dtype)
    return out


class Muon(torch.optim.Optimizer):
    """Composite optimizer: Muon for 2D non-embedding weights, AdamW for the rest."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        momentum: float = 0.95,
        ns_steps: int = 5,
    ) -> None:
        owner_type: dict[int, type[nn.Module]] = {}
        for module in model.modules():
            for p in module.parameters(recurse=False):
                owner_type[p.data_ptr()] = type(module)

        muon_params: list[torch.nn.Parameter] = []
        adamw_params: list[torch.nn.Parameter] = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            owner = owner_type.get(p.data_ptr())
            is_embedding = owner is not None and issubclass(owner, nn.Embedding)
            if p.dim() == 2 and not is_embedding:
                muon_params.append(p)
            else:
                adamw_params.append(p)

        defaults: dict[str, Any] = {
            "lr": lr,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": eps,
            "momentum": momentum,
            "ns_steps": ns_steps,
        }
        param_groups: list[dict[str, Any]] = [
            {"params": muon_params, "use_muon": True},
            {"params": adamw_params, "use_muon": False},
        ]
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform a single optimization step over both param groups."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            if group["use_muon"]:
                momentum = group["momentum"]
                ns_steps = group["ns_steps"]
                self._step_muon(group["params"], lr, momentum, ns_steps)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                self._step_adamw(group["params"], lr, weight_decay, beta1, beta2, eps)

        return loss

    def _step_muon(
        self,
        params: list[torch.nn.Parameter],
        lr: float,
        momentum: float,
        ns_steps: int,
    ) -> None:
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.float()
            state = self.state[p]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = g.clone()
                state["momentum_buffer"] = buf
            buf.mul_(momentum).add_(g)
            update = g.add(buf, alpha=momentum)
            mat = update.reshape(update.shape[0], -1)
            orth = zeropower_via_newtonschulz5(mat, ns_steps).reshape(update.shape)
            rms = g.norm() / (orth.norm() + 1e-8)
            p.data.add_(orth.to(p.dtype), alpha=-lr * rms)

    def _step_adamw(
        self,
        params: list[torch.nn.Parameter],
        lr: float,
        weight_decay: float,
        beta1: float,
        beta2: float,
        eps: float,
    ) -> None:
        for p in params:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)
            state["step"] += 1
            step = state["step"]
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]

            exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)

            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            denom = (exp_avg_sq.sqrt() / (bias_correction2**0.5)).add_(eps)
            step_size = lr / bias_correction1

            if weight_decay != 0.0:
                p.data.mul_(1 - lr * weight_decay)
            p.data.addcdiv_(exp_avg, denom, value=-step_size)
