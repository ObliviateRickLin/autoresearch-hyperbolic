import torch
from geoopt import Euclidean, ManifoldParameter, ManifoldTensor


class OptimMixin:
    _default_manifold = Euclidean()

    def __init__(self, *args, stabilize=None, **kwargs):
        self._stabilize = stabilize
        super().__init__(*args, **kwargs)

    def add_param_group(self, param_group: dict):
        param_group.setdefault("stabilize", self._stabilize)
        return super().add_param_group(param_group)

    def stabilize_group(self, group):
        pass

    def stabilize(self):
        for group in self.param_groups:
            self.stabilize_group(group)


class RiemannianAdam(OptimMixin, torch.optim.Adam):
    def __init__(self, *args, stabilize, **kwargs):
        super().__init__(*args, stabilize=stabilize, **kwargs)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        with torch.no_grad():
            for group in self.param_groups:
                if "step" not in group:
                    group["step"] = 0
                betas = group["betas"]
                weight_decay = group["weight_decay"]
                eps = group["eps"]
                learning_rate = group["lr"]
                amsgrad = group["amsgrad"]
                group["step"] += 1
                for point in group["params"]:
                    grad = point.grad
                    if grad is None:
                        continue
                    manifold = point.manifold if isinstance(point, (ManifoldParameter, ManifoldTensor)) else self._default_manifold
                    if grad.is_sparse:
                        raise RuntimeError("RiemannianAdam does not support sparse gradients")
                    state = self.state[point]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(point)
                        state["exp_avg_sq"] = torch.zeros_like(point)
                        if amsgrad:
                            state["max_exp_avg_sq"] = torch.zeros_like(point)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    if isinstance(point, (ManifoldParameter, ManifoldTensor)):
                        grad.add_(point, alpha=weight_decay)
                    grad = manifold.egrad2rgrad(point, grad)
                    exp_avg.mul_(betas[0]).add_(grad, alpha=1 - betas[0])
                    exp_avg_sq.mul_(betas[1]).add_(manifold.component_inner(point, grad), alpha=1 - betas[1])
                    if amsgrad:
                        max_exp_avg_sq = state["max_exp_avg_sq"]
                        torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                        denom = max_exp_avg_sq
                    else:
                        denom = exp_avg_sq
                    bias_correction1 = 1 - betas[0] ** group["step"]
                    bias_correction2 = 1 - betas[1] ** group["step"]
                    direction = (exp_avg / bias_correction1) / ((denom / bias_correction2).sqrt() + eps)
                    if not isinstance(point, (ManifoldParameter, ManifoldTensor)):
                        direction = direction + point * weight_decay
                    new_point, exp_avg_new = manifold.retr_transp(point, -learning_rate * direction, exp_avg)
                    point.copy_(new_point)
                    exp_avg.copy_(exp_avg_new)
                if group["stabilize"] is not None and group["step"] % group["stabilize"] == 0:
                    self.stabilize_group(group)
        return loss

    @torch.no_grad()
    def stabilize_group(self, group):
        for p in group["params"]:
            if not isinstance(p, (ManifoldParameter, ManifoldTensor)):
                continue
            state = self.state[p]
            if not state:
                continue
            manifold = p.manifold
            exp_avg = state["exp_avg"]
            p.copy_(manifold.projx(p))
            exp_avg.copy_(manifold.proju(p, exp_avg))


class DualOptimizer:
    def __init__(self, euclidean: torch.optim.Optimizer, hyperbolic: torch.optim.Optimizer | None = None):
        self.optimizer = [euclidean]
        if hyperbolic is not None:
            self.optimizer.append(hyperbolic)

    @property
    def param_groups(self):
        groups = []
        for opt in self.optimizer:
            groups.extend(opt.param_groups)
        return groups

    def step(self) -> None:
        for opt in self.optimizer:
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizer:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> list[dict]:
        return [opt.state_dict() for opt in self.optimizer]

    def load_state_dict(self, state_dicts: list[dict]) -> None:
        for opt, state in zip(self.optimizer, state_dicts):
            opt.load_state_dict(state)


def build_dual_optimizer(
    model,
    lr: float,
    weight_decay: float,
    hyp_lr: float | None = None,
    hyp_weight_decay: float = 0.0,
    stabilize: int = 10,
) -> DualOptimizer:
    hyp_lr = lr if hyp_lr is None else hyp_lr
    euclidean_decay = []
    euclidean_no_decay = []
    hyperbolic_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if isinstance(param, ManifoldParameter):
            hyperbolic_params.append(param)
            continue
        if (
            name.endswith(".bias")
            or "norm" in name.lower()
            or name.endswith(".scale")
            or (name.endswith(".weight") and "ln_" in name)
        ):
            euclidean_no_decay.append(param)
        else:
            euclidean_decay.append(param)
    euclidean = torch.optim.AdamW(
        [
            {"params": euclidean_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": euclidean_no_decay, "lr": lr, "weight_decay": 0.0},
        ]
    )
    hyperbolic = None
    if hyperbolic_params:
        hyperbolic = RiemannianAdam(hyperbolic_params, lr=hyp_lr, weight_decay=hyp_weight_decay, stabilize=stabilize)
    return DualOptimizer(euclidean, hyperbolic)
