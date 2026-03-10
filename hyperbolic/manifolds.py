from typing import Optional, Tuple

import geoopt
import torch
from geoopt import Lorentz as GeooptLorentz


def arcosh(x: torch.Tensor) -> torch.Tensor:
    z = torch.sqrt(torch.clamp_min(x.double().pow(2) - 1.0, 1e-6))
    return torch.log(x + z).to(x.dtype)


class Lorentz(GeooptLorentz):
    """Small Lorentz-manifold wrapper adapted from HELM."""

    def __init__(self, c: float = 1.0, learnable: bool = False):
        super().__init__(c, learnable=learnable)
        self.max_norm = 50.0
        self.min_norm = 1e-6
        self.eps = {torch.float32: 1e-6, torch.float64: 1e-8}
        self.name = "Lorentz"
        self.c = self.k

    def l_inner(self, x: torch.Tensor, y: torch.Tensor, keep_dim: bool = False, dim: int = -1) -> torch.Tensor:
        xy = x * y
        xy.narrow(dim, 0, 1).mul_(-1)
        return xy.sum(dim=dim, keepdim=keep_dim)

    def cinner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        time_term = torch.matmul(x[..., :1], y[..., :1].transpose(-1, -2))
        space_term = torch.matmul(x[..., 1:], y[..., 1:].transpose(-1, -2))
        return space_term - time_term

    def induced_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xy_inner = self.l_inner(x, y)
        sqrt_c = self.c.sqrt()
        return sqrt_c * arcosh((xy_inner / self.c).clamp_min(1 + self.eps[x.dtype]))

    def lorentzian_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xy_inner = self.l_inner(x, y)
        return -2 * (self.c + xy_inner)

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
        x_tan = torch.cat((zeros, x), dim=-1)
        return self.expmap0(x_tan)

    def normalize_tan0(self, p_tan: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(p_tan)
        zeros[..., 0] = self.c.sqrt()
        return self.proju(zeros, p_tan)

    def lorentzian_centroid(self, x: torch.Tensor, weight: Optional[torch.Tensor] = None, dim: int = -2) -> torch.Tensor:
        if weight is not None:
            ave = torch.matmul(weight, x)
        else:
            ave = x.mean(dim=dim)
        denom = (-self.l_inner(ave, ave, dim=-1, keep_dim=True)).abs().clamp_min(self.eps[x.dtype]).sqrt()
        return self.c.sqrt() * ave / denom

    def random_normal(
        self,
        *size,
        mean: float = 0.0,
        std: float = 1.0,
        dtype=None,
        device=None,
    ) -> geoopt.ManifoldTensor:
        if device is not None and device != self.c.device:
            raise ValueError("device does not match manifold device")
        if dtype is not None and dtype != self.c.dtype:
            raise ValueError("dtype does not match manifold dtype")
        shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
        tens = torch.randn(*shape, device=self.c.device, dtype=self.c.dtype) * std + mean
        tens /= tens.norm(dim=-1, keepdim=True)
        return geoopt.ManifoldTensor(self.expmap0(tens), manifold=self)

    def origin(
        self,
        *size,
        dtype=None,
        device=None,
        seed: int = 42,
    ) -> geoopt.ManifoldTensor:
        del seed
        if dtype is None:
            dtype = self.c.dtype
        if device is None:
            device = self.c.device
        zero_point = torch.zeros(*size, dtype=dtype, device=device)
        zero_point[..., 0] = self.c.sqrt()
        return geoopt.ManifoldTensor(zero_point, manifold=self)

    def _check_point_on_manifold(
        self,
        x: torch.Tensor,
        *,
        atol: float = 1e-5,
        rtol: float = 1e-5,
        dim: int = -1,
    ) -> Tuple[bool, Optional[str]]:
        dn = x.size(dim) - 1
        quad_form = -(x.narrow(dim, 0, 1) ** 2) + (x.narrow(dim, 1, dn) ** 2).sum(dim=dim, keepdim=True)
        ok = torch.allclose(quad_form, -self.k, atol=atol, rtol=rtol)
        reason = None if ok else f"'x' minkowski quadratic form is not equal to {-self.k.item()}"
        return ok, reason
