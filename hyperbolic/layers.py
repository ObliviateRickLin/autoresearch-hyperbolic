import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from geoopt import ManifoldParameter

from .manifolds import Lorentz


class LorentzLinear(nn.Module):
    def __init__(
        self,
        manifold_in: Lorentz,
        in_features: int,
        out_features: int,
        bias: bool = True,
        manifold_out: Lorentz | None = None,
        num_heads: int = 1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold_in
        self.c = manifold_in.c
        self.manifold_out = manifold_out
        self.num_heads = num_heads
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight, gain=math.sqrt(2))
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, x_manifold: str = "hyp", return_space: bool = False) -> torch.Tensor:
        if x_manifold != "hyp":
            x = torch.cat([torch.ones_like(x)[..., 0:1], x], dim=-1)
            x = self.manifold.expmap0(x)
        x_space = self.linear(x)
        if self.num_heads > 1:
            dim_per_head = self.out_features // self.num_heads
            x_space = x_space.reshape(*x_space.shape[:-1], self.num_heads, dim_per_head)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-8).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzNormalization(nn.Module):
    def __init__(self, manifold_in: Lorentz, manifold_out: Lorentz | None = None):
        super().__init__()
        self.manifold = manifold_in
        self.manifold_out = manifold_out
        self.c = manifold_in.c

    def forward(
        self,
        x: torch.Tensor,
        norm_factor: torch.Tensor | None = None,
        space_only: bool = False,
        return_space: bool = False,
    ) -> torch.Tensor:
        x_space = x if space_only else x[..., 1:]
        if norm_factor is not None:
            x_space = x_space * norm_factor
        else:
            x_space = x_space / x_space.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LResNet(nn.Module):
    def __init__(
        self,
        manifold_in: Lorentz,
        weight: torch.Tensor | None = None,
        batch_size: int | None = None,
        use_scale: bool = False,
        scale: float | None = None,
        learn_scale: bool = False,
        manifold_out: Lorentz | None = None,
    ):
        super().__init__()
        self.manifold = manifold_in
        if weight is not None:
            self.w_y = weight
        elif batch_size:
            self.w_y = nn.Parameter(torch.ones((batch_size, 1)))
        else:
            self.w_y = nn.Parameter(torch.tensor(1.0))
        self.scale = None
        self.learned_scale = False
        if use_scale:
            if scale is not None:
                if learn_scale:
                    self.scale = nn.Parameter(torch.tensor(math.log(scale)))
                    self.learned_scale = True
                else:
                    self.scale = scale
            else:
                self.scale = nn.Parameter(torch.tensor(4.0))
                self.learned_scale = True
        self.c = manifold_in.c
        self.manifold_out = manifold_out

    def forward(self, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        w_y = self.w_y if weight is None else weight
        ave = x + y * w_y
        denom = (-self.manifold.l_inner(ave, ave, dim=-1, keep_dim=True)).abs().clamp_min(1e-4).sqrt()
        out = self.c.sqrt() * ave / denom
        if self.scale is not None:
            if self.learned_scale:
                x_space = self.scale.exp() * out[..., 1:]
            else:
                x_space = self.scale * out[..., 1:]
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzRMSNorm(nn.Module):
    def __init__(self, manifold_in: Lorentz, dim: int, eps: float = 1e-8, manifold_out: Lorentz | None = None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.manifold_in = manifold_in
        self.manifold_out = manifold_out
        self.c = manifold_in.c

    def forward(self, x: torch.Tensor, space_only: bool = False, return_space: bool = False) -> torch.Tensor:
        x_space = x if space_only else x[..., 1:]
        rms = x_space.pow(2).mean(dim=-1, keepdim=True)
        weight = self.weight.view(*([1] * (x_space.dim() - 1)), self.dim)
        normed_space = x_space * torch.rsqrt(rms + self.eps) * weight
        if return_space:
            out = normed_space
        else:
            x_time = ((normed_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, normed_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzEmbeddings(nn.Module):
    def __init__(
        self,
        manifold_in: Lorentz,
        num_embeddings: int,
        embedding_dim: int,
        max_len: int = 5000,
        posit_embed: bool = False,
        manifold_out: Lorentz | None = None,
    ):
        super().__init__()
        self.manifold_in = manifold_in
        self.manifold_out = manifold_out or manifold_in
        self.posit_embed = posit_embed
        self.embedding = ManifoldParameter(
            self.manifold_in.random_normal(num_embeddings, embedding_dim, std=math.sqrt(0.02)),
            manifold=self.manifold_in,
        )
        if self.posit_embed:
            self.add_pos = LResNet(self.manifold_in, use_scale=True)
            self.positional_encoding = ManifoldParameter(
                self.manifold_in.random_normal(max_len, 1, embedding_dim, std=math.sqrt(0.02)),
                manifold=self.manifold_in,
                requires_grad=True,
            )
            self.point = LorentzLinear(
                self.manifold_in,
                embedding_dim,
                embedding_dim - 1,
                manifold_out=self.manifold_out,
            )

    def forward(self, source: torch.Tensor, step: int | None = None) -> torch.Tensor:
        assert source.max() < self.embedding.size(0), "Token index cannot exceed vocab size"
        emb = self.embedding.index_select(0, source.reshape(-1)).view(*source.shape, -1)
        if self.posit_embed:
            pos = self.positional_encoding[: source.size(1)] if step is None else self.positional_encoding[step]
            emb = self.add_pos(emb, pos.transpose(0, 1))
            emb = self.point(emb)
            return emb
        return emb * (self.manifold_out.c / self.manifold_in.c).sqrt()


class LorentzFeedForward(nn.Module):
    def __init__(self, manifold: Lorentz, dim: int, inter_dim: int):
        super().__init__()
        self.manifold = manifold
        self.c = manifold.c
        self.w1 = LorentzLinear(self.manifold, dim, inter_dim - 1)
        self.w2 = LorentzLinear(self.manifold, inter_dim, dim - 1)
        self.w3 = LorentzLinear(self.manifold, dim, inter_dim - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1_space = F.silu(self.w1(x, return_space=True))
        x3_space = self.w3(x, return_space=True)
        x_space = x1_space * x3_space
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-6).sqrt()
        x = torch.cat([x_time, x_space], dim=-1)
        return self.w2(x)
