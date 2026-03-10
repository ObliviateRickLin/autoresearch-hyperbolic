import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import LorentzNormalization
from .manifolds import Lorentz


class LorentzMultiheadAttention(nn.Module):
    def __init__(
        self,
        manifold: Lorentz,
        in_channels: int,
        out_channels: int,
        num_heads: int,
        use_weight: bool = True,
        power_k: float = 2.0,
        attention_type: str = "linear_focused",
        trans_heads_concat: bool = False,
        normalize: bool = False,
    ):
        super().__init__()
        self.manifold = manifold
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.attention_type = attention_type
        self.normalize = normalize
        self.power_k = power_k
        self.trans_heads_concat = trans_heads_concat

        self.Wk = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))
        self.Wq = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))
        if use_weight:
            self.Wv = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))

        self.scale = nn.Parameter(torch.tensor([math.sqrt(num_heads * out_channels)]))
        self.bias = nn.Parameter(torch.zeros(()))
        if self.attention_type == "linear_focused":
            self.v_map_mlp = nn.Linear(in_channels - 1, out_channels, bias=True)
            self.norm_scale = nn.Parameter(torch.ones(()))
        if self.trans_heads_concat:
            self.final_linear = nn.Linear(self.num_heads * self.out_channels, self.num_heads * self.out_channels - 1)

    @staticmethod
    def fp(x: torch.Tensor, p: float = 2.0) -> torch.Tensor:
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        norm_x_p = torch.norm(x**p, p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        return (norm_x / norm_x_p) * x**p

    def project(self, x: torch.Tensor) -> torch.Tensor:
        x_time = ((x**2).sum(dim=-1, keepdims=True) + self.manifold.c).clamp_min(1e-6).sqrt()
        return torch.cat([x_time, x], dim=-1)

    def shape_mask(self, mask: torch.Tensor, batch_size: int, num_heads: int, seq_len: int) -> torch.Tensor | None:
        if mask is None:
            return None
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, seq_len, seq_len):
                return mask
            raise ValueError("Mask with 4 dims must be [B, H, N, N]")
        if mask.dim() == 2:
            m, n = mask.shape
            if (m == seq_len) and (n == seq_len):
                return mask.unsqueeze(0).unsqueeze(0)
            return mask.unsqueeze(1).unsqueeze(2)
        if mask.dim() == 3:
            b, m, n = mask.shape
            if (b == 1) and (m == seq_len) and (n == seq_len):
                return mask.unsqueeze(1)
            if (b == batch_size) and (m == seq_len) and (n == seq_len):
                return mask.unsqueeze(1)
            if (b == batch_size) and (m == 1) and (n == seq_len):
                return mask.squeeze(1).unsqueeze(1).unsqueeze(2)
            if (b == batch_size) and (m == num_heads) and (n == seq_len):
                return mask.unsqueeze(2)
        raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")

    def apply_rotary_embeddings(self, x: torch.Tensor, freqs_complex: torch.Tensor) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs_complex
        x_out = torch.view_as_real(x_rotated)
        x_out = x_out.reshape(*x.shape)
        return x_out.type_as(x)

    def full_attention(
        self,
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        output_attentions: bool = False,
        mask: torch.Tensor | None = None,
    ):
        qs = self.project(qs)
        ks = self.project(ks)
        vs = self.project(vs)
        if self.normalize:
            normalizer = LorentzNormalization(self.manifold)
            qs = normalizer(qs)
            ks = normalizer(ks)
        att_weight = 2 * self.manifold.c + 2 * self.manifold.cinner(qs.transpose(1, 2), ks.transpose(1, 2))
        att_weight = att_weight / self.scale + self.bias
        if mask is not None:
            att_weight = att_weight.masked_fill(mask, -1e18)
        att_weight = F.softmax(att_weight, dim=-1)
        att_output = self.manifold.lorentzian_centroid(vs.transpose(1, 2), att_weight)
        att_output = att_output.transpose(1, 2)
        if self.trans_heads_concat:
            att_output_space = self.final_linear(att_output.reshape(att_output.size(0), att_output.size(1), -1))
            att_output_time = ((att_output_space**2).sum(dim=-1, keepdims=True) + self.manifold.c).sqrt()
            att_output = torch.cat([att_output_time, att_output_space], dim=-1)
        else:
            att_output = self.manifold.lorentzian_centroid(att_output)
        if output_attentions:
            return att_output, att_weight
        return att_output

    def linear_focus_attention(
        self,
        hyp_qs: torch.Tensor,
        hyp_ks: torch.Tensor,
        hyp_vs: torch.Tensor,
        output_attentions: bool = False,
        mask: torch.Tensor | None = None,
    ):
        del mask
        qs = hyp_qs[..., 1:]
        ks = hyp_ks[..., 1:]
        vs = hyp_vs[..., 1:]
        phi_qs = (F.relu(qs) + 1e-6) / (self.norm_scale.abs() + 1e-6)
        phi_ks = (F.relu(ks) + 1e-6) / (self.norm_scale.abs() + 1e-6)
        phi_qs = self.fp(phi_qs, p=self.power_k)
        phi_ks = self.fp(phi_ks, p=self.power_k)
        k_transpose_v = torch.einsum("bnhm,bnhd->bhmd", phi_ks, vs)
        numerator = torch.einsum("bnhm,bhmd->bnhd", phi_qs, k_transpose_v)
        denominator = torch.einsum("bnhd,bhd->bnh", phi_qs, torch.einsum("bnhd->bhd", phi_ks)).unsqueeze(-1)
        attn_output = numerator / (denominator + 1e-6)
        vss = self.v_map_mlp(vs)
        attn_output = attn_output + vss
        if self.trans_heads_concat:
            attn_output = self.final_linear(attn_output.reshape(attn_output.size(0), attn_output.size(1), -1))
        else:
            attn_output = attn_output.mean(dim=2)
        attn_output_time = ((attn_output**2).sum(dim=-1, keepdims=True) + self.manifold.c).sqrt()
        attn_output = torch.cat([attn_output_time, attn_output], dim=-1)
        if output_attentions:
            return attn_output, attn_output
        return attn_output

    def forward(
        self,
        query_input: torch.Tensor,
        source_input: torch.Tensor,
        output_attentions: bool = False,
        mask: torch.Tensor | None = None,
        rot_pos: torch.Tensor | None = None,
    ):
        batch_size, seq_length, _ = source_input.size()
        if mask is not None:
            mask = self.shape_mask(mask, batch_size, self.num_heads, seq_length)
        query = self.Wq(query_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1)
        key = self.Wk(source_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1)
        if rot_pos is not None:
            query = self.apply_rotary_embeddings(query, rot_pos)
            key = self.apply_rotary_embeddings(key, rot_pos)
        if self.use_weight:
            value = self.Wv(source_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1)
        else:
            value = source_input.view(batch_size, seq_length, self.num_heads, self.out_channels)
        if self.attention_type == "linear_focused":
            return self.linear_focus_attention(query, key, value, output_attentions, mask)
        if self.attention_type == "full":
            return self.full_attention(query, key, value, output_attentions, mask)
        raise NotImplementedError(f"Unknown attention type: {self.attention_type}")
