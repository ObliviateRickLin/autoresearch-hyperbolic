import math
from dataclasses import dataclass

import torch
from torch import nn

from .attention import LorentzMultiheadAttention
from .layers import LResNet, LorentzEmbeddings, LorentzFeedForward, LorentzLinear, LorentzRMSNorm
from .manifolds import Lorentz


def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    head_dim -= 1
    assert head_dim % 2 == 0, "Per-head hidden size must be odd so the rotary spatial size is even."
    theta_numerator = torch.arange(0, head_dim, 2).float()
    inv_freq = 1.0 / (theta ** (theta_numerator / head_dim))
    steps = torch.arange(seq_len)
    freqs = torch.outer(steps, inv_freq).float()
    return torch.polar(torch.ones_like(freqs), freqs)


@dataclass
class HyperbolicGPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 8192
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 390
    curvature: float = 1.0
    learnable_curvature: bool = False

    @property
    def arch(self) -> str:
        return f"L{self.n_layer}_W{self.n_embd}_A{self.n_head}"


class DecoderBlock(nn.Module):
    def __init__(self, manifold: Lorentz, d_model: int, n_head: int):
        super().__init__()
        dim_per_head = d_model // n_head
        self.attn = LorentzMultiheadAttention(
            manifold,
            dim_per_head,
            dim_per_head,
            n_head,
            attention_type="full",
            trans_heads_concat=True,
        )
        self.ln_1 = LorentzRMSNorm(manifold, d_model - 1)
        self.mlp = LorentzFeedForward(manifold, d_model, d_model * 4)
        self.ln_2 = LorentzRMSNorm(manifold, d_model - 1)
        self.res1 = LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))
        self.res2 = LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, rope: torch.Tensor | None = None) -> torch.Tensor:
        lx = self.ln_1(x)
        ax = self.attn(lx, lx, output_attentions=False, mask=attn_mask, rot_pos=rope)
        x = self.res1(x, ax)
        x = self.res2(x, self.mlp(self.ln_2(x)))
        return x


class LTransformerDecoder(nn.Module):
    def __init__(self, config: HyperbolicGPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "Embedding width must be divisible by number of heads."
        head_dim = config.n_embd // config.n_head
        assert head_dim % 2 == 1, "Per-head hidden size must be odd."
        self.config = config
        self.vocab_size = config.vocab_size
        self.context_length = config.sequence_len
        self.layers = config.n_layer
        self.width = config.n_embd
        self.heads = config.n_head
        self.manifold_in = Lorentz(config.curvature, learnable=config.learnable_curvature)
        self.manifold_hidden = Lorentz(config.curvature, learnable=config.learnable_curvature)
        self.manifold_out = Lorentz(config.curvature, learnable=config.learnable_curvature)

        self.token_embed = LorentzEmbeddings(
            self.manifold_in,
            self.vocab_size,
            self.width,
            posit_embed=False,
            manifold_out=self.manifold_hidden,
        )
        self.resblocks = nn.ModuleList(
            [DecoderBlock(self.manifold_hidden, self.width, self.heads) for _ in range(self.layers)]
        )
        self.ln_final = LorentzRMSNorm(self.manifold_hidden, self.width - 1)
        self.final_proj = LorentzLinear(
            self.manifold_hidden,
            self.width,
            self.width - 1,
            manifold_out=self.manifold_hidden,
        )
        self.mapping = nn.Linear(self.width, self.vocab_size, bias=False)

        attn_mask = torch.triu(torch.ones((self.context_length, self.context_length), dtype=torch.bool), diagonal=1)
        self.register_buffer("attn_mask", attn_mask, persistent=False)
        rope_vals = precompute_theta_pos_frequencies(head_dim, self.context_length)
        self.register_buffer("freqs_complex", rope_vals, persistent=False)

    def estimate_flops(self) -> int:
        return 6 * sum(p.numel() for p in self.parameters())

    def forward(
        self,
        text_tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        max_len = text_tokens.shape[-1]
        causal = self.attn_mask[:max_len, :max_len]
        full_mask = causal.unsqueeze(0)
        if attn_mask is not None:
            full_mask = full_mask | attn_mask
        token_embeddings = self.token_embed(text_tokens)
        freqs_cis = self.freqs_complex[:max_len]
        decoder_features = token_embeddings
        for block in self.resblocks:
            decoder_features = block(decoder_features, full_mask, freqs_cis)
        decoder_features = self.final_proj(decoder_features)
        decoder_features = self.ln_final(decoder_features)
        logits = self.mapping(decoder_features).float()
        if targets is not None:
            return nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=reduction,
            )
        return logits
