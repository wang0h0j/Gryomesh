#!/usr/bin/env python3
"""Tiny Focus (VLM-LLM + Optional CPU-Engram) — 单文件自包含最小可复现训练脚本。

对应技术报告: `docs/FOCUS_TECH_REPORT.md`《专注是注意力的下一步（Focus is the Next Step）》
特点:
  - 零项目私有依赖（仅需 PyTorch；若安装 matplotlib 可自动导出多层注意力热力图）；
  - 完整保留核心架构四件套：
      1. PatchConceptVAE (4:1 压缩 + 块内重建约束 recCE)
      2. 双尺度时序规划分支（因果历史编码 + AdaLN-Zero DiT 纯噪声 2 步 Flow Matching + 对称 InfoNCE）
      3. 入口 .detach() 梯度物理隔离（防止 AR 主干将 <P> 劫持为 Attention Sink）
      4. 完整因果下三角 + 明文 Key 软距离衰减（<P> 槽位零衰减）
  - 可选 `--use_engram 1` 一键开启 CPU 内存常驻 2/3-gram 稀疏条件记忆（SparseAdam 稀疏更新，0 VRAM）；
  - 默认采用 UTF-8 字节级词表 (V=259)，无需外部 Tokenizer 文件即可直接训练任意 `.txt` / `.jsonl` 语料。

快速运行:
  # 1. 喂入任意本地文本文件（推荐 >= 1MB 中文/英文文本）
  python3 examples/train_tiny_focus.py --text_path your_corpus.txt --steps 1000

  # 2. 开启 CPU-Engram 条件记忆对照
  python3 examples/train_tiny_focus.py --text_path your_corpus.txt --steps 1000 --use_engram 1

  # 3. 无外部数据时直接用内置合成语料 10 秒快速验证全流程
  python3 examples/train_tiny_focus.py --steps 50
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. 配置与极简基础组件（RMSNorm / RoPE / SwiGLU / GQA）
# =============================================================================

@dataclass
class TinyFocusConfig:
    vocab_size: int = 259          # 0..255 UTF-8 bytes + 256 PAD + 257 BOS + 258 EOS
    eos_token_id: int = 258
    hidden_size: int = 256
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: int = 4
    ffn_size: int = 640
    max_seq_len: int = 512

    # 双流规划参数（4:1 压缩：每 32 token 压为 8 个概念槽）
    chunk_tokens: int = 32
    patch_size: int = 4
    concept_dim: int = 256
    hist_layers: int = 2
    dit_layers: int = 4
    dit_heads: int = 4
    sample_steps: int = 2
    text_decay_slope: float = 0.015

    # 损失权重
    diff_weight: float = 0.50
    diag_ce_weight: float = 0.25
    rec_weight: float = 0.15

    # 可选 CPU-Engram 静态条件记忆
    use_engram: bool = False
    engram_slots_per_head: int = 65536
    engram_head_dim: int = 32
    engram_inject_layers: tuple[int, ...] = (1, 3, 5)

    @property
    def plan_tokens(self) -> int:
        assert self.chunk_tokens % self.patch_size == 0
        return self.chunk_tokens // self.patch_size


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


def _build_rope(head_dim: int, max_len: int, theta: float = 10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(max_len).float()
    freqs = torch.outer(pos, inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.size(-1) // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, ffn_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GQABlock(nn.Module):
    def __init__(self, cfg: TinyFocusConfig):
        super().__init__()
        self.n_heads = cfg.num_heads
        self.n_kv = cfg.num_kv_heads
        self.n_rep = cfg.num_heads // cfg.num_kv_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim

        self.attn_norm = RMSNorm(cfg.hidden_size)
        self.qkv = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp_norm = RMSNorm(cfg.hidden_size)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.ffn_size)

        cos, sin = _build_rope(self.head_dim, cfg.max_seq_len * 2)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, t_len, h_dim = x.shape
        xn = self.attn_norm(x)
        q, k, v = self.qkv(xn).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(bsz, t_len, self.n_heads, self.head_dim)
        k = k.view(bsz, t_len, self.n_kv, self.head_dim)
        v = v.view(bsz, t_len, self.n_kv, self.head_dim)

        cos = self.cos[:t_len].to(dtype=q.dtype).unsqueeze(1)
        sin = self.sin[:t_len].to(dtype=q.dtype).unsqueeze(1)
        q = (q * cos + _rotate_half(q) * sin).transpose(1, 2)
        k = (k * cos + _rotate_half(k) * sin).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            probs = torch.softmax(scores + attn_mask.float(), dim=-1)
            y = torch.matmul(probs.to(dtype=v.dtype), v)
            attn_avg = probs.mean(dim=1).detach().cpu()
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            attn_avg = None

        y = y.transpose(1, 2).reshape(bsz, t_len, h_dim)
        x = x + self.o_proj(y)
        x = x + self.mlp(self.mlp_norm(x))
        return x, attn_avg


# =============================================================================
# 2. 前端概念压缩器 PatchConceptVAE + 双尺度扩散规划塔
# =============================================================================

class PatchConceptVAE(nn.Module):
    """4:1 概念压缩器 + 4-token 块内重建解码器（防概念塌缩）。"""

    def __init__(self, hidden_size: int, concept_dim: int, patch_size: int):
        super().__init__()
        self.patch_size = patch_size
        self.pos_enc = nn.Parameter(torch.randn(1, 1, patch_size, hidden_size) * 0.02)
        self.enc_norm = RMSNorm(hidden_size)
        self.enc_proj = nn.Linear(hidden_size * patch_size, concept_dim, bias=False)
        self.dec_proj = nn.Linear(concept_dim, hidden_size * patch_size, bias=False)
        self.dec_norm = RMSNorm(hidden_size)

    def encode(self, e_patches: torch.Tensor) -> torch.Tensor:
        # e_patches: [B, N_patches, P, H] -> [B, N_patches, d_c] (unit-norm)
        x = self.enc_norm(e_patches + self.pos_enc.to(dtype=e_patches.dtype))
        z = self.enc_proj(x.reshape(x.size(0), x.size(1), -1))
        return F.normalize(z.float(), dim=-1, eps=1e-6)

    def reconstruction_loss(self, z: torch.Tensor, target_ids: torch.Tensor, lm_weight: torch.Tensor) -> torch.Tensor:
        # z: [B, N, d_c], target_ids: [B, N, P]
        bsz, n_p, _ = z.shape
        h_rec = self.dec_proj(z.to(dtype=lm_weight.dtype)).view(bsz, n_p, self.patch_size, -1)
        h_rec = self.dec_norm(h_rec)
        logits = F.linear(h_rec, lm_weight.detach()).float()
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1), ignore_index=-100)


class AdaLNZeroDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, dim * 2)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6, bias=True))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, cond_t: torch.Tensor) -> torch.Tensor:
        s1, sh1, g1, s2, sh2, g2 = self.ada(cond_t).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1) + sh1
        bsz, r_len, dim = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, r_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, r_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, r_len, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(bsz, r_len, dim)
        x = x + g1 * self.o_proj(y)
        h2 = self.norm2(x) * (1.0 + s2) + sh2
        return x + g2 * self.mlp(h2)


class DiffusionTemporalPlanner(nn.Module):
    """因果历史编码器 + AdaLN-Zero DiT Flow Matching 扩散规划塔。"""

    def __init__(self, cfg: TinyFocusConfig):
        super().__init__()
        d = cfg.concept_dim
        r = cfg.plan_tokens
        self.r_len = r
        self.slot_emb = nn.Parameter(torch.randn(1, r, d) * 0.02)
        self.hist_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.dit_heads, dim_feedforward=d * 2,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(cfg.hist_layers)
        )
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.cond_proj = nn.Linear(d, d, bias=False)
        self.dit_blocks = nn.ModuleList(AdaLNZeroDiTBlock(d, cfg.dit_heads) for _ in range(cfg.dit_layers))
        self.out_norm = RMSNorm(d)
        self.out_head = nn.Linear(d, d, bias=False)

    def _time_emb(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return self.t_mlp(torch.cat((ang.sin(), ang.cos()), dim=-1))

    def encode_causal_history(self, z_hist: torch.Tensor) -> torch.Tensor:
        # z_hist: [B, M, R, d] -> 块级因果注意力聚合长程历史
        bsz, m_chunks, r_len, d = z_hist.shape
        blk_sum = z_hist.mean(dim=2)  # [B, M, d]
        causal_mask = torch.triu(torch.ones(m_chunks, m_chunks, device=z_hist.device, dtype=torch.bool), diagonal=1)
        h = blk_sum
        for layer in self.hist_layers:
            h = layer(h, src_mask=causal_mask)
        # 将块级长程摘要广播回 R 槽并与当前块概念残差融合
        return F.normalize(z_hist + h.unsqueeze(2), dim=-1, eps=1e-6)

    def predict_velocity(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = z_t + self.cond_proj(cond) + self.slot_emb.to(dtype=z_t.dtype)
        t_c = self._time_emb(t, h.size(-1)).to(dtype=h.dtype)
        for blk in self.dit_blocks:
            h = blk(h, t_c)
        return self.out_head(self.out_norm(h))

    def sample_from_noise(self, cond: torch.Tensor, steps: int = 2) -> torch.Tensor:
        z = torch.randn_like(cond)
        dt = 1.0 / float(steps)
        for s in range(steps):
            t_cur = torch.full((cond.size(0),), float(s) * dt, device=cond.device, dtype=torch.float32)
            z = z + dt * self.predict_velocity(z, t_cur, cond)
        return F.normalize(z.float(), dim=-1, eps=1e-6)


# =============================================================================
# 3. 可选 CPU 内存常驻 Engram 静态条件记忆（0 VRAM + SparseAdam）
# =============================================================================

class _CPUTransfer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_cpu: torch.Tensor, dev: torch.device, dtype: torch.dtype):
        ctx.cpu_dtype = x_cpu.dtype
        return x_cpu.to(device=dev, dtype=dtype, non_blocking=(dev.type == "cuda"))

    @staticmethod
    def backward(ctx, grad_gpu: torch.Tensor):
        return grad_gpu.detach().to(device="cpu", dtype=ctx.cpu_dtype), None, None


class TinyCPUEngramTable(nn.Module):
    _P1 = (1000003, 1000033, 1000037, 1000039)
    _P2 = (1000081, 1000099, 1000117, 1000121)
    _P3 = (0, 0, 1000133, 1000151)

    def __init__(self, slots_per_head: int, head_dim: int, eos_id: int):
        super().__init__()
        self.slots = slots_per_head
        self.eos_id = eos_id
        self.tables = nn.ModuleList(nn.Embedding(slots_per_head, head_dim, sparse=True) for _ in range(4))
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02)

    def lookup(self, ids_cpu: torch.Tensor, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        x0 = ids_cpu.to(dtype=torch.int64)
        x1 = torch.zeros_like(x0)
        x2 = torch.zeros_like(x0)
        if x0.size(1) > 1:
            x1[:, 1:] = torch.where(x0[:, :-1] != self.eos_id, x0[:, :-1], 0)
        if x0.size(1) > 2:
            ok2 = (x0[:, :-2] != self.eos_id) & (x0[:, 1:-1] != self.eos_id)
            x2[:, 2:] = torch.where(ok2, x0[:, :-2], 0)
        parts = []
        for i in range(4):
            h = (x0 * self._P1[i]) ^ (x1 * self._P2[i])
            if self._P3[i]:
                h = h ^ (x2 * self._P3[i])
            parts.append(self.tables[i](torch.remainder(h.abs(), self.slots)))
        return _CPUTransfer.apply(torch.cat(parts, dim=-1), dev, dtype)


class EngramInjector(nn.Module):
    def __init__(self, hidden_size: int, engram_dim: int):
        super().__init__()
        self.h_norm = RMSNorm(hidden_size)
        self.e_norm = RMSNorm(engram_dim)
        self.q_proj = nn.Linear(hidden_size, 32, bias=False)
        self.k_proj = nn.Linear(engram_dim, 32, bias=False)
        self.v_proj = nn.Linear(engram_dim, hidden_size, bias=False)
        self.bias = nn.Parameter(torch.tensor(-1.5))
        nn.init.zeros_(self.v_proj.weight)

    def forward(self, h: torch.Tensor, e_inter: torch.Tensor, is_plan: torch.Tensor) -> torch.Tensor:
        s = (self.q_proj(self.h_norm(h)).float() * self.k_proj(self.e_norm(e_inter)).float()).sum(-1, keepdim=True) / math.sqrt(32.0) + self.bias.float()
        # Signed-sqrt-sigmoid 门控（防饱和）
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs() + 1e-6)) * (~is_plan).float().view(1, -1, 1)
        return h + (gate * self.v_proj(self.e_norm(e_inter)).float()).to(dtype=h.dtype)


# =============================================================================
# 4. TinyFocus 主模型（双流交织 + .detach() 隔离 + 明文软衰减）
# =============================================================================

def _diagonal_dual_ce(z_pred: torch.Tensor, z_tgt: torch.Tensor, logit_scale: nn.Parameter) -> tuple[torch.Tensor, torch.Tensor]:
    # [B, N, R, d] -> 块级汇总向量 [B*N, d]
    p = F.normalize(z_pred.float().mean(dim=2).reshape(-1, z_pred.size(-1)), dim=-1, eps=1e-6)
    g = F.normalize(z_tgt.float().mean(dim=2).reshape(-1, z_tgt.size(-1)), dim=-1, eps=1e-6)
    n = p.size(0)
    if n < 2:
        z0 = torch.zeros((), device=z_pred.device)
        return z0, z0
    scale = logit_scale.exp().clamp(1.0, 50.0)
    sim = (p @ g.T) * scale
    labels = torch.arange(n, device=p.device)
    loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
    top1 = (sim.argmax(dim=-1) == labels).float().mean()
    return loss, top1


class TinyFocusLM(nn.Module):
    def __init__(self, cfg: TinyFocusConfig):
        super().__init__()
        self.cfg = cfg
        h, d_c = cfg.hidden_size, cfg.concept_dim
        self.lm_head = nn.Linear(h, cfg.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

        self.concept_vae = PatchConceptVAE(h, d_c, cfg.patch_size)
        self.planner = DiffusionTemporalPlanner(cfg)
        self.hist_proj = nn.Linear(d_c, h, bias=False)
        self.plan_proj = nn.Linear(d_c, h, bias=False)
        self.plan_scale = nn.Parameter(torch.tensor(0.10))
        self.diag_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        self.layers = nn.ModuleList(GQABlock(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(h)

        self.engram_table: Optional[TinyCPUEngramTable] = None
        if cfg.use_engram:
            d_e = 4 * cfg.engram_head_dim
            self.engram_table = TinyCPUEngramTable(cfg.engram_slots_per_head, cfg.engram_head_dim, cfg.eos_token_id)
            self.engram_to_vae = nn.Linear(d_e, h, bias=False)
            nn.init.zeros_(self.engram_to_vae.weight)
            self.engram_map = {li: idx for idx, li in enumerate(cfg.engram_inject_layers) if li < cfg.num_layers}
            self.engram_injs = nn.ModuleList(EngramInjector(h, d_e) for _ in self.engram_map)

    def to_device_keep_engram_cpu(self, device: torch.device) -> "TinyFocusLM":
        for name, mod in self.named_children():
            if name == "engram_table":
                mod.to("cpu")
            else:
                mod.to(device)
        for p in self.parameters(recurse=False):
            p.data = p.data.to(device)
        return self

    def forward(
        self,
        ids_dev: torch.Tensor,
        ids_cpu: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        shuffle_plan: bool = False,
        zero_plan: bool = False,
        capture_layers: Optional[set[int]] = None,
        append_tail_plan: bool = False,
    ) -> dict[str, object]:
        cfg = self.cfg
        bsz, seq_len = ids_dev.shape
        c_len, p_len, r_len = cfg.chunk_tokens, cfg.patch_size, cfg.plan_tokens
        half_r, q_r = r_len // 2, r_len // 4
        n_full = seq_len // c_len
        if append_tail_plan and labels is None and seq_len > 0 and (seq_len % c_len == 0):
            n_ins = n_full
        else:
            n_ins = max(0, n_full - 1) if (seq_len % c_len == 0) else n_full
        dtype = self.lm_head.weight.dtype

        e_mem = None
        if self.engram_table is not None:
            ic = ids_cpu if ids_cpu is not None else ids_dev.detach().cpu()
            e_mem = self.engram_table.lookup(ic, ids_dev.device, dtype)

        diff_loss = torch.zeros((), device=ids_dev.device)
        diag_ce = torch.zeros((), device=ids_dev.device)
        diag_t1 = torch.zeros((), device=ids_dev.device)
        rec_loss = torch.zeros((), device=ids_dev.device)
        p_cos = torch.zeros((), device=ids_dev.device)
        p_div = torch.zeros((), device=ids_dev.device)

        if n_ins > 0:
            # 1. 前端概念压缩
            ids_m = ids_dev[:, : n_full * c_len].view(bsz, n_full * r_len, p_len)
            e_in = F.embedding(ids_m, self.lm_head.weight.detach())
            if e_mem is not None:
                e_in = e_in + self.engram_to_vae(e_mem[:, : n_full * c_len].view(bsz, n_full * r_len, p_len, -1))
            z_flat = self.concept_vae.encode(e_in)
            z_all = z_flat.view(bsz, n_full, r_len, cfg.concept_dim)

            if labels is not None and cfg.rec_weight > 0:
                rec_loss = self.concept_vae.reconstruction_loss(
                    z_flat, labels[:, : n_full * c_len].view(bsz, n_full * r_len, p_len), self.lm_head.weight
                )

            # 2. 双尺度历史编码与未来目标构造（短距 1 块 + 长程 2..4 块）
            z_hist = z_all[:, :n_ins].detach()
            cond = self.planner.encode_causal_history(z_hist)
            n_pair = min(n_ins, n_full - 1)

            z_fut = None
            if labels is not None and n_pair > 0:
                z_s = F.normalize(z_all[:, 1 : 1 + n_pair].view(bsz, n_pair, half_r, 2, -1).mean(dim=3), dim=-1, eps=1e-6)
                z_l_sum = torch.zeros_like(z_s)
                z_l_cnt = torch.zeros((bsz, n_pair, 1, 1), device=ids_dev.device)
                for hop in (2, 3, 4):
                    if n_full > hop:
                        lh = min(n_pair, n_full - hop)
                        z_l_sum[:, :lh] += z_all[:, hop : hop + lh].view(bsz, lh, half_r, 2, -1).mean(dim=3)
                        z_l_cnt[:, :lh] += 1.0
                z_l = torch.where(z_l_cnt > 0.5, F.normalize(z_l_sum / z_l_cnt.clamp_min(1.0), dim=-1, eps=1e-6), z_s)
                z_fut = torch.cat((z_s, z_l), dim=2)  # [B, n_pair, R, d_c]

                # Flow Matching 速度场监督
                z1 = z_fut.detach().reshape(bsz * n_pair, r_len, cfg.concept_dim)
                z0 = torch.randn_like(z1)
                t_r = torch.rand((bsz * n_pair,), device=ids_dev.device)
                z_t = (1.0 - t_r.view(-1, 1, 1)) * z0 + t_r.view(-1, 1, 1) * z1
                v_pred = self.planner.predict_velocity(z_t, t_r, cond[:, :n_pair].reshape(bsz * n_pair, r_len, -1))
                diff_loss = (v_pred - (z1 - z0)).pow(2).mean()

            # 3. 2 步纯高斯噪声采样脑补未来
            z_draft = self.planner.sample_from_noise(cond.reshape(bsz * n_ins, r_len, -1), steps=cfg.sample_steps)
            z_draft = z_draft.view(bsz, n_ins, r_len, cfg.concept_dim)

            if labels is not None and n_pair > 0 and z_fut is not None:
                diag_ce, diag_t1 = _diagonal_dual_ce(z_draft[:, :n_pair], z_fut, self.diag_logit_scale)
                with torch.no_grad():
                    p_cos = (z_draft[:, :n_pair] * z_fut).sum(-1).mean()
                    if bsz > 1:
                        p_div = (z_draft[:, :n_pair] * torch.roll(z_draft[:, :n_pair], 1, dims=0)).sum(-1).mean()

            # 4. 组装双尺度 <P> 并执行 .detach() 物理断梯度
            zh_s = F.normalize(z_hist.view(bsz, n_ins, q_r, r_len // q_r, -1).mean(dim=3), dim=-1, eps=1e-6)
            zh_l = F.normalize(cond.detach().view(bsz, n_ins, q_r, r_len // q_r, -1).mean(dim=3), dim=-1, eps=1e-6)
            zd_s = F.normalize(z_draft.detach()[:, :, :half_r].view(bsz, n_ins, q_r, 2, -1).mean(dim=3), dim=-1, eps=1e-6)
            zd_l = F.normalize(z_draft.detach()[:, :, half_r:].view(bsz, n_ins, q_r, 2, -1).mean(dim=3), dim=-1, eps=1e-6)
            z_h_cat = torch.cat((zh_s, zh_l), dim=2)
            z_f_cat = torch.cat((zd_s, zd_l), dim=2)
            if shuffle_plan and bsz > 1:
                z_h_cat = torch.roll(z_h_cat, 1, dims=0)
                z_f_cat = torch.roll(z_f_cat, 1, dims=0)

            plan_emb = torch.cat((self.hist_proj(z_h_cat.to(dtype)), self.plan_proj(z_f_cat.to(dtype))), dim=2) * self.plan_scale.to(dtype)
            if zero_plan:
                plan_emb = torch.zeros_like(plan_emb)
        else:
            plan_emb = torch.empty((bsz, 0, r_len, cfg.hidden_size), device=ids_dev.device, dtype=dtype)

        # 5. 交织明文与 <P> 槽位
        tok_emb = F.embedding(ids_dev, self.lm_head.weight)
        pref_len = n_ins * c_len
        if n_ins > 0:
            h_pref = torch.cat((tok_emb[:, :pref_len].view(bsz, n_ins, c_len, -1), plan_emb), dim=2).reshape(bsz, n_ins * (c_len + r_len), -1)
            h = torch.cat((h_pref, tok_emb[:, pref_len:]), dim=1) if pref_len < seq_len else h_pref
        else:
            h = tok_emb

        e_inter = None
        if e_mem is not None and n_ins > 0:
            ez = torch.zeros((bsz, n_ins, r_len, e_mem.size(-1)), device=ids_dev.device, dtype=dtype)
            ep = torch.cat((e_mem[:, :pref_len].view(bsz, n_ins, c_len, -1), ez), dim=2).reshape(bsz, n_ins * (c_len + r_len), -1)
            e_inter = torch.cat((ep, e_mem[:, pref_len:]), dim=1) if pref_len < seq_len else ep
        elif e_mem is not None:
            e_inter = e_mem

        # 构造 <P> 标记、标签交织与明文软距离衰减掩码
        t_out = h.size(1)
        is_plan = torch.zeros(t_out, device=ids_dev.device, dtype=torch.bool)
        for m in range(n_ins):
            is_plan[m * (c_len + r_len) + c_len : (m + 1) * (c_len + r_len)] = True

        pos = torch.arange(t_out, device=ids_dev.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        causal = pos[:, None] >= pos[None, :]
        decay = (-cfg.text_decay_slope * dist) * (~is_plan).float().unsqueeze(0)
        attn_mask = decay.masked_fill(~causal, float("-inf")).unsqueeze(0).unsqueeze(0).to(dtype=dtype)

        captured = {}
        for li, blk in enumerate(self.layers):
            want_a = capture_layers is not None and li in capture_layers
            h, amap = blk(h, attn_mask, return_attn=want_a)
            if want_a and amap is not None:
                captured[li] = amap
            if e_inter is not None and li in self.engram_map:
                h = self.engram_injs[self.engram_map[li]](h, e_inter, is_plan)

        logits = self.lm_head(self.norm(h))
        ce_loss = torch.zeros((), device=ids_dev.device)
        total_loss = None
        if labels is not None:
            if n_ins > 0:
                ign = torch.full((bsz, n_ins, r_len), -100, device=ids_dev.device, dtype=labels.dtype)
                lp = torch.cat((labels[:, :pref_len].view(bsz, n_ins, c_len), ign), dim=2).reshape(bsz, n_ins * (c_len + r_len))
                lbl_full = torch.cat((lp, labels[:, pref_len:]), dim=1) if pref_len < seq_len else lp
            else:
                lbl_full = labels
            ce_loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), lbl_full[:, 1:].reshape(-1), ignore_index=-100)
            total_loss = ce_loss + cfg.diff_weight * diff_loss + cfg.diag_ce_weight * diag_ce + cfg.rec_weight * rec_loss

        return {
            "loss": total_loss, "ce": ce_loss.detach(), "diff": diff_loss.detach(),
            "dCE": diag_ce.detach(), "dT1": diag_t1.detach(), "rec": rec_loss.detach(),
            "pCos": p_cos.detach(), "pDiv": p_div.detach(), "attn": captured,
        }


# =============================================================================
# 5. 数据加载与多层注意力可视化
# =============================================================================

def load_byte_corpus(path: str, seq_len: int) -> torch.Tensor:
    if path and Path(path).is_file():
        p = Path(path)
        if p.suffix == ".jsonl":
            chunks = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    txt = "\n".join(obj[k] for k in ("instruction", "input", "output", "text", "content") if isinstance(obj.get(k), str))
                    if txt:
                        chunks.append(txt.encode("utf-8") + bytes([258]))
            raw = b"".join(chunks)
        else:
            raw = p.read_bytes()
    else:
        # 无外部语料时生成结构化合成段落供一键冒烟测试
        seed_txt = (
            "Focus is the next step after attention. "
            "By separating current-frame token decoding from multi-scale temporal forecasting, "
            "the transformer spontaneously organizes its attention layers into a clear pipeline.\n"
            "专注是注意力的下一步。通过将当前帧离散解码与多尺度时序扩散腹稿解耦，"
            "注意力层能够自发演化出清晰的层级分工与长程规划能力。\n"
        ) * 400
        raw = seed_txt.encode("utf-8")
    arr = torch.tensor(list(raw), dtype=torch.long)
    n_seq = max(1, len(arr) // seq_len)
    if len(arr) < seq_len:
        arr = arr.repeat((seq_len // len(arr)) + 2)
        n_seq = 1
    return arr[: n_seq * seq_len].view(n_seq, seq_len)


def save_multilayer_plot(attn_dict: dict[int, torch.Tensor], out_png: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安装 matplotlib，跳过热力图绘制。")
        return
    layers = sorted(attn_dict.keys())
    fig, axes = plt.subplots(1, len(layers), figsize=(4.5 * len(layers), 4.2), constrained_layout=True)
    if len(layers) == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=12, fontweight="bold")
    for ax, li in zip(axes, layers):
        a = attn_dict[li][0]
        im = ax.imshow(torch.log10(a.clamp_min(1e-5)).numpy(), cmap="magma", vmin=-5.0, vmax=0.0, aspect="auto")
        ax.set_title(f"Layer {li:02d}")
        ax.set_xlabel("Key (Text + <P>)")
        ax.set_ylabel("Query")
    fig.colorbar(im, ax=axes, shrink=0.85)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"多层注意力热力图已保存: {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Tiny Focus (VLM-LLM + Optional CPU-Engram) 极简复现脚本")
    ap.add_argument("--text_path", type=str, default="", help="任意 .txt 或 .jsonl 语料路径（留空则用内置语料冒烟）")
    ap.add_argument("--steps", type=int, default=400, help="训练步数")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--use_engram", type=int, default=0, choices=[0, 1])
    ap.add_argument("--out_png", type=str, default="logs/tiny_focus_attn.png")
    args = ap.parse_args()

    torch.manual_seed(42)
    dev_str = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(dev_str)

    cfg = TinyFocusConfig(max_seq_len=args.seq_len, use_engram=bool(args.use_engram))
    model = TinyFocusLM(cfg).to_device_keep_engram_cpu(device)

    gpu_p = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("engram_table."))
    cpu_p = sum(p.numel() for p in model.engram_table.parameters()) if model.engram_table is not None else 0
    print(f"=== TinyFocus 启动 | device={device} | GPU={gpu_p/1e6:.2f}M + CPU-Engram={cpu_p/1e6:.2f}M ===")

    seqs = load_byte_corpus(args.text_path, args.seq_len)
    n_val = max(2, min(16, len(seqs) // 10))
    val_seqs = seqs[:n_val]
    train_seqs = seqs[n_val:] if len(seqs) > n_val else seqs
    print(f"语料就绪: train={len(train_seqs):,} 序列, val={len(val_seqs):,} 序列 (seq_len={args.seq_len})")

    opt_gpu = torch.optim.AdamW(
        [p for n, p in model.named_parameters() if not n.startswith("engram_table.")],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01,
    )
    opt_cpu = torch.optim.SparseAdam(list(model.engram_table.parameters()), lr=2e-3) if model.engram_table is not None else None

    t0 = time.time()
    model.train()
    for st in range(1, args.steps + 1):
        idx = torch.randint(0, len(train_seqs), (args.bs,))
        x_cpu = train_seqs[idx]
        x_dev = x_cpu.to(device)

        opt_gpu.zero_grad(set_to_none=True)
        if opt_cpu is not None:
            opt_cpu.zero_grad(set_to_none=True)

        out = model(x_dev, ids_cpu=x_cpu, labels=x_dev)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(
            [p for n, p in model.named_parameters() if not n.startswith("engram_table.")], 1.5
        )
        opt_gpu.step()
        if opt_cpu is not None:
            opt_cpu.step()

        if st % max(1, args.steps // 10) == 0 or st == 1 or st == args.steps:
            ce = float(out["ce"].item())
            print(
                f"  [step {st:04d}/{args.steps}] ce={ce:.4f} ppl={math.exp(min(ce, 20)):.1f} "
                f"dT1={float(out['dT1'].item())*100:4.1f}% diff={float(out['diff'].item()):.4f} "
                f"rec={float(out['rec'].item()):.3f} pCD={float(out['pCos'].item()):+.2f}/{float(out['pDiv'].item()):+.2f} "
                f"sc={model.plan_scale.item():.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # 验证集 <P> 消融 + 多层注意力热力图
    model.eval()
    vx_cpu = val_seqs[: min(len(val_seqs), args.bs)]
    vx_dev = vx_cpu.to(device)
    with torch.no_grad():
        r_real = model(vx_dev, ids_cpu=vx_cpu, labels=vx_dev, capture_layers={0, 2, 5, 7})
        r_shuf = model(vx_dev, ids_cpu=vx_cpu, labels=vx_dev, shuffle_plan=True)
        r_zero = model(vx_dev, ids_cpu=vx_cpu, labels=vx_dev, zero_plan=True)
    print(
        f"\n[Val 消融] 真实 <P> CE={float(r_real['ce'].item()):.4f} | "
        f"Shuf-P CE={float(r_shuf['ce'].item()):.4f} | Zero-P CE={float(r_zero['ce'].item()):.4f}"
    )
    if args.out_png and r_real["attn"]:
        save_multilayer_plot(
            r_real["attn"],
            Path(args.out_png),
            f"TinyFocus (steps={args.steps}, engram={args.use_engram}) Attention Panorama (log10)",
        )


if __name__ == "__main__":
    main()
