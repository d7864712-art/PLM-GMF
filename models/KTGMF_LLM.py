"""

KTGMF_LLM: 在 KT-GMF 之上增加一条 "textual prompt based LLM 支路"，并通过
【Cross-Attention】把 LLM 侧表征与 KTGMF 原生表征融合，得到最终的
student / question 节点表征。

设计要点（与导师需求逐条对应）
---------------------------------------------------------------------------
1) LLM 输入 = 固定模板 + 槽位填充，描述 "目标 student / question 节点在预测时间
   之前近 N 次交互窗口"。模板与语料见 tools/build_llm_descriptors.py。
2) LLM 输出与 compute_src_dst_node_temporal_embeddings() 返回的
   src_node_embeddings / dst_node_embeddings 同形状：(B, 64)。
   实现路径：冻结 BERT token 隐状态 → 白化/PCA 降到 d → Cross-Attention 汇聚。
3) 融合 = Cross-Attention（Q 取 KTGMF 原生表征，K/V 取 LLM token 序列）
   + **标量门控残差** alpha，alpha 初始化为 0。
   alpha=0 时输出与父类 **逐位等价**，严格保证不劣于基线。
4) 占位符（无历史）与越界实体由 mask 屏蔽 → 该样本自动退化为纯 KTGMF 通路。

稀疏缓存格式（关键：避免 (nodes, buckets, L, d) 稠密张量爆内存）
---------------------------------------------------------------------------
junyi 上稠密张量会是 44428 x 118 x 128 x 64 x 2B ≈ 41 GB，不可行。
因此采用 "prompt 表 + 索引"：

    llm_prompt_emb.npy     (P, L, d)      int8 + llm_scale.npy
    llm_prompt_mask.npy    (P, L)         bool
    llm_student_index.npy  (E,)           int32   -1 表示无描述符  ← v2 逐交互（推荐）
    llm_question_index.npy (E,)           int32
    llm_meta.json          {bucket_edges, num_edges, d, max_len, ckpt, ...}

E = num_edges = ml_*.csv 中 idx 的最大值 + 1，与训练脚本传入的 edge_ids 一一对应，
故 `table[edge_ids]` 可直接取到「严格早于该交互」的描述符，无桶内前向穿越。

兼容旧版 2 维索引 (V, num_buckets)：读到 2 维缓存时仍按 table[node_id, bucket_id]
查表，仅作回退。

本文件只做查表，**训练与推理阶段完全不加载 BERT**。

用法
---------------------------------------------------------------------------
    from models.KTGMF_LLM import KTGMF_LLM        # 已改为下划线命名，可直接 import

    model = KTGMF_LLM(node_raw_features=..., edge_raw_features=...,
                      num_neighbors=50, device='cuda:0',
                      llm_cache_dir='./data/llm_cache/assist17',
                      fusion_mode='cross_attn')

命令行训练见 run_KTGMF_LLM.py（配置 + subprocess 调用 train_KTGMF_LLM.py）。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.KTGMF import KTGMF

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 融合算子
# ---------------------------------------------------------------------------
class CrossAttentionFusion(nn.Module):
    """把一路 token 序列 (B, L, d_model) cross-attention 汇聚进 query (B, d_model)。

    Q 来自 KTGMF 原生节点表征；K/V 来自冻结 LLM 的 token 隐状态（已白化降维）。
    输入输出同形状，故可直接替换 src/dst 节点表征。

    注意：这里【不做 LayerNorm / 不加常数项】。因为门控 g 初始化为 0 时，
    输出必须与父类逐位一致，任何额外归一化都会破坏这一点。
    """

    def __init__(self, d_model: int = 64, num_heads: int = 4, attn_dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 num_heads({num_heads}) 整除")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = self.d_head ** -0.5

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, query: torch.Tensor, kv: torch.Tensor, kv_mask: torch.Tensor,
                return_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, _ = kv.shape
        H, Dh = self.num_heads, self.d_head

        q = self.q_proj(query).view(B, 1, H, Dh).transpose(1, 2)      # (B, H, 1, Dh)
        k = self.k_proj(kv).view(B, L, H, Dh).transpose(1, 2)         # (B, H, L, Dh)
        v = self.v_proj(kv).view(B, L, H, Dh).transpose(1, 2)         # (B, H, L, Dh)

        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale    # (B, H, 1, L)

        # 无有效 token 时整行 -inf 会产生 NaN：先保证至少 1 个位置可见，
        # 再把最终输出整体置零。
        any_valid = kv_mask.any(dim=1)                                 # (B,)
        safe_mask = kv_mask.clone()
        safe_mask[~any_valid, 0] = True
        logits = logits.masked_fill(~safe_mask[:, None, None, :], -1e4)

        attn = F.softmax(logits, dim=-1)                               # (B, H, 1, L)
        attn = self.attn_dropout(attn)
        ctx = torch.matmul(attn, v)                                    # (B, H, 1, Dh)
        ctx = ctx.transpose(1, 2).reshape(B, 1, self.d_model)
        out = self.out_proj(ctx).squeeze(1)                            # (B, d_model)

        out = out * any_valid.to(out.dtype).unsqueeze(-1)              # 无描述符 → 0
        return (out, attn.detach()) if return_attn else (out, None)


class GatedFusion(nn.Module):
    """单向量门控融合（RQ5 消融用，对应方案 B）。

    K/V 只有 1 个向量时，token 级 cross-attention 会退化为门控，故单独实现。
    """

    def __init__(self, d_model: int = 64, gate_init_bias: float = -4.0):
        super().__init__()
        self.gate = nn.Linear(2 * d_model, d_model)
        self.bias = nn.Parameter(torch.full((d_model,), float(gate_init_bias)))

    def forward(self, query, kv, kv_mask, return_attn: bool = False):
        pooled = kv.mean(dim=1)                                        # (B, d_model)
        g = torch.sigmoid(self.gate(torch.cat([query, pooled], dim=-1)) + self.bias)
        out = g * pooled
        out = out * kv_mask.any(dim=1).to(out.dtype).unsqueeze(-1)
        return out, None


# ---------------------------------------------------------------------------
# 2. 主模型
# ---------------------------------------------------------------------------
class KTGMF_LLM(KTGMF):
    """KT-GMF + 冻结 LLM 文本支路（Cross-Attention 融合）。"""

    def __init__(
        self,
        node_raw_features: np.ndarray,
        edge_raw_features: np.ndarray,
        time_dim: int = 16,
        num_neighbors: int = 50,
        ablation: str = '-1',
        dropout: float = 0.5,
        device: str = 'cuda:0',
        # ---- 以下为新增 ----
        llm_cache_dir: Optional[str] = None,
        llm_dim: int = 64,
        llm_heads: int = 4,
        llm_attn_dropout: float = 0.0,
        llm_alpha_init: float = 0.0,
        fusion_mode: str = 'cross_attn',      # 'cross_attn' | 'gated' | 'none'
        llm_share_fusion: bool = False,       # True = student/question 共用参数
        llm_gate_hidden: int = 64,            # 逐样本门控的隐层宽度
    ) -> None:
        super().__init__(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            time_dim=time_dim,
            num_neighbors=num_neighbors,
            ablation=ablation,
            dropout=dropout,
            device=device,
        )

        self.llm_dim = int(llm_dim)
        self.num_nodes = int(node_raw_features.shape[0])
        self.node_dim = int(self.node_dim)
        self.fusion_mode = str(fusion_mode)
        self.llm_share_fusion = bool(llm_share_fusion)
        self.device = device

        # ---- 稀疏缓存占位（persistent=False，避免 pickle 膨胀）----
        self.has_llm_cache = False
        self.register_buffer('_prompt_emb', torch.zeros(0, 0, self.node_dim), persistent=False)
        self.register_buffer('_prompt_mask', torch.zeros(0, 0, dtype=torch.bool), persistent=False)
        self.register_buffer('_idx_s', torch.zeros(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer('_idx_q', torch.zeros(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer('_bucket_edges', torch.zeros(0, dtype=torch.float64), persistent=False)
        self._llm_meta: Dict = {}
        self._index_kind: Optional[str] = None
        self._llm_scale: float = 1.0
        self._emb_is_int: bool = False

        # ---- 融合模块 ----
        if self.fusion_mode == 'none':
            self.llm_s_fusion = None
            self.llm_q_fusion = None
        else:
            cls = CrossAttentionFusion if self.fusion_mode == 'cross_attn' else GatedFusion
            kw = dict(d_model=self.node_dim)
            if cls is CrossAttentionFusion:
                kw.update(num_heads=llm_heads, attn_dropout=llm_attn_dropout)
            self.llm_s_fusion = cls(**kw)
            self.llm_q_fusion = self.llm_s_fusion if self.llm_share_fusion else cls(**kw)

        # ---- 标量门控 gamma：初始为 0 ⇒ h = h_KT + 0·delta ≡ 父类输出（逐位等价）----
        # 单参数、梯度路径干净（∂L/∂gamma = Σ<grad_out, delta>），最容易优化。
        # 若想更灵活，可把 fusion_mode 换成 'gated' 或后续加逐样本门控。
        self.llm_alpha_s = nn.Parameter(torch.tensor(float(llm_alpha_init)))
        self.llm_alpha_q = nn.Parameter(torch.tensor(float(llm_alpha_init)))
        self.register_buffer('_alpha_init', torch.tensor(float(llm_alpha_init)), persistent=False)

        if llm_cache_dir:
            self.load_llm_cache(llm_cache_dir)

        logger.info("[KTGMF_LLM] fusion=%s, d=%d, alpha_init=%.3g, cache=%s",
                    self.fusion_mode, self.node_dim, llm_alpha_init, bool(self.has_llm_cache))

    # ------------------------------------------------------------------
    # 缓存加载
    # ------------------------------------------------------------------
    def load_llm_cache(self, cache_dir: str) -> None:
        """加载 "prompt 表 + 索引" 形式的稀疏缓存（由 tools/encode_llm_prompts.py 生成）。"""
        need = ['llm_prompt_emb.npy', 'llm_prompt_mask.npy',
                'llm_student_index.npy', 'llm_question_index.npy', 'llm_meta.json']
        for fn in need:
            p = os.path.join(cache_dir, fn)
            if not os.path.exists(p):
                raise FileNotFoundError(f"[KTGMF_LLM] 缺少缓存文件: {p}")

        emb = np.load(os.path.join(cache_dir, 'llm_prompt_emb.npy'))
        msk = np.load(os.path.join(cache_dir, 'llm_prompt_mask.npy'))
        idx_s = np.load(os.path.join(cache_dir, 'llm_student_index.npy'))
        idx_q = np.load(os.path.join(cache_dir, 'llm_question_index.npy'))
        with open(os.path.join(cache_dir, 'llm_meta.json'), 'r', encoding='utf-8') as f:
            meta = json.load(f)

        # ---- 量化缓存：**保持整型存储**，取用时才反量化 ----
        # assist17 上 prompt 表 (1531439,16,64)：fp32 = 6.27 GB，int8 只要 1.57 GB。
        # 若在加载时就反量化成 fp32，单卡显存会被这张表吃掉，故延迟到 gather 之后。
        scale_path = os.path.join(cache_dir, 'llm_scale.npy')
        self._llm_scale = 1.0
        self._emb_is_int = False
        if emb.dtype in (np.int8, np.int16):
            if not os.path.exists(scale_path):
                raise FileNotFoundError(
                    f"[KTGMF_LLM] 缓存为 {emb.dtype} 但缺少 llm_scale.npy，无法反量化。")
            self._llm_scale = float(np.load(scale_path).reshape(-1)[0])
            self._emb_is_int = True
            logger.info("[KTGMF_LLM] 量化缓存 dtype=%s scale=%.6g（保持整型，gather 后才反量化）",
                        emb.dtype, self._llm_scale)

        if emb.ndim != 3:
            raise ValueError(f"[KTGMF_LLM] llm_prompt_emb 需为 3 维 (P,L,d)，实得 {emb.shape}")
        if emb.shape[-1] != self.node_dim:
            raise ValueError(
                f"[KTGMF_LLM] 缓存末维 {emb.shape[-1]} != node_dim {self.node_dim}。"
                f" 请让 --pca_dim 与模型 node_dim 一致，或修改本模型 node_dim。")
        for name, arr in [('student_index', idx_s), ('question_index', idx_q)]:
            if arr.ndim not in (1, 2):
                raise ValueError(
                    f"[KTGMF_LLM] {name} 需为 1 维(逐交互) 或 2 维(实体,桶)，实得 {arr.ndim} 维")
        if idx_s.shape != idx_q.shape:
            raise ValueError(f"[KTGMF_LLM] 两路索引形状不一致: {idx_s.shape} vs {idx_q.shape}")
        if idx_s.ndim == 1:
            self._index_kind = 'per_interaction'
            if idx_s.shape[0] < 2:
                raise ValueError(f"[KTGMF_LLM] {name} 一维索引长度 {idx_s.shape[0]} 过小")
        else:
            self._index_kind = 'per_node_bucket'
            for name, arr in [('student_index', idx_s), ('question_index', idx_q)]:
                if arr.shape[0] < self.num_nodes:
                    raise ValueError(
                        f"[KTGMF_LLM] {name} 第 0 维 {arr.shape[0]} < num_nodes {self.num_nodes}。"
                        f" 请按 node_raw_features 行数（学生+题目统一编号）重新生成。")

        self.register_buffer('_prompt_emb', torch.from_numpy(emb), persistent=False)
        self.register_buffer('_prompt_mask', torch.from_numpy(msk.astype(bool)), persistent=False)
        self.register_buffer('_idx_s', torch.from_numpy(idx_s.astype(np.int64)), persistent=False)
        self.register_buffer('_idx_q', torch.from_numpy(idx_q.astype(np.int64)), persistent=False)
        self.register_buffer('_bucket_edges',
                             torch.tensor(meta['bucket_edges'], dtype=torch.float64),
                             persistent=False)
        self._llm_meta = meta
        self.has_llm_cache = True
        logger.info("[KTGMF_LLM] 缓存已加载: prompts=%s, L=%d, index=%s%s, ckpt=%s",
                    tuple(emb.shape), emb.shape[1], self._index_kind, tuple(idx_s.shape),
                    meta.get('ckpt', 'n/a'))

    # ------------------------------------------------------------------
    # 桶号
    # ------------------------------------------------------------------
    def _bucket_ids_from_time(self, node_interact_times: np.ndarray) -> torch.Tensor:
        edges = self._bucket_edges
        dev = self._prompt_emb.device
        if edges.numel() < 2:
            return torch.zeros(len(node_interact_times), dtype=torch.long, device=dev)
        t = torch.as_tensor(node_interact_times, dtype=torch.float64, device=edges.device)
        idx = torch.searchsorted(edges, t, right=True) - 1
        idx = idx.clamp(min=0, max=edges.numel() - 2)
        return idx.to(torch.long).to(dev)

    # ------------------------------------------------------------------
    # 单侧融合
    # ------------------------------------------------------------------
    def fuse_side(self, h_kt: torch.Tensor, node_ids: np.ndarray, bucket_ids: torch.Tensor,
                  edge_ids: Optional[np.ndarray],
                  fusion: Optional[nn.Module], alpha: torch.Tensor,
                  is_student: bool, return_attn: bool = False):
        """把 LLM token 序列汇聚进 h_kt，并用标量门控 alpha 做残差。

        索引表支持两种布局：
          * **1 维（推荐，逐交互）** `table[edge_id] -> prompt 行号`：
            每条交互拿到「严格早于它自己」的描述符，前缀语义完整、无桶内穿越。
          * 2 维（旧版，逐 (实体, 周桶)）：table[node_id, bucket]。
            仅在读到旧缓存时作为兼容路径。
        """
        if self.fusion_mode == 'none' or not self.has_llm_cache or fusion is None:
            return h_kt, None

        table = self._idx_s if is_student else self._idx_q
        dev = self._prompt_emb.device
        N = int(table.shape[0])

        if table.dim() == 1:
            if edge_ids is None:
                return h_kt, None
            eids = torch.as_tensor(edge_ids, dtype=torch.long, device=dev)
            e_ok = (eids >= 0) & (eids < N)
            pidx = table[eids.clamp(min=0, max=max(N - 1, 0))]       # (B,) -1 = 无描述符
            has = (pidx >= 0) & e_ok                                 # (B,)
        else:
            V, Bk = int(table.shape[0]), int(table.shape[1])
            ids = torch.as_tensor(node_ids, dtype=torch.long, device=dev)
            id_ok = (ids >= 0) & (ids < V)
            ids_c = ids.clamp(min=0, max=max(V - 1, 0))
            bk_c = bucket_ids.clamp(min=0, max=max(Bk - 1, 0))
            pidx = table[ids_c, bk_c]                                # (B,)
            has = (pidx >= 0) & id_ok

        pidx_c = pidx.clamp(min=0, max=max(self._prompt_emb.shape[0] - 1, 0))

        kv = self._prompt_emb[pidx_c]                                # (B, L, d)
        if self._emb_is_int:
            kv = kv.to(torch.float32) * self._llm_scale              # 只对 gather 到的行反量化
        else:
            kv = kv.to(torch.float32)
        kv_mask = self._prompt_mask[pidx_c] & has.unsqueeze(-1)      # (B, L)

        delta, attn = fusion(h_kt, kv, kv_mask, return_attn=return_attn)
        # delta 已在 fusion 内部对无描述符样本置 0，这里再做一次保险
        delta = torch.where(has.unsqueeze(-1), delta, torch.zeros_like(delta))
        return h_kt + alpha * delta, attn

    # ------------------------------------------------------------------
    # 覆写接口
    # ------------------------------------------------------------------
    def compute_src_dst_node_temporal_embeddings(
        self,
        src_node_ids: np.ndarray,
        edge_ids: np.ndarray,
        node_interact_times: np.ndarray,
        dst_node_ids: np.ndarray,
        bucket_ids: Optional[np.ndarray] = None,
        return_attn: bool = False,
    ):
        """与父类签名兼容（新增可选 bucket_ids）。返回与父类完全相同的两个 (B,64)。

        设计说明：为了让本文件可以 **不修改 train_link_classification.py** 就直接使用，
        bucket_ids 默认为 None，此时由 node_interact_times 推导周桶号。
        """
        h_s, h_q = super().compute_src_dst_node_temporal_embeddings(
            src_node_ids=src_node_ids,
            edge_ids=edge_ids,
            node_interact_times=node_interact_times,
            dst_node_ids=dst_node_ids,
        )

        if self.fusion_mode == 'none' or not self.has_llm_cache:
            return h_s, h_q

        b = (self._bucket_ids_from_time(node_interact_times) if bucket_ids is None
             else torch.as_tensor(bucket_ids, dtype=torch.long, device=self._prompt_emb.device))

        h_s2, attn_s = self.fuse_side(h_s, src_node_ids, b, edge_ids, self.llm_s_fusion,
                                      self.llm_alpha_s, is_student=True, return_attn=return_attn)
        h_q2, attn_q = self.fuse_side(h_q, dst_node_ids, b, edge_ids, self.llm_q_fusion,
                                      self.llm_alpha_q, is_student=False, return_attn=return_attn)

        return (h_s2, h_q2, attn_s, attn_q) if return_attn else (h_s2, h_q2)

    # ------------------------------------------------------------------
    # 诊断
    # ------------------------------------------------------------------
    @torch.no_grad()
    def llm_branch_stats(self) -> Dict[str, float]:
        """返回门控与缓存统计，便于观测 LLM 支路被使用的程度（论文可作图）。"""
        return {
            'alpha_student': float(self.llm_alpha_s.detach().cpu()),
            'alpha_question': float(self.llm_alpha_q.detach().cpu()),
            'num_prompts': float(self._prompt_emb.shape[0]) if self.has_llm_cache else 0.0,
            'has_llm_cache': float(self.has_llm_cache),
        }

    def extra_repr(self) -> str:
        return f"fusion={self.fusion_mode}, d={self.node_dim}, cache={self.has_llm_cache}"
