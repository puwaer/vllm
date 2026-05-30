# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Susono model.

Susono extends the Qwen3-Next backbone (hybrid full + GatedDeltaNet attention
+ MoE with shared expert) with two extra components:

  - Engram: deterministic N-gram hash memory injected at selected layers.
  - mHC (MHC-Lite): manifold-constrained hyper-connections that maintain
    multiple parallel residual streams across layers.
"""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import SharedFusedMoE
from vllm.model_executor.layers.layernorm import (
    GemmaRMSNorm as SusonoRMSNorm,
)
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn_linear_attn import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as SusonoMLP
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.susono import SusonoConfig

from .interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsLoRA,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)

KVCache = tuple[torch.Tensor, torch.Tensor]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers: derive per-sequence boundaries from the flat `positions` tensor.
# ──────────────────────────────────────────────────────────────────────────────


def _derive_seq_boundaries(
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive per-token sequence boundaries from a flat positions tensor.

    Returns:
        seq_ids:     [T] 0-indexed sequence ID of each token
        seq_end_idx: [T] exclusive end index (in the flat batch) of the
                     sequence containing each token
    """
    T = positions.shape[0]
    device = positions.device
    dtype = positions.dtype
    if T == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty

    prev_positions = torch.cat(
        [torch.full((1,), -1, dtype=dtype, device=device), positions[:-1]]
    )
    is_new_seq = positions != prev_positions + 1
    seq_ids = is_new_seq.cumsum(0) - 1  # [T], long

    # For each token compute the inclusive max index within its sequence.
    arange_T = torch.arange(T, device=device, dtype=torch.long)
    # Reverse cummax over arange masked by seq id boundaries:
    # seq_end_per_token = next token where is_new_seq is True, minus 1; or T-1.
    next_new_seq_idx = torch.cat(
        [is_new_seq[1:], torch.ones(1, dtype=torch.bool, device=device)]
    )  # mark final boundary
    seq_end_inclusive = arange_T.masked_fill(~next_new_seq_idx, T)
    seq_end_inclusive = seq_end_inclusive.flip(0).cummin(0).values.flip(0)
    seq_end_inclusive = seq_end_inclusive.clamp(max=T - 1)
    seq_end_idx = seq_end_inclusive + 1  # exclusive
    return seq_ids.to(torch.long), seq_end_idx.to(torch.long)


# ──────────────────────────────────────────────────────────────────────────────
# Engram: N-gram hash conditional memory.
# ──────────────────────────────────────────────────────────────────────────────


class SusonoCompressedTokenizer(nn.Module):
    """Maps raw token IDs to a compressed vocabulary via a precomputed
    integer lookup table. The mapping buffer is loaded from the checkpoint.
    """

    def __init__(self, base_vocab_size: int, seed: int = 0) -> None:
        super().__init__()
        self.base_vocab_size = base_vocab_size
        # Default identity; overwritten by load_weights from the checkpoint.
        self.register_buffer(
            "mapping",
            torch.arange(base_vocab_size, dtype=torch.long),
            persistent=True,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.mapping[token_ids]


class SusonoNgramHashMapping(nn.Module):
    """Deterministic N-gram XOR-mix hashing.

    Multipliers and offsets are derived deterministically from
    (engram_seed, layer_id) and registered as non-persistent buffers, so
    they are NOT loaded from the checkpoint (the HF reference does the
    same: they are buffers seeded by layer_id).
    """

    def __init__(self, config, layer_id: int) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_head_per_ngram = config.engram_n_head_per_ngram

        # Per-order prime modulus (one prime per N-gram order >= 2)
        self.primes: list[int] = [
            config.engram_n_embed_per_ngram
            for _ in range(2, self.max_ngram_size + 1)
        ]
        self.vocab_sizes: list[int] = [p * self.n_head_per_ngram for p in self.primes]
        offsets = [0]
        for vs in self.vocab_sizes[:-1]:
            offsets.append(offsets[-1] + vs)
        self.register_buffer(
            "offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=False,
        )

        multipliers = self._build_multipliers(config, layer_id)
        self.register_buffer("multipliers", multipliers, persistent=False)

    @staticmethod
    def _build_multipliers(config, layer_id: int) -> torch.Tensor:
        num_orders = config.engram_max_ngram_size - 1
        shape = (
            num_orders,
            config.engram_n_head_per_ngram,
            config.engram_max_ngram_size,
        )
        # NOTE: vLLM initializes the model under a `torch.device("cuda")`
        # default-device context, so tensor-creation ops default to CUDA.
        # The seeded RNG generator below is a CPU generator, so we must force
        # CPU creation to avoid a generator/output device mismatch. The
        # `multipliers` buffer is moved to the compute device in forward()
        # via `.to(device)`, so keeping it on CPU here is fine.
        gen = torch.Generator()
        gen.manual_seed(config.engram_seed * 10007 + layer_id * 1009)
        mults = torch.randint(
            1, 2**31, shape, generator=gen, dtype=torch.long, device="cpu"
        )
        mults = mults * 2 + 1  # ensure odd
        return mults

    def forward(
        self,
        compressed_ids: torch.Tensor,  # [T] flat
        seq_end_idx: torch.Tensor,     # [T] exclusive end index per token
    ) -> torch.Tensor:
        """Returns hash indices [T, total_heads]."""
        T = compressed_ids.shape[0]
        device = compressed_ids.device
        arange_T = torch.arange(T, device=device, dtype=torch.long)

        all_indices = []
        for order_idx, k in enumerate(range(2, self.max_ngram_size + 1)):
            prime = self.primes[order_idx]
            offset = self.offsets[order_idx]

            # Build [T, k] shifted indices clamped at each sequence's end.
            ngrams_per_shift = []
            for j in range(k):
                shifted_idx = torch.minimum(arange_T + j, seq_end_idx - 1)
                ngrams_per_shift.append(compressed_ids[shifted_idx])
            ngrams = torch.stack(ngrams_per_shift, dim=-1)  # [T, k]

            # XOR-mix hash
            mults = self.multipliers[order_idx, :, :k].to(device)  # [n_head, k]
            # [T, 1, k] * [1, n_head, k] → [T, n_head, k]
            products = ngrams.unsqueeze(1) * mults.unsqueeze(0)
            hash_val = products[..., 0]
            for pos in range(1, k):
                hash_val = hash_val ^ products[..., pos]

            head_offset = offset + torch.arange(
                self.n_head_per_ngram, device=device, dtype=torch.long
            ) * prime
            indices = (hash_val % prime) + head_offset  # [T, n_head]
            all_indices.append(indices)

        return torch.cat(all_indices, dim=-1)  # [T, total_heads]


class SusonoMultiHeadEmbedding(nn.Module):
    """Flat embedding table covering all N-gram orders and hash heads."""

    def __init__(self, total_rows: int, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.table = nn.Embedding(total_rows, embed_dim)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """indices: [T, total_heads] → [T, total_heads, embed_dim]"""
        return self.table(indices)


class SusonoShortConv(nn.Module):
    """Per-sequence causal 1-D depthwise convolution.

    Operates on a flat [T, C] tensor with sequence boundaries provided via
    a cumulative-sum-style `query_start_loc` (cu_seqlens) tensor of shape
    [num_seqs + 1].
    """

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=channels,  # depthwise
        )

    def forward(
        self,
        x: torch.Tensor,                # [T, C]
        query_start_loc: torch.Tensor,  # [num_seqs + 1]
    ) -> torch.Tensor:
        """Apply per-sequence causal conv and return [T, C]."""
        T, C = x.shape
        ks = self.kernel_size
        out = torch.empty_like(x)
        num_seqs = query_start_loc.shape[0] - 1
        starts = query_start_loc[:-1]
        ends = query_start_loc[1:]
        for s in range(num_seqs):
            start = int(starts[s].item())
            end = int(ends[s].item())
            if end <= start:
                continue
            seg = x[start:end].transpose(0, 1).unsqueeze(0)  # [1, C, S]
            conv_out = self.conv(seg)  # [1, C, S + ks - 1]
            if ks > 1:
                conv_out = conv_out[..., : -(ks - 1)]  # causal trim
            out[start:end] = conv_out.squeeze(0).transpose(0, 1)
        return out


class SusonoEngramModule(nn.Module):
    """Engram conditional N-gram memory injected at selected layers.

    vLLM flat-layout port of the transformers SusonoEngramModule. Operates
    on [num_tokens, D] hidden states with sequence boundaries derived from
    the positions tensor.
    """

    def __init__(self, config, layer_id: int) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        hidden_size = config.hidden_size

        self.tokenizer = SusonoCompressedTokenizer(
            config.engram_base_vocab_size, config.engram_seed
        )
        self.ngram_hash = SusonoNgramHashMapping(config, layer_id)

        total_rows = sum(self.ngram_hash.vocab_sizes)
        self.multi_head_emb = SusonoMultiHeadEmbedding(
            total_rows, config.engram_embed_dim
        )

        num_total_heads = (
            (config.engram_max_ngram_size - 1) * config.engram_n_head_per_ngram
        )
        self.short_conv = SusonoShortConv(
            channels=config.engram_embed_dim, kernel_size=4
        )

        self.head_proj = nn.Linear(
            num_total_heads * config.engram_embed_dim,
            config.engram_embed_dim,
            bias=False,
        )
        self.gate_proj = nn.Linear(
            hidden_size, config.engram_embed_dim, bias=False
        )
        self.out_proj = nn.Linear(
            config.engram_embed_dim, hidden_size, bias=False
        )

    def forward(
        self,
        input_ids: torch.Tensor,       # [T] flat token ids
        hidden_states: torch.Tensor,   # [T, D]
        positions: torch.Tensor,       # [T] flat positions
    ) -> torch.Tensor:
        """Returns the memory increment to add to hidden_states. [T, D]"""
        T, _ = hidden_states.shape
        if T == 0:
            return hidden_states.new_zeros(hidden_states.shape)

        # Derive per-token sequence boundaries from `positions`.
        _, seq_end_idx = _derive_seq_boundaries(positions)

        # Build cu_seqlens for per-sequence ops.
        # Sequence starts where seq_end_idx changes at index 0 or differs from prev.
        device = input_ids.device
        seq_end_unique, seq_lens_inv = torch.unique_consecutive(
            seq_end_idx, return_inverse=True
        )
        # seq_end_unique are exclusive ends, all distinct in order
        cu_seqlens = torch.cat(
            [torch.zeros(1, dtype=torch.long, device=device), seq_end_unique]
        )

        compressed = self.tokenizer(input_ids)            # [T]
        indices = self.ngram_hash(compressed, seq_end_idx)  # [T, total_heads]
        emb = self.multi_head_emb(indices)                # [T, total_heads, D_e]
        emb = self.head_proj(emb.reshape(T, -1))          # [T, D_e]
        emb = self.short_conv(emb, cu_seqlens)            # [T, D_e]

        gate = torch.sigmoid(self.gate_proj(hidden_states))  # [T, D_e]
        emb = gate * emb
        return self.out_proj(emb)                         # [T, D]


# ──────────────────────────────────────────────────────────────────────────────
# mHC-Lite: Manifold-Constrained Hyper-Connections (vLLM flat-layout port).
# X tensor convention: [n, T, D] where n = num_streams, T = num_tokens.
# ──────────────────────────────────────────────────────────────────────────────


_susono_perm_mats_cache: dict = {}


def _get_susono_perm_mats(n: int, device: torch.device) -> torch.Tensor:
    """Return all n! permutation matrices [n!, n, n], cached per (n, device)."""
    import itertools

    key = (n, str(device))
    if key not in _susono_perm_mats_cache:
        perms = list(itertools.permutations(range(n)))
        idx = torch.tensor(perms, dtype=torch.long)
        eye = torch.eye(n, dtype=torch.float32)
        _susono_perm_mats_cache[key] = eye[idx].to(device)  # [n!, n, n]
    return _susono_perm_mats_cache[key]


class _SusonoPlainRMSNorm(nn.Module):
    """Pure-torch (1+weight) RMSNorm, identical to HF SusonoRMSNorm.

    Used for the mHC stream norm whose dim is n*hidden_size (uniquely large,
    e.g. 8192). Avoids the fused GemmaRMSNorm CustomOp CUDA kernel, which may
    dispatch/behave differently at this non-standard size under the model's
    custom_ops=['all'] config.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        x = x * (1.0 + self.weight.to(torch.float32))
        return x.to(orig_dtype)


class SusonoMHC(nn.Module):
    """MHC-Lite manifold-constrained hyper-connections."""

    def __init__(
        self,
        hidden_size: int,
        num_streams: int,
        layer_index: int = 0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        import math

        self.hidden_size = hidden_size
        self.num_streams = num_streams
        n = num_streams
        num_perms = math.factorial(n)
        self.num_perms = num_perms

        init_idx = layer_index % n

        # Concatenated-streams RMSNorm: input dim n*D.
        # NOTE: must use SusonoRMSNorm (GemmaRMSNorm, output*(1+weight)) to match
        # the HF mHC norm. Plain nn.RMSNorm (output*weight) would zero the signal
        # since the checkpoint norm weights are trained around 0.
        self.norm = _SusonoPlainRMSNorm(hidden_size * n, eps=rms_norm_eps)

        # Width-connection static parameters: first n are H_pre gates,
        # next n! are softmax logits over permutations for H_res.
        init_alpha_pre = torch.ones(n) * -1.0
        init_alpha_pre[init_idx] = 1.0
        init_alpha_res = torch.ones(num_perms) * -8.0
        init_alpha_res[0] = 0.0  # identity permutation
        self.static_alpha = nn.Parameter(torch.cat([init_alpha_pre, init_alpha_res]))

        # Dynamic (input-dependent) widths: [n*D] → [n + n!]
        self.dynamic_alpha_fn = nn.Parameter(
            torch.zeros(hidden_size * n, n + num_perms)
        )
        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-2)
        self.residual_scale = nn.Parameter(torch.ones(1) * 1e-2)

        # Depth-connection (beta / H_post) static + dynamic
        init_beta = torch.ones(n) * -1.0
        init_beta[init_idx] = 1.0
        self.static_beta = nn.Parameter(init_beta)
        self.dynamic_beta_fn = nn.Parameter(torch.zeros(hidden_size * n, n))
        # checkpoint key is `h_post_scale` (transformers SusonoMHC naming).
        self.h_post_scale = nn.Parameter(torch.ones(1) * 1e-2)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, "callable"]:
        """X: [n, T, D] → (branch_input [T, D], add_residual closure).

        The closure `add_residual(x_out: [T, D]) → X_new: [n, T, D]` is
        invoked after the standard decoder layer produces its output.
        """
        n = self.num_streams
        T, D = X.shape[1], X.shape[2]
        device = X.device
        dtype = X.dtype

        # Concatenate streams along feature dim for normalisation: [T, n*D]
        X_perm = X.permute(1, 0, 2).reshape(T, n * D)
        normed = self.norm(X_perm)

        # Dynamic widths: [T, n + n!]. Apply the pre/res scales SEPARATELY to
        # match the HF SusonoMHC. (The previous combined-`widths` trick scaled the
        # static residual logits by residual_scale/pre_branch_scale, which only
        # equals HF when pre_branch_scale == residual_scale.)
        wc = normed.to(self.dynamic_alpha_fn.dtype) @ self.dynamic_alpha_fn
        static = self.static_alpha.to(wc.dtype)
        # H_pre: per-stream sigmoid gates
        alpha_pre = torch.sigmoid(
            self.pre_branch_scale * wc[:, :n] + static[:n]
        )  # [T, n]
        # H_res: softmax over n! permutation weights
        res_coeff = torch.softmax(
            self.residual_scale * wc[:, n:] + static[n:], dim=-1
        )  # [T, n!]

        # H_res: convex combination over n! permutation matrices → [T, n, n]
        P = _get_susono_perm_mats(n, device).to(res_coeff.dtype)  # [n!, n, n]
        H_res = torch.einsum("tp,pij->tij", res_coeff, P)

        # branch_input: Σ_s alpha_pre[s] * X[s] → [T, D]
        alpha_pre_d = alpha_pre.to(dtype)
        branch_input = (alpha_pre_d.t().unsqueeze(-1) * X).sum(dim=0)

        # Residual contribution from streams: H_res @ X → [T, n, D]
        # X: [n, T, D] → permute to [T, n, D]
        X_tnd = X.permute(1, 0, 2)
        residual_streams = torch.einsum("tij,tjd->tid", H_res.to(dtype), X_tnd)

        # Depth-connection beta closure
        dyn_beta = normed.to(self.dynamic_beta_fn.dtype) @ self.dynamic_beta_fn
        beta = (
            dyn_beta * self.h_post_scale
            + self.static_beta.to(dyn_beta.dtype).unsqueeze(0)
        )
        beta = 2.0 * torch.sigmoid(beta)  # [T, n]
        beta_d = beta.to(dtype)

        def add_residual(x_out: torch.Tensor) -> torch.Tensor:
            # beta_d: [T, n], x_out: [T, D] → contribution [n, T, D]
            contrib = beta_d.t().unsqueeze(-1) * x_out.unsqueeze(0)
            # residual_streams: [T, n, D] → [n, T, D]
            return contrib + residual_streams.permute(1, 0, 2)

        return branch_input, add_residual


class SusonoSparseMoeBlock(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config

        self.tp_size = get_tensor_model_parallel_world_size()

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        # Load balancing settings.
        vllm_config = get_current_vllm_config()
        eplb_config = vllm_config.parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )

        # Susono's shared-expert gate has a bias (checkpoint:
        # mlp.shared_expert_gate.bias, init from moe_shared_expert_gate_bias_init).
        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=True,
            quant_config=None,
            prefix=f"{prefix}.shared_expert_gate",
        )

        if config.shared_expert_intermediate_size > 0:
            self.shared_expert = SusonoMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                prefix=f"{prefix}.shared_expert",
            )
        else:
            self.shared_expert = None

        self.experts = SharedFusedMoE(
            shared_experts=self.shared_expert,
            gate=self.gate,
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.is_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        if self.experts.is_internal_router:
            # In this case, the gate/router runs inside the FusedMoE class
            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states
            )
        else:
            # router_logits: (num_tokens, n_experts)
            router_logits, _ = self.gate(hidden_states)
            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

        if self.shared_expert is not None:
            final_hidden_states = final_hidden_states[0] + final_hidden_states[1]

        if self.is_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]
        elif self.tp_size > 1:
            final_hidden_states = (
                self.experts.maybe_all_reduce_tensor_model_parallel(
                    final_hidden_states
                )
            )

        return final_hidden_states.view(orig_shape)


class SusonoAttention(nn.Module):
    def __init__(
        self,
        config: SusonoConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim or (self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        self.attn_output_gate = getattr(
            config,
            "attention_output_gate",
            getattr(config, "attn_output_gate", True),
        )

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=getattr(config, "qkv_bias", False),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            dual_chunk_attention_config=self.dual_chunk_attention_config,
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            **{
                "layer_idx": extract_layer_index(prefix),
                "dual_chunk_attention_config": self.dual_chunk_attention_config,
            }
            if self.dual_chunk_attention_config
            else {},
        )

        self.q_norm = SusonoRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = SusonoRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
    ):
        qkv, _ = self.qkv_proj(hidden_states)

        if self.attn_output_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(*orig_shape, -1)
            gate = gate.reshape(*orig_shape, -1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
            -1, self.num_heads * self.head_dim
        )
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
            -1, self.num_kv_heads * self.head_dim
        )

        q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)

        if self.attn_output_gate:
            gate = torch.sigmoid(gate)
            attn_output = attn_output * gate

        output[:], _ = self.o_proj(attn_output)


class SusonoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()

        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)

        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=True,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = SusonoAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        mlp_only_layers = (
            [] if not hasattr(config, "mlp_only_layers") else config.mlp_only_layers
        )
        if (self.layer_idx not in mlp_only_layers) and (
            config.num_experts > 0
            and (self.layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = SusonoSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = SusonoMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        self.input_layernorm = SusonoRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = SusonoRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )
            self.ffn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor = None,
        **kwargs: object,
    ):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        self_attention_output = torch.empty_like(hidden_states)
        if self.layer_type == "linear_attention":
            self.linear_attn(
                hidden_states=hidden_states,
                output=self_attention_output,
            )
        elif self.layer_type == "full_attention":
            self.self_attn(
                hidden_states=hidden_states,
                output=self_attention_output,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")
        hidden_states = self_attention_output

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype) + 1
                )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype) + 1
                )

        return hidden_states, residual


@support_torch_compile
class SusonoModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config: SusonoConfig = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config

        eplb_config = parallel_config.eplb_config
        self.num_redundant_experts = eplb_config.num_redundant_experts

        self.config = config

        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        def get_layer(prefix: str):
            return SusonoDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        # Engram modules at selected layers.
        self.engram_active = (
            bool(getattr(config, "use_engram", False))
            and bool(getattr(config, "engram_layer_ids", []))
        )
        if self.engram_active:
            self._engram_layer_map = {
                layer_idx: i
                for i, layer_idx in enumerate(config.engram_layer_ids)
            }
            self.engram_modules = nn.ModuleList(
                [SusonoEngramModule(config, layer_id)
                 for layer_id in config.engram_layer_ids]
            )

        # mHC-Lite per-layer modules and final aggregation projection.
        self.use_mhc = bool(getattr(config, "use_mhc", False))
        if self.use_mhc:
            self.mhc_modules = nn.ModuleList(
                [SusonoMHC(
                    config.hidden_size,
                    config.mhc_num_streams,
                    layer_index=i,
                    rms_norm_eps=config.rms_norm_eps,
                ) for i in range(config.num_hidden_layers)]
            )
            self.stream_proj = nn.Linear(
                config.hidden_size * config.mhc_num_streams,
                config.hidden_size,
                bias=False,
            )

        if get_pp_group().is_last_rank:
            self.norm = SusonoRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        engram_active = self.engram_active and (input_ids is not None)

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)

        if self.use_mhc:
            # MHC path: maintain n parallel residual streams across layers.
            # X shape: [n, T, D]. Initialise all streams from the embeddings.
            base = hidden_states if residual is None else hidden_states + residual
            X = base.unsqueeze(0).expand(
                self.config.mhc_num_streams, -1, -1
            ).contiguous()

            for layer_idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            ):
                x_in, add_residual = self.mhc_modules[layer_idx](X)

                if engram_active and layer_idx in self._engram_layer_map:
                    engram_idx = self._engram_layer_map[layer_idx]
                    x_in = x_in + self.engram_modules[engram_idx](
                        input_ids, x_in, positions
                    )

                hidden_out, residual_out = layer(
                    positions=positions,
                    hidden_states=x_in,
                    residual=None,
                )
                # Materialise the complete layer output (fuse deferred residual).
                x_out = hidden_out + residual_out
                X = add_residual(x_out)

                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, x_out, None
                )

            if not get_pp_group().is_last_rank:
                # In PP mode without MHC final aggregation; fall back to passing
                # the aggregated hidden_state as residual=None.
                X_flat = X.permute(1, 0, 2).reshape(
                    X.shape[1], X.shape[0] * X.shape[2]
                )
                hidden_states = self.stream_proj(X_flat)
                return IntermediateTensors(
                    {"hidden_states": hidden_states,
                     "residual": torch.zeros_like(hidden_states)}
                )

            # Final aggregation: [n, T, D] → [T, n*D] → stream_proj → [T, D]
            n_s, T, D = X.shape
            X_flat = X.permute(1, 0, 2).reshape(T, n_s * D)
            hidden_states = self.stream_proj(X_flat)
            hidden_states = self.norm(hidden_states)
            if aux_hidden_states:
                return hidden_states, aux_hidden_states
            return hidden_states

        # Non-MHC standard path
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            if engram_active and layer_idx in self._engram_layer_map:
                engram_idx = self._engram_layer_map[layer_idx]
                if residual is None:
                    hidden_states = hidden_states + self.engram_modules[engram_idx](
                        input_ids, hidden_states, positions
                    )
                else:
                    residual = residual + self.engram_modules[engram_idx](
                        input_ids, hidden_states + residual, positions
                    )

            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return SharedFusedMoE.make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=getattr(self.config, "num_experts", 0),
            num_redundant_experts=self.num_redundant_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        # Include persistent buffers (e.g. Engram tokenizer.mapping) so that
        # they can be loaded from the checkpoint via default_weight_loader.
        for buf_name, buf in self.named_buffers():
            if buf_name not in params_dict:
                params_dict[buf_name] = buf
        loaded_params: set[str] = set()
        expert_params_mapping = self.get_expert_mapping()

        # Susono buffers/parameters that should bypass the qkv/gate_up
        # packing heuristics in stacked_params_mapping.
        susono_extra_substrings = (
            "engram_modules",
            "mhc_modules",
            "stream_proj",
        )

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            if name.startswith("mtp."):
                continue

            # NOTE: ngram_hash.multipliers / .offsets ARE saved in the checkpoint
            # (HF registers them as persistent buffers and loads them). They must
            # be loaded here — regenerating from the seed can diverge from the
            # trained values across torch versions, corrupting the Engram hash.

            # Remapping the name of FP8 kv-scale.
            if name.endswith("scale"):
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue

            # Susono stores MoE experts as stacked, gate-up-fused 3D tensors:
            #   experts.gate_up_proj : [E, 2*I, H]  (rows [:I]=gate->w1, [I:]=up->w3)
            #   experts.down_proj    : [E, H, I]     (-> w2)
            # vLLM FusedMoE expects per-expert w13_weight / w2_weight, so load
            # each expert/shard explicitly (the qwen-style per-expert ckpt
            # mapping does not match this fused/stacked layout).
            if ".mlp.experts.gate_up_proj" in name or ".mlp.experts.down_proj" in name:
                is_gate_up = name.endswith("gate_up_proj")
                if is_gate_up:
                    param_name = name.replace(
                        "experts.gate_up_proj", "experts.w13_weight"
                    )
                else:
                    param_name = name.replace(
                        "experts.down_proj", "experts.w2_weight"
                    )
                if is_pp_missing_parameter(param_name, self):
                    continue
                param = params_dict[param_name]
                weight_loader = param.weight_loader
                num_local_experts = loaded_weight.shape[0]
                if is_gate_up:
                    half = loaded_weight.shape[1] // 2
                    for eid in range(num_local_experts):
                        weight_loader(
                            param, loaded_weight[eid][:half], param_name,
                            shard_id="w1", expert_id=eid,
                        )
                        weight_loader(
                            param, loaded_weight[eid][half:], param_name,
                            shard_id="w3", expert_id=eid,
                        )
                else:
                    for eid in range(num_local_experts):
                        weight_loader(
                            param, loaded_weight[eid], param_name,
                            shard_id="w2", expert_id=eid,
                        )
                loaded_params.add(param_name)
                continue

            is_susono_extra = any(s in name for s in susono_extra_substrings)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue

                if "mlp.experts" in name:
                    continue

                # Engram / mHC submodules have their own gate_proj / etc. that
                # MUST NOT be packed into qkv_proj / gate_up_proj.
                if is_susono_extra:
                    continue

                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Skip layers on other devices.
                if is_pp_missing_parameter(name, self):
                    continue
                # name = apply_attn_prefix(name, params_dict)
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    # Skip layers on other devices.
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias") or name.endswith("_bias")
                    ) and name not in params_dict:
                        continue
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        logger.warning_once(
                            f"Parameter {name} not found in params_dict, skip loading"
                        )
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class SusonoMixtureOfExperts(MixtureOfExperts):
    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer.mlp, SusonoSparseMoeBlock):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def set_moe_parameters(self):
        self.expert_weights = []

        self.moe_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, SusonoDecoderLayer) and isinstance(
                layer.mlp, SusonoSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_moe is None:
            raise RuntimeError("No Susono layer found in the model.layers.")

        # Set MoE hyperparameters
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts


class SusonoForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsPP,
    SusonoMixtureOfExperts,
    IsHybrid,
):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkvz"],
        "in_proj_ba": ["in_proj_ba"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config

        scheduler_config = vllm_config.scheduler_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Susono currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = SusonoModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters
        self.set_moe_parameters()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["mtp."],
        )
        return loader.load_weights(weights)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
