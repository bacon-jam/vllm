# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
    CompressedTensorsHeterogeneousLinearMethod,
    CompressedTensorsLinearMethod,
    _HeterogeneousLinearShard,
    _replace_literal,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.model_executor.parameter import PackedvLLMParameter


@pytest.fixture(autouse=True)
def _vllm_context():
    cfg = VllmConfig()
    with set_current_vllm_config(cfg):
        if not torch.distributed.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29592")
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method="env://",
                backend="gloo",
            )
            initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
            )
        yield


def _pack_sym_group(
    w: torch.Tensor, bits: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    w_g = w.reshape(rows, cols // group_size, group_size)
    scales = w_g.abs().amax(dim=-1).clamp(min=1e-5) / float(qmax)
    q = torch.clamp(torch.round(w_g / scales.unsqueeze(-1)), qmin, qmax)
    packed = pack_to_int32(q.to(torch.int8).reshape(rows, cols), bits, packed_dim=1)
    shape = torch.tensor([rows, cols], dtype=torch.int64)
    return packed, scales.to(w.dtype), shape


def _wgroup(bits: int, gs: int = 64) -> dict:
    return {
        "num_bits": bits,
        "type": "int",
        "symmetric": True,
        "strategy": "group",
        "group_size": gs,
        "dynamic": False,
    }


def _make_ct_config(
    groups: dict,
    ignore: list[str] | None = None,
    packed_map: dict | None = None,
) -> CompressedTensorsConfig:
    cfg = {
        "config_groups": groups,
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": ignore or [],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    qc = CompressedTensorsConfig.from_config(cfg)
    qc.packed_modules_mapping = packed_map or {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    return qc


def test_replace_literal_leading_dot_segment_rules():
    mapper = WeightsMapper(
        orig_to_new_substr={
            ".self_attn.gate_proj": ".self_attn.output_gate_proj",
            ".mlp.fc1.": ".mlp.c_fc.",
        },
        orig_to_new_prefix={"model.language_model.": "model."},
    )
    qc = _make_ct_config(
        {
            "g1": {
                "targets": [
                    r"re:.*self_attn\.gate_proj$",
                    r"re:^self_attn\.gate_proj$",
                    r"re:.*(self_attn\.gate_proj|mlp\.fc1\.weight)$",
                    r"re:.*foo_self_attn\.gate_proj$",
                ],
                "weights": _wgroup(2),
                "input_activations": None,
                "output_activations": None,
            }
        }
    )
    qc.apply_vllm_mapper(mapper.get_rename_mapper())
    keys = set(qc.target_scheme_map.keys())
    assert r"re:.*self_attn\.output_gate_proj$" in keys
    assert r"re:^self_attn\.output_gate_proj$" in keys
    assert r"re:.*(self_attn\.output_gate_proj|mlp\.c_fc\.weight)$" in keys
    assert r"re:.*foo_self_attn\.gate_proj$" in keys
    assert (
        _replace_literal(r"re:.*self_attn\.gate_proj$", ".self_attn.gate_proj", None)
        is None
    )


def test_specificity_precedence_exact_before_regex_and_linear():
    qc = _make_ct_config(
        {
            "broad": {
                "targets": ["Linear", r"re:.*layers\.0\..*"],
                "weights": _wgroup(2),
                "input_activations": None,
                "output_activations": None,
            },
            "exact": {
                "targets": ["model.layers.0.self_attn.k_proj"],
                "weights": _wgroup(8),
                "input_activations": None,
                "output_activations": None,
            },
        }
    )
    qkv = QKVParallelLinear(
        64,
        32,
        2,
        1,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=qc,
        prefix="model.layers.0.self_attn.qkv_proj",
    )
    assert isinstance(qkv.quant_method, CompressedTensorsHeterogeneousLinearMethod)
    assert qkv.quant_method.shard_schemes[0].num_bits == 2
    assert qkv.quant_method.shard_schemes[1].num_bits == 8
    assert qkv.quant_method.shard_schemes[2].num_bits == 2


def test_homogeneous_preserves_standard_method():
    qc = _make_ct_config(
        {
            "qkv": {
                "targets": [r"re:.*self_attn\.(q_proj|k_proj|v_proj)$"],
                "weights": _wgroup(4),
                "input_activations": None,
                "output_activations": None,
            }
        }
    )
    qkv = QKVParallelLinear(
        64,
        32,
        2,
        1,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=qc,
        prefix="model.layers.0.self_attn.qkv_proj",
    )
    assert isinstance(qkv.quant_method, CompressedTensorsLinearMethod)


def test_heterogeneous_qkv_numerical_parity_and_missing_shard_detection():
    torch.manual_seed(0)
    hidden, head_dim, nq, nkv = 64, 32, 2, 1
    qc = _make_ct_config(
        {
            "q_w3": {
                "targets": [r"re:.*self_attn\.q_proj$"],
                "weights": _wgroup(3),
                "input_activations": None,
                "output_activations": None,
            },
            "kv_w8": {
                "targets": [r"re:.*self_attn\.(k_proj|v_proj)$"],
                "weights": _wgroup(8),
                "input_activations": None,
                "output_activations": None,
            },
        }
    )

    class _Attn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv_proj = QKVParallelLinear(
                hidden,
                head_dim,
                nq,
                nkv,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=qc,
                prefix="model.layers.0.self_attn.qkv_proj",
            )

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _Attn()

    mdl = _Model().cuda()
    qkv = mdl.self_attn.qkv_proj
    assert isinstance(qkv.quant_method, CompressedTensorsHeterogeneousLinearMethod)

    wq = torch.randn(nq * head_dim, hidden, dtype=torch.bfloat16)
    wk = torch.randn(nkv * head_dim, hidden, dtype=torch.bfloat16)
    wv = torch.randn(nkv * head_dim, hidden, dtype=torch.bfloat16)

    weights = []
    for name, w, bits in [("q_proj", wq, 3), ("k_proj", wk, 8), ("v_proj", wv, 8)]:
        p, s, sh = _pack_sym_group(w, bits, 64)
        weights.extend(
            [
                (f"self_attn.{name}.weight_packed", p),
                (f"self_attn.{name}.weight_scale", s),
                (f"self_attn.{name}.weight_shape", sh),
            ]
        )

    mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }
    )
    AutoWeightsLoader(mdl).load_weights(weights, mapper=mapper)
    assert qkv.pop_missing_shards() == []
    qkv.quant_method.process_weights_after_loading(qkv)

    x = torch.randn(3, hidden, dtype=torch.bfloat16, device="cuda")
    y_het, _ = qkv(x)

    ref_outs = []
    for w, bits in [(wq, 3), (wk, 8), (wv, 8)]:
        r_qc = _make_ct_config(
            {
                "g": {
                    "targets": ["Linear"],
                    "weights": _wgroup(bits),
                    "input_activations": None,
                    "output_activations": None,
                }
            }
        )
        ref = MergedColumnParallelLinear(
            hidden,
            [w.shape[0]],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=r_qc,
            prefix="proj",
        ).cuda()
        p, s, sh = _pack_sym_group(w, bits, 64)
        for pname, ten in [
            ("weight_packed", p),
            ("weight_scale", s),
            ("weight_shape", sh),
        ]:
            ten.shard_id = 0
            getattr(ref, pname).weight_loader(getattr(ref, pname), ten, 0)
        ref.quant_method.process_weights_after_loading(ref)
        y_ref, _ = ref(x)
        ref_outs.append(y_ref)
    assert torch.allclose(y_het, torch.cat(ref_outs, dim=-1), atol=1e-4, rtol=1e-4)

    mdl2 = _Model().cuda()
    partial = [w for w in weights if not w[0].startswith("self_attn.v_proj.")]
    AutoWeightsLoader(mdl2).load_weights(partial, mapper=mapper)
    missing = mdl2.self_attn.qkv_proj.pop_missing_shards()
    assert any(m.endswith(".v") for m in missing)


def test_heterogeneous_merged_with_ignored_bf16_bias_padding_and_named_params():
    torch.manual_seed(1)
    hidden = 64
    qc = _make_ct_config(
        {
            "gate_w3": {
                "targets": [r"re:.*mlp\.gate_proj$"],
                "weights": _wgroup(3),
                "input_activations": None,
                "output_activations": None,
            }
        },
        ignore=[r"re:.*mlp\.up_proj$"],
    )
    mlp = MergedColumnParallelLinear(
        hidden,
        [64, 64],
        bias=True,
        padding_size=32,
        params_dtype=torch.bfloat16,
        quant_config=qc,
        prefix="model.layers.0.mlp.gate_up_proj",
    ).cuda()
    assert isinstance(mlp.quant_method, CompressedTensorsHeterogeneousLinearMethod)
    assert mlp.quant_method.shard_schemes[0].num_bits == 3
    assert mlp.quant_method.shard_schemes[1] is None

    params = dict(mlp.named_parameters(remove_duplicate=False))
    w_gate = torch.randn(64, hidden, dtype=torch.bfloat16)
    w_up = torch.randn(64, hidden, dtype=torch.bfloat16)
    b_gate = torch.randn(64, dtype=torch.bfloat16)
    b_up = torch.randn(64, dtype=torch.bfloat16)

    p, s, sh = _pack_sym_group(w_gate, 3, 64)
    params["weight_packed"].weight_loader(params["weight_packed"], p, 0)
    params["weight_scale"].weight_loader(params["weight_scale"], s, 0)
    params["weight_shape"].weight_loader(params["weight_shape"], sh, 0)
    params["weight"].weight_loader(params["weight"], w_up, 1)
    params["bias"].weight_loader(params["bias"], b_gate, 0)
    params["bias"].weight_loader(params["bias"], b_up, 1)

    mlp.quant_method.process_weights_after_loading(mlp)
    x = torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda")
    y, _ = mlp(x)
    assert y.shape == (2, 160)

    ref_up = ColumnParallelLinear(
        hidden, 64, bias=False, params_dtype=torch.bfloat16, prefix="ref_up"
    ).cuda()
    ref_up.weight.weight_loader(ref_up.weight, w_up)
    ref_up.quant_method.process_weights_after_loading(ref_up)
    y_up_expected, _ = ref_up(x)
    y_up_expected = y_up_expected + b_up.cuda()
    assert torch.allclose(y[:, 64:128], y_up_expected, atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        y[:, 128:], torch.zeros(2, 32, dtype=torch.bfloat16, device="cuda"), atol=1e-5
    )


def test_heterogeneous_shard_tp_rank_slicing():
    shard = _HeterogeneousLinearShard(
        shard_id="k",
        shard_idx=1,
        input_size_per_partition=64,
        output_size_per_partition=32,
        params_dtype=torch.bfloat16,
        shard_tp_rank=1,
        shard_tp_size=2,
    )
    param = PackedvLLMParameter(
        input_dim=1,
        output_dim=0,
        weight_loader=shard.weight_loader,
        packed_factor=4,
        packed_dim=1,
        data=torch.empty(32, 16, dtype=torch.int32),
    )
    full_w = torch.randn(64, 64, dtype=torch.bfloat16)
    packed_full, _, _ = _pack_sym_group(full_w, 8, 64)
    shard.weight_loader(param, packed_full)
    assert torch.equal(param.data, packed_full[32:64])
