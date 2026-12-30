# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in int8 W8A8 for the SDXL U-Net routed through diffusion_transformer_quant.quantize_transformer."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")

from core.inference import diffusion as d  # noqa: E402
from core.inference import diffusion_auto_policy as policy  # noqa: E402
from core.inference import diffusion_speed as speed  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

LOG = logging.getLogger("test_unet_int8")


def _fake_sdxl_unet(dtype = torch.bfloat16) -> torch.nn.Module:
    """Minimal module tree mirroring SDXL U-Net names: block Linears, convs, embeddings, proj_in/out, text K/V."""
    net = torch.nn.Module()
    net.conv_in = torch.nn.Conv2d(4, 320, 3, padding = 1).to(dtype = dtype)
    net.time_embedding = torch.nn.Sequential(
        torch.nn.Linear(320, 1280).to(dtype = dtype),
        torch.nn.Linear(1280, 1280).to(dtype = dtype),
    )
    net.add_embedding = torch.nn.Sequential(
        torch.nn.Linear(2816, 1280).to(dtype = dtype),
    )
    block = torch.nn.Module()
    block.attn1 = torch.nn.Module()
    block.attn1.to_q = torch.nn.Linear(640, 640, bias = False).to(dtype = dtype)
    block.attn1.to_k = torch.nn.Linear(640, 640, bias = False).to(dtype = dtype)
    block.attn1.to_v = torch.nn.Linear(640, 640, bias = False).to(dtype = dtype)
    block.attn2 = torch.nn.Module()
    block.attn2.to_q = torch.nn.Linear(640, 640, bias = False).to(dtype = dtype)
    block.attn2.to_k = torch.nn.Linear(2048, 640, bias = False).to(dtype = dtype)
    block.attn2.to_v = torch.nn.Linear(2048, 640, bias = False).to(dtype = dtype)
    block.ff = torch.nn.Module()
    block.ff.net = torch.nn.ModuleList(
        [
            torch.nn.Linear(640, 5120).to(dtype = dtype),
            torch.nn.Linear(2560, 640).to(dtype = dtype),
        ]
    )
    block.tiny = torch.nn.Linear(128, 640).to(dtype = dtype)
    block.time_emb_proj = torch.nn.Linear(1280, 640).to(dtype = dtype)
    block.lora_A = torch.nn.Linear(640, 640).to(dtype = dtype)

    attn = torch.nn.Module()
    attn.proj_in = torch.nn.Linear(640, 640).to(dtype = dtype)
    attn.proj_out = torch.nn.Linear(640, 640).to(dtype = dtype)
    attn.transformer_blocks = torch.nn.ModuleList([block])

    down = torch.nn.Module()
    down.attentions = torch.nn.ModuleList([attn])
    net.down_blocks = torch.nn.ModuleList([down])
    return net


def _nvidia_target(dtype = torch.bfloat16):
    return types.SimpleNamespace(
        device = "cuda",
        backend = "cuda",
        vendor = "nvidia",
        dtype = dtype,
        torch_device = torch.device("cpu"),
        ordinal = 0,
    )


def test_denoiser_view_and_denoiser_modules_handle_unet():
    unet = _fake_sdxl_unet()
    pipe = types.SimpleNamespace(unet = unet)
    view = tq.DenoiserView(pipe, "unet")
    assert view.is_unet is True
    assert view.transformer is unet
    assert tq.denoiser_modules(pipe) == ()
    assert tq.denoiser_modules(pipe, include_unet = True) == (("unet", unet),)
    assert tq.dense_quant_blocker(pipe) is not None
    assert tq.dense_quant_blocker(pipe, include_unet = True) is None


def test_unet_linear_filter_selects_only_aligned_bf16_transformer_block_linears():
    unet = _fake_sdxl_unet(torch.bfloat16)
    keep = tq.unet_linear_filter("sdxl")
    selected = {name for name, mod in unet.named_modules() if name and keep(mod, name)}
    assert selected == {
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q",
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k",
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v",
        "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q",
        "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0",
        "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.1",
    }
    # fp16 weights are excluded (bf16 required).
    fp16_unet = _fake_sdxl_unet(torch.float16)
    assert [n for n, m in fp16_unet.named_modules() if n and keep(m, n)] == []


def test_sdxl_size_table_and_steady_estimate():
    sdxl = detect_family("stabilityai/stable-diffusion-xl-base-1.0")
    assert policy.family_bf16_components_gb(sdxl) == (5.1, 1.6, 0.2)
    est = policy.estimate_dense_quant(sdxl, "int8")
    assert est is not None
    assert 3_000 <= est.steady_transformer_mib <= 3_300
    assert tq.unet_int8_steady_mib("sdxl", 4_897) == 3_145
    assert tq.unet_int8_steady_mib("sd15", 4_897) is None


def test_unet_quant_refusal_gates(monkeypatch):
    sdxl = detect_family("stabilityai/stable-diffusion-xl-base-1.0")
    other_unet = types.SimpleNamespace(name = "sd15", denoiser_attr = "unet")
    target = _nvidia_target()

    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))

    assert tq.unet_quant_refusal(sdxl, target, "int8", kind = "single_file") is None
    assert tq.unet_quant_refusal(sdxl, target, "int8", kind = "pipeline") is None
    assert "gguf" in (tq.unet_quant_refusal(sdxl, target, "int8", kind = "gguf") or "")
    assert "fp8" in (tq.unet_quant_refusal(sdxl, target, "fp8", kind = "single_file") or "")
    assert "nvfp4" in (tq.unet_quant_refusal(sdxl, target, "nvfp4", kind = "single_file") or "")
    assert "sd15" in (tq.unet_quant_refusal(other_unet, target, "int8", kind = "single_file") or "")
    assert "LoRA" in (tq.unet_quant_refusal(sdxl, target, "int8", kind = "single_file", lora = True) or "")

    # Kill switch
    monkeypatch.setenv(tq.UNET_INT8_ENV, "0")
    assert tq.UNET_INT8_ENV in (tq.unet_quant_refusal(sdxl, target, "int8", kind = "single_file") or "")
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)

    # Pre-Ampere GPU
    monkeypatch.setattr(tq, "_capability", lambda ord_: (7, 5))
    assert "8.0" in (tq.unet_quant_refusal(sdxl, target, "int8", kind = "single_file") or "")
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))

    # ROCm / unsupported device
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: False)
    assert tq.unet_quant_refusal(sdxl, target, "int8", kind = "single_file") is not None


def test_quantize_transformer_handles_unet_view_opt_in_only(monkeypatch):
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))
    monkeypatch.setattr(tq, "_hop_device", lambda dev: torch.device("cpu"))

    unet = _fake_sdxl_unet()
    pipe = types.SimpleNamespace(unet = unet)
    target = _nvidia_target()

    # Auto and non-int8 must NEVER quantize the U-Net.
    assert tq.quantize_transformer(tq.DenoiserView(pipe, "unet"), target, mode = "auto", family = "sdxl") is None
    assert tq.quantize_transformer(tq.DenoiserView(pipe, "unet"), target, mode = "fp8", family = "sdxl") is None
    assert not tq.transformer_is_quantised(unet)

    # Explicit int8 converts only the 6 qualified transformer-block Linears.
    got = tq.quantize_transformer(
        tq.DenoiserView(pipe, "unet"), target, mode = "int8", family = "sdxl", logger = LOG
    )
    assert got == "int8"
    assert getattr(unet, "_unsloth_runtime_quant", None) == "int8"
    assert unet._unsloth_runtime_quant_info["linears"] == 6
    assert tq.transformer_is_quantised(unet)
    # Convs, embeddings, proj_in/out, and cross-attn K/V remain dense bf16.
    assert type(unet.conv_in.weight.data) is torch.Tensor
    assert type(unet.time_embedding[0].weight.data) is torch.Tensor
    attn = unet.down_blocks[0].attentions[0]
    assert type(attn.proj_in.weight.data) is torch.Tensor
    assert type(attn.transformer_blocks[0].attn2.to_k.weight.data) is torch.Tensor
    # Qualified block Linear holds torchao Int8Tensor.
    assert type(attn.transformer_blocks[0].attn1.to_q.weight.data).__name__ == "Int8Tensor"
    # Quantized U-Net reports _quantised_projections so QKV fusion does not widen it.
    assert speed._quantised_projections(pipe) is True


def test_assert_precision_for_target_accepts_sdxl_single_file_int8(monkeypatch):
    sdxl = detect_family("stabilityai/stable-diffusion-xl-base-1.0")
    target = _nvidia_target()
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))
    backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
    # Does not raise for SDXL single_file int8 without LoRA.
    backend._assert_precision_for_target(
        sdxl,
        target,
        model_kind = "single_file",
        pinned = "int8",
        te_mode = None,
        memory_mode = None,
        cpu_offload = False,
    )
    # Refuses fp8 on SDXL.
    with pytest.raises(RuntimeError, match = "transformer_quant='fp8'"):
        backend._assert_precision_for_target(
            sdxl,
            target,
            model_kind = "single_file",
            pinned = "fp8",
            te_mode = None,
            memory_mode = None,
            cpu_offload = False,
        )
    # Refuses explicit offload (low_vram / balanced / cpu_offload) before GPU eviction.
    with pytest.raises(RuntimeError, match = "offload"):
        backend._assert_precision_for_target(
            sdxl,
            target,
            model_kind = "single_file",
            pinned = "int8",
            te_mode = None,
            memory_mode = "low_vram",
            cpu_offload = False,
        )


def test_precision_offers_handles_sdxl_single_file_and_sm80_floor(monkeypatch):
    from core.inference import diffusion_precision_offers as offers

    sdxl = detect_family("stabilityai/stable-diffusion-xl-base-1.0")
    target = _nvidia_target()
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", raising = False)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))

    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = target) is None
    assert offers.transformer_refusal(sdxl, "fp8", model_kind = "single_file", target = target) is not None

    monkeypatch.setattr(tq, "_capability", lambda ord_: (7, 5))
    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = target) is not None

    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))
    monkeypatch.setenv(tq.UNET_INT8_ENV, "0")
    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = target) is not None
    # Kill switch is also honored when target is None (unknown card).
    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = None) is not None
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)

    # Missing torchao refuses both target=None and target!=None without importing torchao.
    monkeypatch.setattr(tq, "torchao_known_unavailable_reason", lambda: "torchao is not installed")
    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = None) is not None
    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = target) is not None
    monkeypatch.setattr(tq, "torchao_known_unavailable_reason", lambda: None)

    # Cached failed int8 probe refuses both offers and backend refusal consistently.
    monkeypatch.setattr(tq, "_precision_card_key", lambda dev, ord_: "fake-sm89")
    monkeypatch.setattr(tq, "_probed_unusable", lambda scheme, card: scheme == "int8" and card == "fake-sm89")
    assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = target) is not None
    backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
    with pytest.raises(RuntimeError, match = "probe"):
        backend._assert_precision_for_target(
            sdxl,
            target,
            model_kind = "single_file",
            pinned = "int8",
            te_mode = None,
            memory_mode = None,
            cpu_offload = False,
        )


def test_torchao_unet_detected_and_blocks_model_offload_and_oom_retry(monkeypatch):
    """P2.1: _pipe_denoisers_hold_torchao detects pipe.unet and blocks model-offload / OOM-retry fallback."""
    from core.inference import diffusion_memory as dm

    class _FakeTorchaoTensor(torch.Tensor):
        pass

    _FakeTorchaoTensor.__module__ = "torchao.dtypes.affine_quantized_tensor"

    class _QuantUnet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            sub = torch.Tensor._make_subclass(_FakeTorchaoTensor, torch.zeros(4, 4))
            self.w = torch.nn.Parameter(sub, requires_grad = False)

    model_offload_called = []

    class _Pipe:
        transformer = None
        unet = _QuantUnet()
        vae = None

        def enable_model_cpu_offload(self, device = None):
            model_offload_called.append(device)

    pipe = _Pipe()
    assert dm._pipe_denoisers_hold_torchao(pipe) is True

    # _retry_group_offload_lower must never attempt to stream a torchao U-Net.
    plan = dm.MemoryPlan(
        requested_mode = "auto",
        offload_policy = dm.OFFLOAD_GROUP,
        vae_tiling = True,
        vae_slicing = False,
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 7_106, 8_188),
        stream_text_encoders = True,
        stream_transformer = False,
        estimates = {},
    )
    assert dm._retry_group_offload_lower(pipe, plan, "cuda:0", None, RuntimeError("CUDA out of memory")) is None

    # Failed encoder streaming beside a torchao U-Net raises cleanly and never calls enable_model_cpu_offload.
    monkeypatch.setattr(dm, "_apply_group_offload", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match = "torchao"):
        dm.apply_memory_plan(pipe, plan, device = "cuda:0")
    assert not model_offload_called


def test_quantize_unet_verifies_converted_weights_on_noop_and_partial(monkeypatch):
    """P2.2: silent no-op quantize_ returns None without marking runtime quant; partial raises."""
    import torchao.quantization as tao_q

    target = _nvidia_target()
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))

    # Case 1: silent no-op quantize_ leaves all weights dense -> returns None, no marker.
    unet_noop = _fake_sdxl_unet()
    monkeypatch.setattr(tao_q, "quantize_", lambda mod, cfg: None)
    res = tq.quantize_transformer(
        tq.DenoiserView(types.SimpleNamespace(unet = unet_noop), "unet"),
        target,
        mode = "int8",
        family = "sdxl",
    )
    assert res is None
    assert getattr(unet_noop, "_unsloth_runtime_quant", None) is None

    # Case 2: partial conversion (only 1 of N target Linears converted) -> raises RuntimeError.
    unet_partial = _fake_sdxl_unet()
    calls = [0]

    class _MarkerTensor(torch.Tensor):
        pass

    def _partial_quantize(mod, cfg):
        calls[0] += 1
        if calls[0] == 1:
            sub = torch.Tensor._make_subclass(_MarkerTensor, mod.weight.data.clone())
            mod.weight = torch.nn.Parameter(sub, requires_grad = False)

    monkeypatch.setattr(tao_q, "quantize_", _partial_quantize)
    with pytest.raises(RuntimeError, match = "converted only 1 of"):
        tq.quantize_transformer(
            tq.DenoiserView(types.SimpleNamespace(unet = unet_partial), "unet"),
            target,
            mode = "int8",
            family = "sdxl",
        )


def test_int8_gemm_live_detects_unet_gemm():
    """PR 2 nit: int8_gemm_live keeps int8_gemm in reported optims when pipe.unet holds _unsloth_int8_gemm."""
    unet_live = torch.nn.Module()
    unet_live._unsloth_int8_gemm = 560
    unet_dead = torch.nn.Module()
    unet_dead._unsloth_int8_gemm = 0
    assert "int8_gemm" in speed.int8_gemm_live(types.SimpleNamespace(unet = unet_live), ["compiled", "int8_gemm"])
    assert "int8_gemm" not in speed.int8_gemm_live(types.SimpleNamespace(unet = unet_dead), ["compiled", "int8_gemm"])


def test_precision_offers_reflect_cached_torchao_import_failure_after_preflight(monkeypatch):
    """Discoverable-but-broken torchao: after preflight caches torchao_quantize_importable() == False,
    subsequent precision offers (with and without target) must also refuse int8 without importing torchao."""
    from core.inference import diffusion_precision as dp
    from core.inference import diffusion_precision_offers as offers

    sdxl = detect_family("stabilityai/stable-diffusion-xl-base-1.0")
    target = _nvidia_target()
    monkeypatch.delenv(tq.UNET_INT8_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", raising = False)
    monkeypatch.setattr(tq, "_TORCHAO_UNAVAILABLE", None)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ord_: (8, 9))

    dp.torchao_quantize_importable.cache_clear()
    monkeypatch.setattr(dp, "_TORCHAO_QUANTIZE_IMPORTABLE_RESULT", None)
    try:
        # Simulate a discoverable torchao package whose quantization import raises during load preflight.
        import utils.torch_warmup as warmup

        monkeypatch.setattr(
            warmup,
            "gate_torchao_import",
            lambda: (_ for _ in ()).throw(ImportError("broken torchao native symbol")),
        )
        backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
        with pytest.raises(RuntimeError, match = "torchao"):
            backend._assert_precision_for_target(
                sdxl,
                target,
                model_kind = "single_file",
                pinned = "int8",
                te_mode = None,
                memory_mode = None,
                cpu_offload = False,
            )
        assert dp.torchao_quantize_importable() is False
        assert tq._TORCHAO_UNAVAILABLE is None
        # Both target!=None and target=None offers now immediately refuse int8.
        assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = target) is not None
        assert offers.transformer_refusal(sdxl, "int8", model_kind = "single_file", target = None) is not None
    finally:
        dp.torchao_quantize_importable.cache_clear()
        dp._TORCHAO_QUANTIZE_IMPORTABLE_RESULT = None
