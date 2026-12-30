# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")

import core.inference.diffusion_comfy_quant as cq  # noqa: E402
from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference import diffusion_lora_quant_merge as qm  # noqa: E402
from core.inference.diffusion_convrot import _install_rotation, quantize_convrot_int8_weight  # noqa: E402

GROUP = 16


@pytest.fixture(autouse = True)
def _roomy_host(monkeypatch):
    # The host's own free RAM can sit below the backup reserve (7 GB CI runners).
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
    # Resident merges need no group offload refresh, which imports diffusers, absent on CPU CI.
    monkeypatch.setattr(lf, "_refresh_group_offload", lambda roots: None)


class _Net(torch.nn.Module):
    def __init__(
        self,
        kind: str,
        out_features = 32,
        in_features = 64,
    ):
        super().__init__()
        torch.manual_seed(0)
        dense = torch.randn(out_features, in_features) * 0.05
        self.dense = dense
        self.proj = torch.nn.ModuleDict(
            {"q": torch.nn.Linear(in_features, out_features, bias = False)}
        )
        layer = self.proj["q"]
        if kind == "int8":
            codes, scale = quantize_convrot_int8_weight(dense, GROUP)
            weight = cq._int8_tensor("proj.q.weight", codes, scale, torch.bfloat16)
            _install_rotation(layer, GROUP)
        elif kind == "fp8":
            scale = dense.abs().amax() / 448.0
            codes = (dense / scale).to(torch.float8_e4m3fn)
            weight = cq._fp8_tensor("proj.q.weight", codes, scale.reshape(()), torch.bfloat16)
        else:
            weight = dense.to(torch.bfloat16)
        layer.weight = torch.nn.Parameter(weight, requires_grad = False)


class _Pipe:
    def __init__(self, net):
        self.transformer = net
        self.unloaded = 0

    @property
    def components(self):
        return {"transformer": self.transformer}

    def unload_lora_weights(self):
        self.unloaded += 1


def _lokr(
    net,
    pipe,
    name = "k",
    rows = None,
):
    torch.manual_seed(1)
    w1, w2 = torch.randn(4, 4) * 0.1, torch.randn(8, 16) * 0.1
    adapter = lf.KronAdapter(net, net.proj["q"], w1, w2, 1.0, rows)
    pipe.__dict__.setdefault(lf.KRON_ATTR, {})[name] = [adapter]
    pipe.__dict__.setdefault(lf.KRON_ONLY_ATTR, set()).add(name)
    return w1, w2


def _weight(net):
    return qm._dequant(
        net.proj["q"], qm._weight_kind(net.proj["q"].weight), qm._group(net.proj["q"]), "cpu"
    )


def _codes(net):
    w = net.proj["q"].weight
    kind = qm._weight_kind(w)
    return {k: t.clone() for k, t in qm._tensors(w, kind).items()}


@pytest.mark.parametrize("kind", ["int8", "fp8", "dense"])
def test_a_lokr_merges_into_the_weight_and_its_layer_is_removed(kind):
    net = _Net(kind)
    pipe = _Pipe(net)
    base = _weight(net)
    w1, w2 = _lokr(net, pipe)
    assert qm.merge(pipe, [net], {"k": 0.7}, "cpu")
    assert isinstance(net.proj["q"], torch.nn.Linear) and not isinstance(
        net.proj["q"], lf.kron_linear_class()
    )
    assert not pipe.__dict__.get(lf.KRON_ATTR) and pipe.unloaded == 1
    want = base + 0.7 * torch.kron(w1, w2)
    assert (_weight(net) - want).norm() / want.norm() < {"int8": 0.02, "fp8": 0.05, "dense": 0.01}[
        kind
    ]


@pytest.mark.parametrize("kind", ["int8", "fp8", "dense"])
def test_weight_zero_restores_the_original_codes_and_a_weight_merges_the_same_twice(kind):
    net = _Net(kind)
    pipe = _Pipe(net)
    original = _codes(net)
    _lokr(net, pipe)
    assert qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    once = _codes(net)
    assert any(not torch.equal(once[k], original[k]) for k in once)
    assert qm.set_weights(pipe, {})
    assert all(torch.equal(_codes(net)[k], original[k]) for k in original)
    assert qm.set_weights(pipe, {"k": 1.0})
    assert all(torch.equal(_codes(net)[k], once[k]) for k in once)


def test_the_merge_keeps_each_layers_tensors_in_place():
    """Compiled code and captured graphs read qdata / scale, so write them in place."""
    net = _Net("int8")
    pipe = _Pipe(net)
    _lokr(net, pipe)
    qdata, scale = net.proj["q"].weight.qdata, net.proj["q"].weight.scale
    ptrs = (qdata.data_ptr(), scale.data_ptr())
    assert qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    assert qm.set_weights(pipe, {"k": 0.3})
    w = net.proj["q"].weight
    assert w.qdata is qdata and w.scale is scale and (qdata.data_ptr(), scale.data_ptr()) == ptrs


def test_a_row_slice_lokr_merges_only_its_rows():
    net = _Net("dense", out_features = 16)
    pipe = _Pipe(net)
    base = _weight(net)
    w1, w2 = _lokr(net, pipe, rows = (16, 32))
    assert qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    want = base + torch.kron(w1, w2)[16:32]
    assert (_weight(net) - want).abs().max() <= want.abs().max() / 128


def test_an_adapter_outside_the_denoisers_keeps_the_adapter_layers():
    net = _Net("int8")
    pipe = _Pipe(net)
    _lokr(net, pipe)
    other = torch.nn.Linear(4, 4)
    assert not qm.merge(pipe, [other], {"k": 1.0}, "cpu")
    assert isinstance(net.proj["q"], lf.kron_linear_class())


def test_an_unsupported_weight_format_keeps_the_adapter_layers():
    net = _Net("dense")
    pipe = _Pipe(net)
    _lokr(net, pipe)
    net.proj["q"].get_base_layer().weight = torch.nn.Parameter(
        torch.zeros(32, 64, dtype = torch.int32), requires_grad = False
    )
    assert not qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    assert isinstance(net.proj["q"], lf.kron_linear_class())


def test_the_kill_switch_keeps_the_adapter_layers(monkeypatch):
    monkeypatch.setenv(qm.MERGE_ENV, "0")
    net = _Net("int8")
    pipe = _Pipe(net)
    _lokr(net, pipe)
    assert not qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    assert not qm.set_weights(pipe, {"k": 1.0})


def test_a_peft_lora_merges_at_its_alpha_scale():
    peft = pytest.importorskip("peft")
    net = _Net("int8")
    base = _weight(net)

    class _PeftPipe(_Pipe):
        def set_adapters(
            self,
            names,
            adapter_weights = None,
        ):
            for m in net.modules():
                if hasattr(m, "set_scale"):
                    for n, w in zip(names, adapter_weights):
                        m.set_scale(n, w)

        def unload_lora_weights(self):
            super().unload_lora_weights()
            from peft.tuners.tuners_utils import BaseTunerLayer
            for parent in list(net.modules()):
                for attr, child in list(parent.named_children()):
                    if isinstance(child, BaseTunerLayer):
                        setattr(parent, attr, child.get_base_layer())

    pipe = _PeftPipe(net)
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 2, lora_alpha = 4, target_modules = ["q"], init_lora_weights = False), net, "l"
    )
    layer = net.proj["q"]
    a, b = layer.lora_A["l"].weight.detach().clone(), layer.lora_B["l"].weight.detach().clone()
    assert qm.merge(pipe, [net], {"l": 0.5}, "cpu")
    assert not hasattr(net.proj["q"], "lora_A")
    want = base + 0.5 * 2.0 * (b @ a)
    assert (_weight(net) - want).norm() / want.norm() < 0.02


def test_a_wrapped_linear_keeps_its_adapter_layers():
    net = _Net("dense")
    pipe = _Pipe(net)
    inner = net.proj["q"]

    class _Wrapper(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        @property
        def weight(self):
            return self.layer.weight.detach().clone()

        def forward(self, x):
            return self.layer(x)

    net.proj["q"] = _Wrapper(inner)
    adapter = lf.KronAdapter(net, net.proj["q"], torch.randn(4, 4), torch.randn(8, 16), 1.0)
    pipe.__dict__[lf.KRON_ATTR] = {"k": [adapter]}
    assert qm.plan(pipe, [net]) is None


def test_no_room_for_the_backups_keeps_the_adapter_layers(monkeypatch):
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1024)
    net = _Net("int8")
    pipe = _Pipe(net)
    _lokr(net, pipe)
    assert not qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    assert isinstance(net.proj["q"], lf.kron_linear_class())


def test_max_speed_never_fuses_qkv_over_merged_weights():
    from core.inference import diffusion_speed as ds

    net = _Net("int8")
    calls = []

    class _FusingPipe(_Pipe):
        def fuse_qkv_projections(self):
            calls.append("pipe")

    net.fuse_qkv_projections = lambda: calls.append("dit")
    pipe = _FusingPipe(net)
    _lokr(net, pipe)
    assert qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    assert ds._fuse_qkv(pipe, None) is False and calls == []


def test_a_failed_backup_allocation_keeps_the_adapter_layers(monkeypatch):
    net = _Net("int8")
    pipe = _Pipe(net)
    original = _codes(net)
    _lokr(net, pipe)
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        if args and args[0] == "cpu" and kwargs.get("copy"):
            raise RuntimeError("DefaultCPUAllocator: not enough memory")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    assert not qm.merge(pipe, [net], {"k": 1.0}, "cpu")
    monkeypatch.undo()
    assert isinstance(net.proj["q"], lf.kron_linear_class()) and pipe.unloaded == 0
    assert all(torch.equal(_codes(net)[k], original[k]) for k in original)
    assert not qm.merged(pipe)


@pytest.mark.parametrize("kind, bias", [("int8", False), ("int8", True), ("fp8", False)])
def test_a_peft_lora_injects_and_runs_on_a_quantized_single_file_weight(kind, bias):
    # peft 0.19 raised a TypeError on the torchao weights of a quantised single file.
    pytest.importorskip("peft")
    pytest.importorskip("diffusers")
    from diffusers.loaders import PeftAdapterMixin

    from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard

    install_peft_torchao_dispatch_guard()

    class _Model(PeftAdapterMixin, _Net):
        pass

    net = _Model(kind)
    weight = net.proj["q"].weight
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    torch.manual_seed(2)
    a, b = torch.randn(2, 64) * 0.1, torch.randn(32, 2) * 0.1
    c = torch.randn(32) * 0.1 if bias else torch.zeros(32)
    net.load_lora_adapter(
        {
            "transformer.proj.q.lora_A.weight": a,
            "transformer.proj.q.lora_B.weight": b,
            **({"transformer.proj.q.lora_B.bias": c} if bias else {}),
        },
        adapter_name = "l",
        prefix = "transformer",
    )
    layer = net.proj["q"]
    assert "l" in layer.lora_A and layer.get_base_layer().weight is weight
    if kind == "fp8":
        return  # torch's CPU _scaled_mm takes per-tensor scales only; the fp8 forward runs on a GPU
    with torch.no_grad():
        got = layer(x).float()
        base_out = layer.get_base_layer()(x).float()
    want = base_out + (x.float() @ a.T.bfloat16().float() @ b.T.bfloat16().float()) + c
    assert (got - want).norm() / want.norm() < 0.02


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_group_offload_can_move_a_quantized_files_weight_under_an_adapter(kind):
    """Block streaming uses torch.utils.swap_tensors, which refuses a weight that has a weakref."""
    net = _Net(kind)
    pipe = _Pipe(net)
    pipe._lora_loadable_modules = ("transformer",)
    weight = net.proj["q"].weight
    lf._remember_requires_grad(pipe)
    torch.utils.swap_tensors(
        weight, torch.nn.Parameter(weight.detach().clone(), requires_grad = False)
    )


def test_conv2d_locon_merges_into_dense_conv_and_restores_exact_weights():
    peft = pytest.importorskip("peft")

    class _UnetWithConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.conv = torch.nn.Conv2d(16, 24, kernel_size = 3, padding = 1, bias = False).to(
                torch.bfloat16
            )

    class _UnetPipe:
        def __init__(self, unet):
            self.unet = unet
            self.text_encoder = torch.nn.ModuleDict(
                {"proj": torch.nn.Linear(16, 16, bias = False).to(torch.bfloat16)}
            )

        @property
        def components(self):
            return {"unet": self.unet, "text_encoder": self.text_encoder}

        def set_adapters(self, names, adapter_weights = None):
            for comp in (self.unet, self.text_encoder):
                for m in comp.modules():
                    if hasattr(m, "set_scale"):
                        for n, w in zip(names, adapter_weights):
                            m.set_scale(n, w)

        def unload_lora_weights(self):
            raise AssertionError("keep_side_adapters=True must not unload text-encoder adapters")

    unet = _UnetWithConv()
    pipe = _UnetPipe(unet)
    orig_conv = unet.conv.weight.detach().clone()
    x = torch.randn(1, 16, 8, 8, dtype = torch.bfloat16)

    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["conv"], init_lora_weights = False),
        unet,
        "s",
    )
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 2, lora_alpha = 4, target_modules = ["proj"], init_lora_weights = False),
        pipe.text_encoder,
        "s",
    )
    # Reference PEFT output at weight 0.75 before merge.
    pipe.set_adapters(["s"], [0.75])
    with torch.no_grad():
        ref_out = unet.conv(x).float()

    assert qm.merge(pipe, [unet], {"s": 0.75}, "cpu", keep_side_adapters = True)
    # U-Net Conv2d PEFT wrapper and peft_config are removed; text-encoder PEFT wrapper stays attached and scaled!
    assert type(unet.conv) is torch.nn.Conv2d
    assert not hasattr(unet, "peft_config")
    assert hasattr(pipe.text_encoder["proj"], "lora_A")
    assert pipe.text_encoder["proj"].scaling["s"] == pytest.approx(0.75 * 2.0)

    with torch.no_grad():
        merged_out = unet.conv(x).float()
    assert (merged_out - ref_out).norm() / ref_out.norm() < 0.01

    # Weight zero restores exact original Conv2d weights and scales text encoder to 0.
    assert qm.set_weights(pipe, {"s": 0.0})
    assert torch.equal(unet.conv.weight.detach(), orig_conv)
    assert pipe.text_encoder["proj"].scaling["s"] == pytest.approx(0.0)

    # In-place replace declines cleanly when side text-encoder adapters are active (requires reload).
    assert not qm.replace(pipe, [unet], {"other": 1.0}, lambda: None)
    assert hasattr(pipe.text_encoder["proj"], "lora_A")

    # Release clears host backups and state.
    qm.release(pipe)
    assert not qm.merged(pipe)


def test_conv2d_refuses_grouped_conv_and_non_1x1_b_factor():
    peft = pytest.importorskip("peft")

    class _Grouped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(16, 16, kernel_size = 3, groups = 2, bias = False).to(
                torch.bfloat16
            )

    net = _Grouped()
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 2, lora_alpha = 2, target_modules = ["conv"], init_lora_weights = False),
        net,
        "g",
    )
    pipe = _Pipe(net)
    assert qm.plan(pipe, [net]) is None

    # Non-1x1 B factor on a groups=1 Conv2d is also refused cleanly.
    class _OddB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = torch.nn.Conv2d(8, 8, kernel_size = 3, bias = False).to(torch.bfloat16)
            self.lora_A = torch.nn.ModuleDict({"a": torch.nn.Conv2d(8, 2, kernel_size = 3, bias = False)})
            self.lora_B = torch.nn.ModuleDict({"a": torch.nn.Conv2d(2, 8, kernel_size = 3, bias = False)})
            self.scaling = {"a": 1.0}
            self.active_adapters = ["a"]
            self.fan_in_fan_out = False

        def get_base_layer(self):
            return self.base_layer

    assert qm._peft_terms(_OddB()) is None


def test_keep_side_adapters_handles_unet_only_and_mixed_under_strict_diffusers_set_adapters():
    """P3.2: real Diffusers set_adapters raises ValueError if any passed adapter name no longer exists."""
    peft = pytest.importorskip("peft")

    class _StrictPipe:
        def __init__(self, unet):
            self.unet = unet
            self.text_encoder = torch.nn.ModuleDict(
                {"proj": torch.nn.Linear(16, 16, bias = False).to(torch.bfloat16)}
            )
            self.set_calls = []

        @property
        def components(self):
            return {"unet": self.unet, "text_encoder": self.text_encoder}

        def _active_names(self):
            found = set()
            for comp in (self.unet, self.text_encoder):
                for m in comp.modules():
                    la = getattr(m, "lora_A", None)
                    if la is not None:
                        found.update(la.keys())
            return found

        def set_adapters(self, names, adapter_weights = None):
            existing = self._active_names()
            missing = [n for n in names if n not in existing]
            if missing:
                raise ValueError(f"Adapter(s) {missing} not found in active components ({existing})")
            self.set_calls.append((list(names), list(adapter_weights)))
            for comp in (self.unet, self.text_encoder):
                for m in comp.modules():
                    if hasattr(m, "set_scale"):
                        for n, w in zip(names, adapter_weights):
                            if n in getattr(m, "lora_A", {}):
                                m.set_scale(n, w)

        def unload_lora_weights(self):
            raise AssertionError("keep_side_adapters=True must not call unload_lora_weights")

    # Case 1: U-Net-only LoRA (no text_encoder layers at all).
    unet_only = torch.nn.Module()
    unet_only.conv = torch.nn.Conv2d(16, 16, kernel_size = 3, padding = 1, bias = False).to(torch.bfloat16)
    orig_only = unet_only.conv.weight.detach().clone()
    pipe1 = _StrictPipe(unet_only)
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["conv"], init_lora_weights = False),
        unet_only,
        "u_only",
    )
    assert qm.merge(pipe1, [unet_only], {"u_only": 0.8}, "cpu", keep_side_adapters = True)
    assert qm.set_weights(pipe1, {"u_only": 0.0})
    assert torch.equal(unet_only.conv.weight.detach(), orig_only)
    assert qm.set_weights(pipe1, {"u_only": 0.5})
    assert not torch.equal(unet_only.conv.weight.detach(), orig_only)

    # Case 2: Mixed multi-adapter set: 'a' targets U-Net only, 'b' targets U-Net + text_encoder.
    unet_mix = torch.nn.Module()
    unet_mix.conv = torch.nn.Conv2d(16, 16, kernel_size = 3, padding = 1, bias = False).to(torch.bfloat16)
    pipe2 = _StrictPipe(unet_mix)
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["conv"], init_lora_weights = False),
        unet_mix,
        "a",
    )
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["conv"], init_lora_weights = False),
        unet_mix,
        "b",
    )
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 2, lora_alpha = 4, target_modules = ["proj"], init_lora_weights = False),
        pipe2.text_encoder,
        "b",
    )
    assert qm.merge(pipe2, [unet_mix], {"a": 0.6, "b": 0.4}, "cpu", keep_side_adapters = True)
    # Post-merge set_adapters call must include ONLY 'b' (not 'a').
    assert pipe2.set_calls[-1] == (["b"], [0.4])
    assert qm.set_weights(pipe2, {"a": 0.2, "b": 0.9})
    assert pipe2.set_calls[-1] == (["b"], [0.9])
    assert qm.set_weights(pipe2, {"a": 0.0, "b": 0.0})
    assert pipe2.set_calls[-1] == (["b"], [0.0])


def test_set_weights_rolls_back_unet_and_side_encoders_on_side_adapter_failure():
    """P3.3: if side text-encoder scaling raises after U-Net remerge, both U-Net and TE roll back cleanly."""
    peft = pytest.importorskip("peft")

    class _FlakyPipe:
        def __init__(self, unet):
            self.unet = unet
            self.text_encoder = torch.nn.ModuleDict(
                {"proj": torch.nn.Linear(16, 16, bias = False).to(torch.bfloat16)}
            )
            self.fail_on_nonzero = False

        @property
        def components(self):
            return {"unet": self.unet, "text_encoder": self.text_encoder}

        def set_adapters(self, names, adapter_weights = None):
            if self.fail_on_nonzero and any(w != 0.0 for w in adapter_weights):
                raise RuntimeError("simulated text-encoder set_adapters failure")
            for comp in (self.unet, self.text_encoder):
                for m in comp.modules():
                    if hasattr(m, "set_scale"):
                        for n, w in zip(names, adapter_weights):
                            if n in getattr(m, "lora_A", {}):
                                m.set_scale(n, w)

        def unload_lora_weights(self):
            raise AssertionError("keep_side_adapters=True must not call unload_lora_weights")

    unet = torch.nn.Module()
    unet.conv = torch.nn.Conv2d(16, 16, kernel_size = 3, padding = 1, bias = False).to(torch.bfloat16)
    orig_conv = unet.conv.weight.detach().clone()
    pipe = _FlakyPipe(unet)
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["conv"], init_lora_weights = False),
        unet,
        "s",
    )
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 2, lora_alpha = 4, target_modules = ["proj"], init_lora_weights = False),
        pipe.text_encoder,
        "s",
    )
    assert qm.merge(pipe, [unet], {"s": 0.5}, "cpu", keep_side_adapters = True)
    assert not torch.equal(unet.conv.weight.detach(), orig_conv)
    assert pipe.text_encoder["proj"].scaling["s"] == pytest.approx(0.5 * 2.0)

    pipe.fail_on_nonzero = True
    with pytest.raises(RuntimeError, match = "simulated text-encoder"):
        qm.set_weights(pipe, {"s": 0.9})

    # Both U-Net weights and text-encoder scale rolled back cleanly to base/zero, matching state['weights'] == {}.
    assert torch.equal(unet.conv.weight.detach(), orig_conv)
    assert pipe.text_encoder["proj"].scaling["s"] == pytest.approx(0.0)
    assert qm.merged_weights(pipe) == {}
    assert qm.rollback_dirty(pipe) is False


@pytest.mark.parametrize("failure", ["side", "restore", "ram"])
def test_persistent_rollback_failures_require_reload_even_for_explicit_removal(monkeypatch, failure):
    """An incomplete rollback must block both removal and reactivation until reload."""
    import threading
    from core.inference import diffusion as d

    peft = pytest.importorskip("peft")

    class _PersistentPipe:
        def __init__(self, unet):
            self.unet = unet
            self.text_encoder = torch.nn.ModuleDict(
                {"proj": torch.nn.Linear(16, 16, bias = False).to(torch.bfloat16)}
            )
            self.always_fail = False
            self._unsloth_loras = (("s", "/tmp/s.safetensors", 0.5),)
            self._unsloth_loras_baked = True

        @property
        def components(self):
            return {"unet": self.unet, "text_encoder": self.text_encoder}

        def set_adapters(self, names, adapter_weights = None):
            if self.always_fail:
                raise RuntimeError("persistent text-encoder failure")
            for comp in (self.unet, self.text_encoder):
                for m in comp.modules():
                    if hasattr(m, "set_scale"):
                        for n, w in zip(names, adapter_weights):
                            if n in getattr(m, "lora_A", {}):
                                m.set_scale(n, w)

        def unload_lora_weights(self):
            raise AssertionError("keep_side_adapters=True must not call unload_lora_weights")

    unet = torch.nn.Module()
    unet.conv = torch.nn.Conv2d(16, 16, kernel_size = 3, padding = 1, bias = False).to(torch.bfloat16)
    original = unet.conv.weight.detach().clone()
    pipe = _PersistentPipe(unet)
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["conv"], init_lora_weights = False),
        unet,
        "s",
    )
    peft.inject_adapter_in_model(
        peft.LoraConfig(r = 2, lora_alpha = 4, target_modules = ["proj"], init_lora_weights = False),
        pipe.text_encoder,
        "s",
    )
    assert qm.merge(pipe, [unet], {"s": 0.5}, "cpu", keep_side_adapters = True)
    state = d._LoadState(
        pipe = pipe,
        family = None,
        repo_id = "sdxl.safetensors",
        base_repo = "stabilityai/stable-diffusion-xl-base-1.0",
        device = "cuda",
        dtype = "bfloat16",
        cpu_offload = True,
        offload_policy = d.OFFLOAD_GROUP,
        denoiser_resident = True,
        transformer_quant = "int8",
    )
    pipe.always_fail = failure == "side"
    attempts = []

    def fail_copy(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError(f"persistent {failure} failure")

    if failure == "restore":
        monkeypatch.setattr(qm, "_restore", fail_copy)
    elif failure == "ram":
        monkeypatch.setattr(qm, "_copy_to_ram", fail_copy)
    with pytest.raises(d.LoraReloadRequiredError):
        d._remerge_quant_loras(state, pipe, (("s", "/tmp/s.safetensors", 0.9),))
    if failure != "restore":
        assert torch.equal(unet.conv.weight.detach(), original)
    if failure != "side":
        assert len(attempts) == 2
        assert pipe.text_encoder["proj"].scaling["s"] == pytest.approx(0.0)
    assert qm.rollback_dirty(pipe) is True
    # Must NOT have falsely recorded 0.0 weights!
    assert pipe._unsloth_loras == (("s", "/tmp/s.safetensors", 0.5),)
    # Subsequent explicit removal (specs=[]) AND reactivation MUST both refuse with LoraReloadRequiredError.
    backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
    with pytest.raises(d.LoraReloadRequiredError):
        backend._adjust_baked_loras(
            state, pipe, [], pipe._unsloth_loras, True, threading.Event()
        )
    with pytest.raises(d.LoraReloadRequiredError):
        backend._adjust_baked_loras(
            state, pipe, [("s", 0.5)], pipe._unsloth_loras, True, threading.Event()
        )
