import pytest
import torch
from conftest import ids, make

import bitsformer as bf
from bitsformer.evaluation.cost import attention_pairs, count_parameters, kv_cache_bytes, worked_illustration
from bitsformer.patch.boundaries import decide_boundaries, patch_strings


@pytest.mark.parametrize("kind", ["entropy", "surprisal", "fixed"])
def test_length_limits_prefix_invariance_and_reconstruction(kind):
    cfg = bf.get_config("nano", patcher_type=kind, entropy_threshold=0.5, min_patch_len=2,
                        max_patch_len=6, fixed_patch_len=3)
    g = torch.Generator().manual_seed(0)
    data = bytes(torch.randint(0, 256, (500,), generator=g).tolist())
    ent, sur = torch.rand(500, generator=g).tolist(), torch.rand(500, generator=g).tolist()
    starts, finished, _, _ = decide_boundaries(list(data), ent, sur, cfg)
    pieces = patch_strings(data, starts)
    assert b"".join(pieces) == data
    longest = 3 if kind == "fixed" else 6
    assert all(len(p) <= longest for p in pieces)
    assert all(len(p) >= (3 if kind == "fixed" else 2) for p in pieces[:-1])
    assert all(decide_boundaries(list(data[:n]), ent[:n], sur[:n], cfg)[0] == starts[:n] for n in (1, 77, 300))
    ends = [e for e, _ in finished]
    cuts = [i for i, s in enumerate(starts) if s]
    assert ends[:len(cuts) - 1] == [c - 1 for c in cuts[1:]]
    late = {known - end for end, known in finished}
    assert late <= ({0, 1} if kind == "surprisal" else {0})


def test_forced_byte_ends_patch():
    cfg = bf.get_config("nano", patcher_type="fixed", fixed_patch_len=4)
    starts = decide_boundaries([1, 258, 2, 3], [0] * 4, [0] * 4, cfg)[0]
    assert starts == [True, False, True, False]


def test_calibration_hits_target():
    model = make(max_patch_len=16)
    rows = [ids(400, seed=s)[0].tolist() for s in range(3)]
    tau, rho = bf.calibrate_threshold(model, rows, 3.0)
    assert abs(rho - 3.0) < 0.6


def test_paper_worked_illustration():
    w = worked_illustration()
    assert w["patches"] == 8192 and w["global_layers"] == 1
    assert 53 < w["ratio"] < 55
    assert attention_pairs(1000, 1, 10**9, 1, 4)["ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("settings", [
    {}, {"kv_mode": "mha"}, {"kv_mode": "mla"}, {"kv_cache_bits": 8}, {"kv_mode": "mla", "kv_cache_bits": 8},
    {"latents_per_patch": 2}, {"memory_mode": "tiered"}, {"memory_mode": "tiered", "memory_top_k": 2},
])
@pytest.mark.parametrize("length", [12, 90])
def test_cache_formula_equals_measured(settings, length):
    model = make(**settings).float()
    x = ids(length)
    with torch.no_grad():
        state = model.new_cache()
        model(x[:, :length // 2], state=state)
        for i in range(length // 2, length):
            model(x[:, i:i + 1], state=state)
    expect = kv_cache_bytes(model.config, state.patches_done)
    assert state.kv_nbytes() == expect["fast"]
    assert state.slow_nbytes() == expect["slow"]


def test_dense_cache_formula():
    model = make("dense-nano").float()
    state = model.new_cache()
    with torch.no_grad():
        model(ids(40), state=state)
    assert state.kv_nbytes() == kv_cache_bytes(model.config, 40)["fast"]


def test_all_presets_are_valid_and_follow_table1():
    for name in bf.list_presets():
        bf.get_config(name)
    tiny, small = bf.get_config("tiny"), bf.get_config("small")
    assert (tiny.num_hidden_layers, tiny.hidden_size, tiny.num_attention_heads, tiny.num_key_value_heads,
            tiny.attention_window, tiny.global_every, tiny.local_hidden_size) == (8, 384, 6, 2, 128, 4, 256)
    assert (small.num_hidden_layers, small.hidden_size, small.attention_window) == (16, 768, 256)
    assert [i for i in range(8) if tiny.is_global_layer(i)] == [3, 7]
    assert count_parameters(bf.get_config("tiny")) == sum(p.numel() for p in bf.create("tiny").parameters())
    assert count_parameters(bf.get_config("xxxl")) > 5e10


def test_trillion_preset_and_estimate():
    from bitsformer.evaluation.cost import training_estimate

    config = bf.get_config("1t")
    est = training_estimate(config, train_bytes=1e13, rho=4.0, num_gpus=10_000, usd_per_gpu_hour=2.0)
    assert 0.95e12 < est["parameters"] < 1.1e12
    assert est["total_flops"] == pytest.approx(6 * est["parameters"] * 2.5e12)
    assert est["usd"] == pytest.approx(2 * est["gpu_hours"])
    assert est["min_gpus_to_hold_state"] > 100
