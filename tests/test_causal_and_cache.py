import pytest
import torch
from conftest import ids, make

VARIANTS = {
    "default": {}, "mha": {"kv_mode": "mha"}, "mla": {"kv_mode": "mla"},
    "fixed": {"patcher_type": "fixed", "fixed_patch_len": 3}, "surprisal": {"patcher_type": "surprisal"},
    "surprisal_min2": {"patcher_type": "surprisal", "min_patch_len": 2},
    "two_latents": {"latents_per_patch": 2}, "ngram": {"ngram_buckets": 64},
    "all_global": {"global_every": 1}, "tiered": {"memory_mode": "tiered"},
    "tiered3": {"memory_mode": "tiered", "memory_top_k": 2},
    "tiered3_two_latents": {"memory_mode": "tiered", "memory_top_k": 1, "latents_per_patch": 2},
    "eos": {}, "rope_scaled": {"rope_scaling": 2.0},
}
CHUNKS = [[1] * 90, [30] + [1] * 60, [7, 1, 13, 2, 40, 1, 26]]


def data(name):
    x = ids(90)
    if name == "eos":
        x[0, [3, 4, 20, 55, 89]] = 258
    return x


@pytest.mark.parametrize("name", VARIANTS)
def test_no_peeking(name):
    model = make(**VARIANTS[name])
    x = data(name)
    with torch.no_grad():
        full = model(x).logits
        for t in (1, 17, 50, 89):
            y = x.clone()
            y[0, t:] = ids(90 - t, seed=7 + t)[0]
            assert torch.allclose(full[:, :t], model(y).logits[:, :t], atol=1e-9)
            assert torch.allclose(full[:, :t], model(x[:, :t]).logits, atol=1e-9)


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("chunks", CHUNKS, ids=["bytewise", "prefill", "mixed"])
def test_incremental_equals_full(name, chunks):
    model = make(**VARIANTS[name])
    x = data(name)
    with torch.no_grad():
        full = model(x)
        state, got, starts, at = model.new_cache(), [], [], 0
        for n in chunks:
            out = model(x[:, at:at + n], state=state)
            got.append(out.logits)
            starts.append(out.patch_starts)
            at += n
    assert at == x.shape[1]
    assert torch.equal(torch.cat(starts, 1), full.patch_starts)
    assert torch.allclose(torch.cat(got, 1), full.logits, atol=1e-8)


@pytest.mark.parametrize("name", ["default", "surprisal", "two_latents"])
def test_mix_of_patch_lengths(name):
    model = make(**VARIANTS[name])
    with torch.no_grad():
        n = int(model(ids(90)).num_patches[0])
    assert 20 < n < 85, "the test setup should produce patches longer than one byte"


@pytest.mark.parametrize("kv", ["gqa", "mha", "mla"])
def test_dense_baseline(kv):
    model = make("dense-nano", kv_mode=kv)
    x = ids(50)
    with torch.no_grad():
        full = model(x).logits
        state = model.new_cache()
        got = [model(x[:, :20], state=state).logits] + [model(x[:, i:i + 1], state=state).logits
                                                        for i in range(20, 50)]
        y = x.clone()
        y[0, 25:] = 100
        assert torch.allclose(full[:, :25], model(y).logits[:, :25], atol=1e-9)
    assert torch.allclose(torch.cat(got, 1), full, atol=1e-8)


def test_batch_rows_are_independent():
    model = make()
    x = ids(70, batch=3)
    with torch.no_grad():
        together = model(x).logits
        for b in range(3):
            assert torch.allclose(together[b], model(x[b:b + 1]).logits[0], atol=1e-9)


def test_int8_cache_drift_is_small():
    a, b = make(), make(kv_cache_bits=8)
    b.load_state_dict(a.state_dict())
    b.config.entropy_threshold = a.config.entropy_threshold
    x = ids(60)
    with torch.no_grad():
        exact = a(x).logits.log_softmax(-1)
        state = b.new_cache()
        got = torch.cat([b(x[:, i:i + 1], state=state).logits for i in range(60)], 1).log_softmax(-1)
    assert 0 < (exact - got).abs().max() < 0.05


def test_tiered_equals_plain_before_anything_is_compressed():
    plain = make()
    tiered = make(memory_mode="tiered", memory_recent_patches=500)
    tiered.load_state_dict(plain.state_dict(), strict=False)
    tiered.config.entropy_threshold = plain.config.entropy_threshold
    with torch.no_grad():
        assert torch.allclose(plain(ids(60)).logits, tiered(ids(60)).logits, atol=1e-9)


def test_snapshot_rollback():
    model = make(memory_mode="tiered", memory_top_k=1)
    x = ids(80)
    with torch.no_grad():
        state = model.new_cache()
        model(x[:, :50], state=state)
        saved = state.snapshot()
        model(ids(20, seed=5), state=state)
        a = model(x[:, 50:], state=saved).logits
        assert torch.allclose(a, model(x).logits[:, 50:], atol=1e-8)


def test_cached_mode_needs_one_row():
    model = make()
    with pytest.raises(ValueError):
        model(ids(5, batch=2), use_cache=True)
