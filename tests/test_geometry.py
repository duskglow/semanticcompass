"""Unit tests for directional geometry, serialization, nuance steering, and inflection."""

import numpy as np

from llm_writing_tools.geometry import (
    ClozeBridge,
    DirectionalSenseIndex,
    FusedLayerTransform,
    NuanceAxes,
    WhiteningTransform,
    l2_normalize,
)
from llm_writing_tools.lexicon import (
    LexiconEntry,
    inflect_to_match,
    load_lexicon,
    match_capitalization,
    save_lexicon,
)


def test_whitening_reduces_anisotropy_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    shared_dir = rng.normal(size=(1, 64))
    shared_dir /= np.linalg.norm(shared_dir)
    semantic = rng.normal(size=(500, 64)) * 0.2
    raw = 5.0 * shared_dir + semantic

    raw_norm = l2_normalize(raw)
    assert float(np.mean(raw_norm[:100] @ raw_norm[100:200].T)) > 0.85

    whitener = WhiteningTransform(mode="all_but_top", drop_top_k=3).fit(raw)
    clean = whitener.transform(raw)
    assert abs(float(np.mean(clean[:100] @ clean[100:200].T))) < 0.08

    save_path = tmp_path / "whitening.npz"
    whitener.save(save_path)
    loaded = WhiteningTransform.load(save_path)
    assert np.allclose(clean, loaded.transform(raw), atol=1e-5)


def test_fused_layer_transform_exact_weighted_cosine(tmp_path):
    rng = np.random.default_rng(42)
    h8 = rng.normal(size=(200, 32)).astype(np.float32)
    h13 = rng.normal(size=(200, 32)).astype(np.float32)

    fused_tx = FusedLayerTransform(layers=(8, 13), weights=(0.45, 0.55), modes="center").fit(
        {8: h8, 13: h13}
    )
    out = fused_tx.transform({8: h8, 13: h13})
    assert out.shape == (200, 64)

    # Verify fused cosine equals exact weighted average of per-layer cosines
    v8 = fused_tx.whiteners[8].transform(h8)
    v13 = fused_tx.whiteners[13].transform(h13)
    expected_cos = 0.45 * float(v8[0] @ v8[1]) + 0.55 * float(v13[0] @ v13[1])
    assert abs(float(out[0] @ out[1]) - expected_cos) < 1e-5

    fused_tx.save(tmp_path / "fusion")
    loaded = FusedLayerTransform.load(tmp_path / "fusion")
    assert np.allclose(out, loaded.transform({8: h8, 13: h13}), atol=1e-5)


def test_sense_index_polysemy_nuance_and_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    d = 32
    river_dir = l2_normalize(rng.normal(size=d))
    finance_dir = l2_normalize(rng.normal(size=d))
    formal_axis = l2_normalize(rng.normal(size=d))

    bank_vecs = [river_dir + rng.normal(scale=0.05, size=d) for _ in range(8)] + [
        finance_dir + rng.normal(scale=0.05, size=d) for _ in range(8)
    ]
    shore_vecs = [river_dir + rng.normal(scale=0.05, size=d) for _ in range(6)]
    embankment_vecs = [l2_normalize(river_dir + 0.4 * formal_axis) for _ in range(6)]
    vault_vecs = [finance_dir + rng.normal(scale=0.05, size=d) for _ in range(6)]

    whitener = WhiteningTransform(mode="none").fit(np.stack(bank_vecs + shore_vecs + vault_vecs))
    index = DirectionalSenseIndex.from_word_occurrences(
        lemma_to_vecs={
            "bank": bank_vecs,
            "shore": shore_vecs,
            "embankment": embankment_vecs,
            "vault": vault_vecs,
        },
        lemma_to_pos={
            "bank": ("n",),
            "shore": ("n",),
            "embankment": ("n",),
            "vault": ("n",),
        },
        whitener=whitener,
        max_senses_per_word=2,
        min_occurrences_for_split=6,
    )

    # Roundtrip FP16 persistence
    index.save(tmp_path / "idx")
    loaded = DirectionalSenseIndex.load(tmp_path / "idx")

    res_river = loaded.search(river_dir, top_k=3, exclude_lemmas={"bank"})
    assert res_river[0].lemma == "shore"

    res_fin = loaded.search(finance_dir, top_k=2, exclude_lemmas={"bank"})
    assert res_fin[0].lemma == "vault"

    # Nuance steering along formal_axis shifts river query toward 'embankment'
    axes = NuanceAxes({"register": formal_axis})
    axes.save(tmp_path / "axes.npz")
    loaded_axes = NuanceAxes.load(tmp_path / "axes.npz")
    steered = loaded_axes.steer(river_dir, {"register": 0.45})
    res_formal = loaded.search(steered, top_k=2, exclude_lemmas={"bank"})
    assert res_formal[0].lemma == "embankment"


def test_cloze_bridge_recovers_linear_map_and_roundtrips(tmp_path):
    rng = np.random.default_rng(123)
    d = 24
    true_w = rng.normal(size=(d, d))
    x = rng.normal(size=(400, d))
    y = l2_normalize(x @ true_w + 0.05 * rng.normal(size=(400, d)))

    bridge = ClozeBridge().fit(x, y)
    assert bridge.val_cosine_ > 0.95

    save_path = tmp_path / "bridge.npz"
    bridge.save(save_path)
    loaded = ClozeBridge.load(save_path)
    pred = loaded.project(x[:5])
    assert float(np.mean(np.sum(pred * y[:5], axis=1))) > 0.95


def test_lexicon_roundtrip_and_inflection(tmp_path):
    lex = {
        "cold": LexiconEntry("cold", ("a", "n"), 5.2, "common", "low temperature", ("hot", "warm")),
    }
    p = tmp_path / "vocab_meta.json"
    save_lexicon(lex, p)
    loaded = load_lexicon(p)
    assert loaded["cold"].antonyms == ("hot", "warm")
    assert loaded["cold"].rarity == "common"

    assert match_capitalization("dashed", "Sprinted") == "Dashed"
    assert match_capitalization("dashed", "SPRINTED") == "DASHED"
    assert inflect_to_match("dash", "Sprinted", "VBD") == "Dashed"
    assert inflect_to_match("shadow", "clouds", "NNS") == "shadows"
    assert inflect_to_match("bright", "sharper", "JJR") == "brighter"
