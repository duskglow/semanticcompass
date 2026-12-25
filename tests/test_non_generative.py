"""Structural tests guaranteeing non-generative extraction and exact span alignment."""

import pytest
import torch

from llm_writing_tools.model_extractor import ExtractionQuery, TruncatedMiddleLayerExtractor


class _DummyModelWithLMHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(8, 16)


class _DummyTrunk(torch.nn.Module):
    def __init__(self, n_layers: int = 12):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(n_layers)])
        self.norm = torch.nn.LayerNorm(8)


def test_refuses_model_with_lm_head():
    ext = TruncatedMiddleLayerExtractor.__new__(TruncatedMiddleLayerExtractor)
    ext.model_id = "dummy-lm"
    ext.model = _DummyModelWithLMHead()
    with pytest.raises(RuntimeError, match="lm_head"):
        ext._assert_no_generation_head()


def test_truncates_upper_layers_and_neutralizes_final_norm():
    ext = TruncatedMiddleLayerExtractor.__new__(TruncatedMiddleLayerExtractor)
    ext.model_id = "dummy-trunk"
    ext.model = _DummyTrunk(n_layers=12)
    ext._assert_no_generation_head()
    ext._truncate_to_layer(7)
    assert len(ext.model.layers) == 7
    assert isinstance(ext.model.norm, torch.nn.Identity)


def test_echo_framing_preserves_exact_word_span():
    ext = TruncatedMiddleLayerExtractor.__new__(TruncatedMiddleLayerExtractor)
    ext.arch = "causal"
    ext.use_echo_for_causal = True

    sent = "He sat on the grassy bank of the river."
    s0 = sent.index("bank")
    s1 = s0 + len("bank")
    formatted, span, use_last = ext._prepare_text_and_span(ExtractionQuery(sent, s0, s1, mode="word"))
    assert use_last is False
    assert span is not None
    assert formatted[span[0] : span[1]] == "bank"
    # Full right context ("of the river.") must appear BEFORE the target span
    assert "of the river." in formatted[: span[0]]


def test_causal_cloze_echo_ends_before_blank():
    ext = TruncatedMiddleLayerExtractor.__new__(TruncatedMiddleLayerExtractor)
    ext.arch = "causal"
    ext.use_echo_for_causal = True

    sent = "She felt a sudden wave of dread as the train pulled away."
    s0 = sent.index("dread")
    s1 = s0 + len("dread")
    formatted, span, use_last = ext._prepare_text_and_span(ExtractionQuery(sent, s0, s1, mode="cloze"))
    assert use_last is True
    assert span is None
    assert "____ as the train pulled away." in formatted
    assert formatted.endswith("wave of")


def test_span_to_token_indices_handles_leading_space_and_multi_token():
    # Simulate BPE offsets for "a melancholy night" where " melancholy" splits into 2 tokens
    offsets = [(0, 1), (1, 6), (6, 12), (12, 18)]
    matched = TruncatedMiddleLayerExtractor._span_to_token_indices(offsets, 2, 12, seq_len=4)
    assert matched == [1, 2]
