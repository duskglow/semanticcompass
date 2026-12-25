"""Pure-CPU, non-generative semantic writing engine (ONNX Runtime only).

Audit & transparency notice for writers:
- This module NEVER imports PyTorch (`torch`), HuggingFace `transformers`, or NLTK.
- It executes ONLY truncated middle-layer ONNX graphs (`qwen05b_l14` and `modernbert_l26`)
  whose language-modeling heads (`lm_head` / `decoder`) were physically removed before export.
- No token sampling, beam search, or autoregressive generation exists anywhere in this file.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lemminflect
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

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
    get_lemmas_for_word,
    inflect_to_match,
    load_lexicon,
    match_capitalization,
)

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_AUX_ING = frozenset({"is", "are", "was", "were", "am", "be", "been", "being", "kept", "keep", "started"})
_AUX_PAST = frozenset({"has", "have", "had"})
_DETERMINERS = frozenset(
    {"a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their", "some", "any"}
)
_PREPOSITIONS = frozenset({"in", "on", "at", "of", "for", "with", "by", "from", "about", "into", "through", "over", "under"})


@dataclass(frozen=True)
class WordSuggestion:
    """A single writer-ready word suggestion with transparent metadata."""

    word: str  # Inflected & capitalized drop-in form
    lemma: str  # Base dictionary lemma
    score: float  # Directional cosine similarity in [0, 1]
    pos_tags: list[str]
    rarity: str  # 'common' | 'standard' | 'literary' | 'rare'
    gloss: str  # Concise WordNet definition


@dataclass(frozen=True)
class QueryResponse:
    """Structured result for both Semantic Thesaurus and Best Word queries."""

    mode: str  # 'thesaurus' | 'best_word'
    target_word: str
    inferred_pos: str | None
    inferred_ptb_tag: str | None
    latency_ms: float
    suggestions: list[WordSuggestion]
    antonyms: list[str]

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "target_word": self.target_word,
            "inferred_pos": self.inferred_pos,
            "inferred_ptb_tag": self.inferred_ptb_tag,
            "latency_ms": round(self.latency_ms, 1),
            "suggestions": [asdict(s) for s in self.suggestions],
            "antonyms": self.antonyms,
        }


def _infer_ptb_and_wn_pos(
    text: str,
    span_start: int,
    span_end: int,
    lexicon: dict[str, LexiconEntry],
) -> tuple[str | None, str | None]:
    """Infer Penn Treebank tag and WordNet POS ('n','v','a','r') using lightweight morphology + local syntax."""
    word = text[span_start:span_end].strip()
    low = word.lower()
    if not low or not low.isalpha():
        return None, None

    left_words = [m.group(0).lower() for m in _WORD_RE.finditer(text[:span_start])]
    right_words = [m.group(0).lower() for m in _WORD_RE.finditer(text[span_end:])]
    prev_w = left_words[-1] if left_words else ""
    next_w = right_words[0] if right_words else ""

    # Gather possible (wn_pos, ptb_tag) pairs via lemminflect
    all_lemmas = lemminflect.getAllLemmas(low)
    upos_to_wn = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
    candidate_wn = {upos_to_wn[u] for u in all_lemmas if u in upos_to_wn}
    if low in lexicon:
        candidate_wn |= set(lexicon[low].pos_tags)

    def _find_ptb_for_pos(wn_pos: str) -> str:
        upos = {"n": "NOUN", "v": "VERB", "a": "ADJ", "r": "ADV"}[wn_pos]
        lemmas = all_lemmas.get(upos, (low,))
        base = lemmas[0] if lemmas else low
        infls = lemminflect.getAllInflections(base, upos=upos)
        # Prefer specific inflected tag matching exact surface form
        priority = {
            "n": ("NNS", "NN"),
            "v": ("VBG", "VBD", "VBN", "VBZ", "VB", "VBP"),
            "a": ("JJS", "JJR", "JJ"),
            "r": ("RBS", "RBR", "RB"),
        }[wn_pos]
        for tag in priority:
            if low in [f.lower() for f in infls.get(tag, ())]:
                return tag
        return {"n": "NN", "v": "VB", "a": "JJ", "r": "RB"}[wn_pos]

    if len(candidate_wn) == 1:
        only_pos = next(iter(candidate_wn))
        return _find_ptb_for_pos(only_pos), only_pos

    # Local contextual disambiguation when a word can be multiple parts of speech
    if prev_w == "to" and "v" in candidate_wn:
        return "VB", "v"
    if prev_w in _AUX_ING and low.endswith("ing") and "v" in candidate_wn:
        return "VBG", "v"
    if prev_w in _AUX_PAST and "v" in candidate_wn:
        return "VBN", "v"
    if low.endswith("ly") and "r" in candidate_wn:
        return _find_ptb_for_pos("r"), "r"
    if prev_w in _DETERMINERS:
        # "a [sharp] knife" -> adj if next word is a known noun; "the [bank] of" -> noun
        next_entry = lexicon.get(next_w)
        if "a" in candidate_wn and next_entry and "n" in next_entry.pos_tags and next_w not in _PREPOSITIONS:
            return _find_ptb_for_pos("a"), "a"
        if "n" in candidate_wn:
            return _find_ptb_for_pos("n"), "n"
    if prev_w in ("very", "quite", "so", "too", "most", "more", "extremely", "rather"):
        if "a" in candidate_wn:
            return _find_ptb_for_pos("a"), "a"
        if "r" in candidate_wn:
            return _find_ptb_for_pos("r"), "r"
    if low.endswith("ed") and "v" in candidate_wn:
        return "VBD", "v"
    if "n" in candidate_wn and next_w in _PREPOSITIONS:
        return _find_ptb_for_pos("n"), "n"

    # Fallback priority: verb/adj/noun/adv
    for p in ("a", "v", "n", "r"):
        if p in candidate_wn:
            return _find_ptb_for_pos(p), p
    return None, None


def _infer_blank_slot_pos(
    text: str, blank_start: int, blank_end: int, lexicon: dict[str, LexiconEntry]
) -> tuple[str | None, str | None]:
    """Lightweight syntactic hint for a blank slot (used only for optional inflection)."""
    left_words = [m.group(0).lower() for m in _WORD_RE.finditer(text[:blank_start])]
    right_words = [m.group(0).lower() for m in _WORD_RE.finditer(text[blank_end:])]
    prev_w = left_words[-1] if left_words else ""
    next_w = right_words[0] if right_words else ""

    if prev_w == "to":
        return "VB", "v"
    if prev_w in ("very", "quite", "extremely", "rather", "remarkably"):
        return "JJ", "a"
    if prev_w in _DETERMINERS:
        next_entry = lexicon.get(next_w)
        if next_entry and "n" in next_entry.pos_tags and next_w not in _PREPOSITIONS:
            return "JJ", "a"
        if next_w in _PREPOSITIONS or not next_w:
            return "NN", "n"
    return None, None


def _span_to_token_indices(
    offsets: list[tuple[int, int]], span_start: int, span_end: int
) -> list[int]:
    matched = []
    for idx, (t0, t1) in enumerate(offsets):
        if t0 == t1:
            continue
        if min(t1, span_end) - max(t0, span_start) > 0:
            matched.append(idx)
    return matched


def _load_compiled_tokenizer(path: Path):
    """Load a HuggingFace Rust tokenizer compatible with both tokenizers 0.x and 1.x."""
    tok = Tokenizer.from_file(str(path))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        return tok.compile()
    return tok


class NonGenerativeWritingEngine:
    """Production CPU inference engine for Contextual Semantic Thesaurus & Best Word."""

    def __init__(
        self,
        index_dir: Path = Path("data/index"),
        onnx_dir: Path = Path("data/models/onnx"),
        intra_op_threads: int | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.onnx_dir = Path(onnx_dir)

        # Load manifests
        self.index_manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        self.onnx_manifest = json.loads(
            (self.onnx_dir / "export_manifest.json").read_text(encoding="utf-8")
        )

        # Load lexicon metadata (zero NLTK required at runtime)
        self.lexicon = load_lexicon(self.index_dir / "vocab_meta.json")
        self._rarity_sets: dict[str, set[str]] = {}
        for tier in ("common", "standard", "literary", "rare"):
            self._rarity_sets[tier] = {lm for lm, e in self.lexicon.items() if e.rarity == tier}

        # Configure CPU ONNX Runtime session options
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads is not None:
            opts.intra_op_num_threads = intra_op_threads
        else:
            opts.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 4) // 2))
        opts.inter_op_num_threads = 1

        # 1. Load Semantic Thesaurus components (Qwen2.5-0.5B L14 fused L08+L13)
        qwen_dir = self.onnx_dir / "qwen05b_l14"
        qwen_file = self.onnx_manifest["qwen_thesaurus"]["onnx_file"]
        self.qwen_tok = _load_compiled_tokenizer(qwen_dir / "tokenizer.json")
        self.qwen_sess = ort.InferenceSession(
            str(qwen_dir / qwen_file), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        thes_dir = self.index_dir / "thesaurus_qwen05b"
        self.thes_transform = FusedLayerTransform.load(thes_dir)
        self.thes_index = DirectionalSenseIndex.load(thes_dir)
        self.nuance_axes = NuanceAxes.load(thes_dir / "nuance_axes.npz")

        # 2. Load Best Word / Cloze components (ModernBERT-large L26, no MLM head)
        mb_dir = self.onnx_dir / "modernbert_l26"
        mb_file = self.onnx_manifest["modernbert_cloze"]["onnx_file"]
        self.mb_mask_token = self.onnx_manifest["modernbert_cloze"].get("mask_token", "[MASK]")
        raw_mb_tok = Tokenizer.from_file(str(mb_dir / "tokenizer.json"))
        self.mb_mask_id = raw_mb_tok.token_to_id(self.mb_mask_token)
        self.mb_tok = (
            raw_mb_tok.compile()
            if not hasattr(raw_mb_tok, "encode") and hasattr(raw_mb_tok, "compile")
            else raw_mb_tok
        )
        self.mb_sess = ort.InferenceSession(
            str(mb_dir / mb_file), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        cloze_dir = self.index_dir / "cloze_modernbert"
        self.cloze_whitener = WhiteningTransform.load(cloze_dir / "whitening.npz")
        self.cloze_index = DirectionalSenseIndex.load(cloze_dir)
        self.cloze_bridge = ClozeBridge.load(cloze_dir / "bridge.npz")

    def _allowed_lemmas_for_rarities(self, rarities: list[str] | None) -> set[str] | None:
        if not rarities:
            return None
        allowed: set[str] = set()
        for r in rarities:
            allowed |= self._rarity_sets.get(r, set())
        return allowed or None

    def thesaurus(
        self,
        text: str,
        span_start: int,
        span_end: int,
        pos_filter: str | None = None,
        rarities: list[str] | None = None,
        steering: dict[str, float] | None = None,
        match_inflection: bool = True,
        exclude_antonyms: bool = True,
        top_k: int = 16,
    ) -> QueryResponse:
        """Find contextual semantic neighbors for `text[span_start:span_end]` with zero generation."""
        t0 = time.perf_counter()
        target_word = text[span_start:span_end].strip()
        inferred_ptb, inferred_pos = _infer_ptb_and_wn_pos(text, span_start, span_end, self.lexicon)
        active_pos = pos_filter if pos_filter in ("n", "v", "a", "r") else inferred_pos

        # Echo framing gives causal Qwen2.5 full left+right paragraph context in one pass
        prefix = text + "\n\n"
        formatted = prefix + text[:span_end]
        adj_start = len(prefix) + span_start
        adj_end = len(prefix) + span_end

        enc = self.qwen_tok.encode(formatted)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        h8, h13 = self.qwen_sess.run(None, {"input_ids": ids, "attention_mask": mask})

        matched = _span_to_token_indices(enc.offsets, adj_start, adj_end)
        tok_idx = matched[-1] if matched else len(enc.ids) - 1

        q_vec = self.thes_transform.transform({8: h8[0, tok_idx], 13: h13[0, tok_idx]})
        if steering:
            q_vec = self.nuance_axes.steer(q_vec, steering)

        # Build self-exclusion set (+ direct WordNet antonyms)
        self_excl = get_lemmas_for_word(target_word, active_pos, use_wordnet=False)
        antonym_list: list[str] = []
        for base in self_excl:
            entry = self.lexicon.get(base)
            if entry and entry.antonyms:
                antonym_list.extend(entry.antonyms)
        antonyms_unique = sorted(set(antonym_list) - self_excl)

        exclude = set(self_excl)
        if exclude_antonyms:
            exclude |= set(antonyms_unique)

        allowed = self._allowed_lemmas_for_rarities(rarities)
        results = self.thes_index.search(
            q_vec,
            top_k=top_k,
            exclude_lemmas=exclude,
            required_pos=active_pos if pos_filter != "any" else None,
            allowed_lemmas=allowed,
        )

        # Fallback without POS constraint if strict POS yielded too few hits
        if len(results) < min(5, top_k) and pos_filter is None and active_pos is not None:
            results = self.thes_index.search(
                q_vec, top_k=top_k, exclude_lemmas=exclude, required_pos=None, allowed_lemmas=allowed
            )

        suggestions: list[WordSuggestion] = []
        seen_surface: set[str] = set()
        for r in results:
            entry = self.lexicon.get(r.lemma)
            surface = (
                inflect_to_match(r.lemma, target_word, inferred_ptb)
                if match_inflection
                else match_capitalization(r.lemma, target_word)
            )
            if surface.lower() in seen_surface:
                continue
            seen_surface.add(surface.lower())
            suggestions.append(
                WordSuggestion(
                    word=surface,
                    lemma=r.lemma,
                    score=round(r.score, 3),
                    pos_tags=list(r.pos_tags),
                    rarity=entry.rarity if entry else "standard",
                    gloss=entry.gloss if entry else "",
                )
            )

        return QueryResponse(
            mode="thesaurus",
            target_word=target_word,
            inferred_pos=inferred_pos,
            inferred_ptb_tag=inferred_ptb,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            suggestions=suggestions,
            antonyms=antonyms_unique[:8],
        )

    def best_word(
        self,
        text: str,
        blank_start: int,
        blank_end: int,
        hint_word: str | None = None,
        hint_strength: float = 0.35,
        pos_filter: str | None = None,
        rarities: list[str] | None = None,
        diversify: bool = False,
        top_k: int = 16,
    ) -> QueryResponse:
        """Find the best missing word for `text[blank_start:blank_end]` via directional ClozeBridge."""
        t0 = time.perf_counter()
        inferred_ptb, inferred_pos = _infer_blank_slot_pos(text, blank_start, blank_end, self.lexicon)
        active_pos = pos_filter if pos_filter in ("n", "v", "a", "r") else None

        # Replace blank span with native [MASK] token for bidirectional ModernBERT-large
        formatted = text[:blank_start] + self.mb_mask_token + text[blank_end:]
        enc = self.mb_tok.encode(formatted)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        (h26,) = self.mb_sess.run(None, {"input_ids": ids, "attention_mask": mask})

        mask_id = self.mb_mask_id
        if mask_id is not None and mask_id in enc.ids:
            tok_idx = enc.ids.index(mask_id)
        else:
            matched = _span_to_token_indices(
                enc.offsets, blank_start, blank_start + len(self.mb_mask_token)
            )
            tok_idx = matched[0] if matched else len(enc.ids) - 1

        # Project [MASK] slot state into whitened observed-word space via ClozeBridge
        q_vec = self.cloze_bridge.project(h26[0, tok_idx])

        # Optional tip-of-the-tongue vibe hint (0ms vector blend against indexed lemma centroid)
        if hint_word:
            hint_clean = hint_word.strip().lower()
            hint_vec = self.cloze_index.get_lemma_vector(hint_clean)
            if hint_vec is None:
                for base in get_lemmas_for_word(hint_clean, use_wordnet=False):
                    hint_vec = self.cloze_index.get_lemma_vector(base)
                    if hint_vec is not None:
                        break
            if hint_vec is not None:
                beta = float(np.clip(hint_strength, 0.0, 0.8))
                q_vec = l2_normalize(q_vec + beta * hint_vec)

        allowed = self._allowed_lemmas_for_rarities(rarities)
        results = self.cloze_index.search(
            q_vec,
            top_k=top_k,
            required_pos=active_pos,
            allowed_lemmas=allowed,
            mmr_lambda=0.65 if diversify else None,
        )

        # Match capitalization if blank starts a sentence
        left_stripped = text[:blank_start].rstrip()
        is_sentence_start = not left_stripped or left_stripped[-1] in ".!?\n"
        template = "Word" if is_sentence_start else "word"

        suggestions: list[WordSuggestion] = []
        for r in results:
            entry = self.lexicon.get(r.lemma)
            surface = inflect_to_match(r.lemma, template, inferred_ptb if active_pos else None)
            suggestions.append(
                WordSuggestion(
                    word=surface,
                    lemma=r.lemma,
                    score=round(r.score, 3),
                    pos_tags=list(r.pos_tags),
                    rarity=entry.rarity if entry else "standard",
                    gloss=entry.gloss if entry else "",
                )
            )

        return QueryResponse(
            mode="best_word",
            target_word=text[blank_start:blank_end],
            inferred_pos=inferred_pos,
            inferred_ptb_tag=inferred_ptb,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            suggestions=suggestions,
            antonyms=[],
        )

    def transparency_info(self) -> dict:
        """Expose auditable runtime provenance for the UI's 'No Generative AI' inspector."""
        return {
            "zero_token_generation": True,
            "runtime_ml_dependencies": ["onnxruntime", "tokenizers", "numpy"],
            "pytorch_loaded": False,
            "vocab_size": self.index_manifest.get("vocab_size"),
            "data_provenance": self.index_manifest.get("data_provenance"),
            "models": {
                "thesaurus": {
                    "backbone": self.onnx_manifest["qwen_thesaurus"]["model_id"],
                    "truncated_layers": f"1..{self.onnx_manifest['qwen_thesaurus']['max_layer']} of 24",
                    "tapped_layers": self.index_manifest["thesaurus"]["layers"],
                    "onnx_file": self.onnx_manifest["qwen_thesaurus"]["onnx_file"],
                    "size_mb": self.onnx_manifest["qwen_thesaurus"]["int8_size_mb"],
                    "no_lm_head_verified": self.onnx_manifest["qwen_thesaurus"]["audit"][
                        "no_lm_head_verified"
                    ],
                },
                "best_word": {
                    "backbone": self.onnx_manifest["modernbert_cloze"]["model_id"],
                    "truncated_layers": f"1..{self.onnx_manifest['modernbert_cloze']['max_layer']} of 28",
                    "onnx_file": self.onnx_manifest["modernbert_cloze"]["onnx_file"],
                    "size_mb": self.onnx_manifest["modernbert_cloze"]["int8_size_mb"],
                    "no_lm_head_verified": self.onnx_manifest["modernbert_cloze"]["audit"][
                        "no_lm_head_verified"
                    ],
                },
            },
        }
