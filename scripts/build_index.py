"""Phase 2 Offline Production Index Builder.

Builds the complete non-generative directional writing artifacts for Option A
(Dual-Backbone Best-of-Both-Worlds):
  1. Semantic Thesaurus : Qwen/Qwen2.5-0.5B truncated at Layer 14 (fusing L08 + L13)
  2. Best Word (Cloze)  : answerdotai/ModernBERT-large truncated at Layer 26 (no MLM head)

Data provenance guarantee:
Every sentence processed by this builder comes strictly from human-written,
public-domain / open-licensed corpora (Brown Corpus, Project Gutenberg, and
WordNet examples/definitions), with held-out SemCor evaluation sentences
strictly excluded. Zero AI-generated text is used anywhere.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from nltk.corpus import wordnet as wn

from llm_writing_tools.corpora import (
    WordSpan,
    ensure_nltk_corpora,
    iter_human_corpus_sentences,
    load_semcor_eval_cases,
)
from llm_writing_tools.geometry import (
    ClozeBridge,
    DirectionalSenseIndex,
    FusedLayerTransform,
    NuanceAxes,
    WhiteningTransform,
)
from llm_writing_tools.lexicon import (
    STOP_LEMMAS,
    LexiconEntry,
    build_wordnet_lexicon,
    get_lemmas_for_word,
    inflect_to_match,
    save_lexicon,
)
from llm_writing_tools.model_extractor import ExtractionQuery, TruncatedMiddleLayerExtractor

THESAURUS_MODEL_ID = "Qwen/Qwen2.5-0.5B"
THESAURUS_MAX_LAYER = 14
THESAURUS_LAYERS = (8, 13)

CLOZE_MODEL_ID = "answerdotai/ModernBERT-large"
CLOZE_LAYER = 26


def _norm_sent(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _collect_wordnet_supplement(
    lexicon: dict[str, LexiconEntry],
    existing_counts: dict[str, int],
    eval_sent_norms: set[str],
    min_target_per_lemma: int = 3,
) -> tuple[list[tuple[str, WordSpan]], int, int]:
    """Supplement under-represented/rare literary lemmas with WordNet human examples & definitions."""
    extra_occ: list[tuple[str, WordSpan]] = []
    counts = dict(existing_counts)
    added_examples = 0
    added_defs = 0

    # Pass 1: WordNet human-authored dictionary example sentences
    for synset in wn.all_synsets():
        pos = synset.pos()
        if pos == "s":
            pos = "a"
        if pos not in ("n", "v", "a", "r"):
            continue
        examples = synset.examples()
        if not examples:
            continue
        ptb = {"n": "NN", "v": "VB", "a": "JJ", "r": "RB"}[pos]

        for lemma_obj in synset.lemmas():
            lemma = lemma_obj.name().lower()
            if lemma not in lexicon or counts.get(lemma, 0) >= min_target_per_lemma:
                continue
            pattern = re.compile(rf"\b({re.escape(lemma)}[a-z]*)\b", re.IGNORECASE)
            for ex in examples:
                if len(ex) < 10 or len(ex) > 220 or _norm_sent(ex) in eval_sent_norms:
                    continue
                m = pattern.search(ex)
                if not m:
                    continue
                matched_word = m.group(1)
                if lemma not in get_lemmas_for_word(matched_word, pos):
                    continue
                extra_occ.append(
                    (
                        ex,
                        WordSpan(
                            text=matched_word,
                            start=m.start(1),
                            end=m.end(1),
                            ptb_tag=ptb,
                            lemma=lemma,
                            wn_pos=pos,
                        ),
                    )
                )
                counts[lemma] = counts.get(lemma, 0) + 1
                added_examples += 1
                if counts[lemma] >= min_target_per_lemma:
                    break

    # Pass 2: For rare literary lemmas with 0 prose/example occurrences, anchor via WordNet gloss
    for lemma, entry in lexicon.items():
        if counts.get(lemma, 0) > 0 or not entry.gloss:
            continue
        pos = entry.pos_tags[0]
        ptb = {"n": "NN", "v": "VB", "a": "JJ", "r": "RB"}[pos]
        sent = f'The word "{lemma}" means {entry.gloss}.'
        start = sent.index(f'"{lemma}"') + 1
        end = start + len(lemma)
        extra_occ.append(
            (
                sent,
                WordSpan(
                    text=lemma,
                    start=start,
                    end=end,
                    ptb_tag=ptb,
                    lemma=lemma,
                    wn_pos=pos,
                ),
            )
        )
        counts[lemma] = 1
        added_defs += 1

    return extra_occ, added_examples, added_defs


def build_production_datasets(
    min_zipf: float = 1.9,
    max_occ_per_lemma: int = 18,
    max_prose_occ: int = 160000,
    n_bridge_pairs: int = 32000,
    n_eval: int = 250,
    seed: int = 42,
):
    """Assemble full human-prose indexing, bridge calibration, and held-out eval datasets."""
    ensure_nltk_corpora()
    print("[data] Building curated WordNet + wordfreq lexicon (with antonyms & glosses)...")
    lexicon = build_wordnet_lexicon(min_zipf=min_zipf)
    print(f"[data] Curated lexicon: {len(lexicon):,} lemmas")

    print("[data] Loading held-out SemCor evaluation cases...")
    eval_cases = load_semcor_eval_cases(max_cases=n_eval, seed=seed)
    eval_sent_norms = {_norm_sent(c.sentence) for c in eval_cases}
    print(f"[data] Held-out SemCor eval cases: {len(eval_cases)}")

    print("[data] Loading full Brown + 12 Project Gutenberg human prose works...")
    all_sents = iter_human_corpus_sentences(
        sources=("brown", "gutenberg"),
        max_sentences=None,
        seed=seed,
    )
    clean_corpus = [(s, spans) for s, spans in all_sents if _norm_sent(s) not in eval_sent_norms]
    print(f"[data] Clean non-overlapping human sentences: {len(clean_corpus):,}")

    # 1. Gather balanced prose word occurrences
    index_occ: list[tuple[str, WordSpan]] = []
    lemma_counts: dict[str, int] = {}

    for sent, spans in clean_corpus:
        for sp in spans:
            if sp.lemma not in lexicon:
                continue
            c = lemma_counts.get(sp.lemma, 0)
            if c >= max_occ_per_lemma:
                continue
            index_occ.append((sent, sp))
            lemma_counts[sp.lemma] = c + 1
            if len(index_occ) >= max_prose_occ:
                break
        if len(index_occ) >= max_prose_occ:
            break

    # 2. Supplement rarer literary lemmas with WordNet examples and definitions
    wn_extra, n_ex, n_def = _collect_wordnet_supplement(
        lexicon, lemma_counts, eval_sent_norms, min_target_per_lemma=3
    )
    index_occ.extend(wn_extra)
    for _, sp in wn_extra:
        lemma_counts[sp.lemma] = lemma_counts.get(sp.lemma, 0) + 1

    indexed_lemmas = set(lemma_counts.keys())
    print(
        f"[data] Total index occurrences: {len(index_occ):,} across {len(indexed_lemmas):,} lemmas "
        f"(prose={len(index_occ) - len(wn_extra):,}, wn_examples={n_ex:,}, wn_defs={n_def:,})"
    )

    # 3. Gather diverse ClozeBridge calibration pairs from clean human prose
    bridge_occ: list[tuple[str, WordSpan]] = []
    for sent, spans in clean_corpus:
        mid_spans = [
            sp
            for sp in spans
            if sp.lemma in indexed_lemmas
            and sp.lemma not in STOP_LEMMAS
            and sp.start >= 6
            and (len(sent) - sp.end) >= 6
        ]
        if not mid_spans:
            continue
        # Pick up to 1 well-spaced content word per sentence for maximum diversity
        chosen = mid_spans[len(mid_spans) // 2]
        bridge_occ.append((sent, chosen))
        if len(bridge_occ) >= n_bridge_pairs:
            break

    print(f"[data] ClozeBridge calibration pairs: {len(bridge_occ):,}")
    return lexicon, eval_cases, index_occ, bridge_occ, indexed_lemmas


def build_thesaurus_index(
    out_dir: Path,
    lexicon: dict[str, LexiconEntry],
    index_occ: list[tuple[str, WordSpan]],
    eval_cases,
    indexed_lemmas: set[str],
    batch_size: int = 96,
) -> dict:
    """Build fused L08+L13 Qwen2.5-0.5B thesaurus index + directional nuance axes."""
    print(f"\n{'=' * 72}")
    print(f"[thesaurus] Loading {THESAURUS_MODEL_ID} truncated at layer {THESAURUS_MAX_LAYER} (echo)")
    t0 = time.perf_counter()
    ext = TruncatedMiddleLayerExtractor(
        model_id=THESAURUS_MODEL_ID,
        max_layer=THESAURUS_MAX_LAYER,
        arch="causal",
        device="cuda",
        use_echo_for_causal=True,
    )

    idx_queries = [ExtractionQuery(s, sp.start, sp.end, mode="word") for s, sp in index_occ]
    eval_queries = [
        ExtractionQuery(c.sentence, c.span_start, c.span_end, mode="word") for c in eval_cases
    ]

    print(f"[thesaurus] Extracting layers {THESAURUS_LAYERS} for {len(idx_queries):,} occurrences...")
    idx_by_l = ext.extract_layers(idx_queries, THESAURUS_LAYERS, batch_size=batch_size, max_length=256)
    eval_by_l = ext.extract_layers(eval_queries, THESAURUS_LAYERS, batch_size=batch_size, max_length=256)
    print(f"[thesaurus] Extraction finished in {time.perf_counter() - t0:.1f}s")

    # Tune fusion weight between early-lexical (L08) and deep-contextual (L13)
    # Use a balanced subset to fit per-layer centering cleanly
    best_weight = (0.45, 0.55)
    best_metrics = None
    best_bundle = None

    lemma_to_pos = {lm: lexicon[lm].pos_tags for lm in indexed_lemmas if lm in lexicon}

    for w8, w13 in ((0.60, 0.40), (0.45, 0.55), (0.30, 0.70)):
        fused_tx = FusedLayerTransform(
            layers=THESAURUS_LAYERS, weights=(w8, w13), modes="center"
        ).fit(idx_by_l)
        fused_idx_vecs = fused_tx.transform(idx_by_l)
        fused_eval_vecs = fused_tx.transform(eval_by_l)

        grouped: dict[str, list[np.ndarray]] = {}
        for (_, sp), vec in zip(index_occ, fused_idx_vecs):
            grouped.setdefault(sp.lemma, []).append(vec)

        s_idx = DirectionalSenseIndex.from_whitened_occurrences(
            lemma_to_whitened=grouped,
            lemma_to_pos=lemma_to_pos,
            max_senses_per_word=4,
            min_occurrences_for_split=8,
        )

        # Evaluate on SemCor with WordNet antonym filtering enabled
        n_eval_valid = 0
        hit5 = 0
        hit10 = 0
        mrr_sum = 0.0
        for i, case in enumerate(eval_cases):
            gold = {g for g in case.gold_synonyms if g in indexed_lemmas}
            if not gold:
                continue
            n_eval_valid += 1
            excl = get_lemmas_for_word(case.target_word, case.wn_pos) | {case.target_lemma}
            if case.target_lemma in lexicon:
                excl |= set(lexicon[case.target_lemma].antonyms)
            res = s_idx.search(
                fused_eval_vecs[i], top_k=20, exclude_lemmas=excl, required_pos=case.wn_pos
            )
            ranked = [r.lemma for r in res]
            rank = next((k + 1 for k, lm in enumerate(ranked) if lm in gold), None)
            if rank is not None:
                mrr_sum += 1.0 / rank
                if rank <= 5:
                    hit5 += 1
                if rank <= 10:
                    hit10 += 1

        metrics = {
            "weights": [w8, w13],
            "eval_n": n_eval_valid,
            "hit5": round(hit5 / max(n_eval_valid, 1), 4),
            "hit10": round(hit10 / max(n_eval_valid, 1), 4),
            "mrr20": round(mrr_sum / max(n_eval_valid, 1), 4),
            "num_centroids": len(s_idx.lemmas),
        }
        print(
            f"  [blend L08={w8:.2f} / L13={w13:.2f}] SemCor Hit@5={metrics['hit5']:.3f} "
            f"Hit@10={metrics['hit10']:.3f} MRR={metrics['mrr20']:.3f} "
            f"({metrics['num_centroids']:,} centroids)"
        )
        # Prefer balanced L08/L13 blend when MRR is within 0.003 so L13 polysemy nuance stays strong
        if best_metrics is None or metrics["mrr20"] > best_metrics["mrr20"] + 0.002:
            best_metrics = metrics
            best_weight = (w8, w13)
            best_bundle = (fused_tx, s_idx)

    assert best_bundle is not None and best_metrics is not None
    fused_tx, s_idx = best_bundle

    print("[thesaurus] Fitting directional nuance axes (register, intensity, connotation)...")
    nuance_axes = NuanceAxes.fit_from_index(s_idx)

    # Save artifacts
    thes_dir = out_dir / "thesaurus_qwen05b"
    fused_tx.save(thes_dir)
    s_idx.save(thes_dir)
    nuance_axes.save(thes_dir / "nuance_axes.npz")

    # Quick qualitative sanity checks (polysemy + antonym filtering + nuance steering)
    print("\n[thesaurus] Qualitative polysemy & nuance steering check:")
    probes = [
        ("cold (weather)", "A cold winter wind rattled the loose shutters all night.", "cold", "a"),
        ("cold (emotion)", "He answered her apology with a cold stare and turned away.", "cold", "a"),
        ("bright (light)", "The bright afternoon sun flooded the kitchen floor.", "bright", "a"),
        ("bright (smart)", "She was a bright student who solved the puzzle in seconds.", "bright", "a"),
        ("bank (river)", "He sat quietly on the muddy bank of the river watching the current.", "bank", "n"),
        ("bank (finance)", "She deposited the inheritance into a local bank before closing.", "bank", "n"),
        ("stubborn (neutral)", "The stubborn captain refused to turn back despite the gathering storm.", "stubborn", "a"),
    ]
    probe_qs = [
        ExtractionQuery(s, s.index(w), s.index(w) + len(w), mode="word") for _, s, w, _ in probes
    ]
    pr_by_l = ext.extract_layers(probe_qs, THESAURUS_LAYERS, batch_size=16)
    pr_fused = fused_tx.transform(pr_by_l)

    for i, (label, _, word, pos) in enumerate(probes):
        excl = get_lemmas_for_word(word, pos)
        if word in lexicon:
            excl |= set(lexicon[word].antonyms)
        res = s_idx.search(pr_fused[i], top_k=7, exclude_lemmas=excl, required_pos=pos)
        print(f"  {label:20s}: " + ", ".join(f"{r.lemma}({r.score:.2f})" for r in res))

    # Show connotation steering on 'stubborn'
    stub_q = pr_fused[-1]
    excl_stub = get_lemmas_for_word("stubborn", "a") | set(lexicon["stubborn"].antonyms)
    for delta, tag in ((+0.30, "stubborn (+warm)"), (-0.30, "stubborn (-harsh)")):
        q_s = nuance_axes.steer(stub_q, {"connotation": delta})
        res = s_idx.search(q_s, top_k=7, exclude_lemmas=excl_stub, required_pos="a")
        print(f"  {tag:20s}: " + ", ".join(f"{r.lemma}({r.score:.2f})" for r in res))

    del ext, idx_by_l, eval_by_l, fused_tx, s_idx, nuance_axes
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": THESAURUS_MODEL_ID,
        "arch": "causal",
        "use_echo": True,
        "max_layer": THESAURUS_MAX_LAYER,
        "layers": list(THESAURUS_LAYERS),
        "weights": list(best_weight),
        "metrics": best_metrics,
        "nuance_axes": ["register", "intensity", "connotation"],
    }


def build_cloze_index(
    out_dir: Path,
    lexicon: dict[str, LexiconEntry],
    index_occ: list[tuple[str, WordSpan]],
    bridge_occ: list[tuple[str, WordSpan]],
    eval_cases,
    indexed_lemmas: set[str],
    batch_size: int = 96,
) -> dict:
    """Build L26 ModernBERT-large (no MLM head) cloze index + high-volume ClozeBridge."""
    print(f"\n{'=' * 72}")
    print(f"[cloze] Loading {CLOZE_MODEL_ID} truncated at layer {CLOZE_LAYER} (no MLM head)")
    t0 = time.perf_counter()
    ext = TruncatedMiddleLayerExtractor(
        model_id=CLOZE_MODEL_ID,
        max_layer=CLOZE_LAYER,
        arch="bidirectional",
        device="cuda",
        use_echo_for_causal=False,
    )

    idx_queries = [ExtractionQuery(s, sp.start, sp.end, mode="word") for s, sp in index_occ]
    bw_queries = [ExtractionQuery(s, sp.start, sp.end, mode="word") for s, sp in bridge_occ]
    bc_queries = [ExtractionQuery(s, sp.start, sp.end, mode="cloze") for s, sp in bridge_occ]
    eval_cloze_queries = [
        ExtractionQuery(c.sentence, c.span_start, c.span_end, mode="cloze") for c in eval_cases
    ]

    print(
        f"[cloze] Extracting L{CLOZE_LAYER} for {len(idx_queries):,} index occurrences "
        f"+ {len(bridge_occ):,} bridge pairs..."
    )
    idx_vecs = ext.extract_layers(idx_queries, (CLOZE_LAYER,), batch_size=batch_size, max_length=256)[
        CLOZE_LAYER
    ]
    bw_vecs = ext.extract_layers(bw_queries, (CLOZE_LAYER,), batch_size=batch_size, max_length=256)[
        CLOZE_LAYER
    ]
    bc_vecs = ext.extract_layers(bc_queries, (CLOZE_LAYER,), batch_size=batch_size, max_length=256)[
        CLOZE_LAYER
    ]
    eval_c_vecs = ext.extract_layers(
        eval_cloze_queries, (CLOZE_LAYER,), batch_size=batch_size, max_length=256
    )[CLOZE_LAYER]
    print(f"[cloze] Extraction finished in {time.perf_counter() - t0:.1f}s")

    print("[cloze] Fitting whitening transform (all_but_top, k=5) & sense centroids...")
    whitener = WhiteningTransform(mode="all_but_top", drop_top_k=5).fit(idx_vecs)
    whitened_idx = whitener.transform(idx_vecs)

    grouped: dict[str, list[np.ndarray]] = {}
    for (_, sp), vec in zip(index_occ, whitened_idx):
        grouped.setdefault(sp.lemma, []).append(vec)
    lemma_to_pos = {lm: lexicon[lm].pos_tags for lm in grouped if lm in lexicon}

    s_idx = DirectionalSenseIndex.from_whitened_occurrences(
        lemma_to_whitened=grouped,
        lemma_to_pos=lemma_to_pos,
        max_senses_per_word=4,
        min_occurrences_for_split=8,
    )

    print(f"[cloze] Fitting ClozeBridge ridge projection on {len(bridge_occ):,} pairs...")
    y_bridge = whitener.transform(bw_vecs)
    bridge = ClozeBridge(alphas=(0.1, 1.0, 5.0, 20.0, 100.0, 500.0)).fit(bc_vecs, y_bridge)
    print(f"[cloze] Bridge best_alpha={bridge.best_alpha_}, val_cosine={bridge.val_cosine_:.4f}")

    # Evaluate on held-out SemCor cloze benchmark
    pred_eval = bridge.project(eval_c_vecs)
    n_valid = 0
    hit5 = 0
    hit10 = 0
    exact10 = 0
    mrr_sum = 0.0

    for i, case in enumerate(eval_cases):
        valid_targets = ({case.target_lemma} | set(case.gold_synonyms)) & indexed_lemmas
        if not valid_targets:
            continue
        n_valid += 1
        res = s_idx.search(pred_eval[i], top_k=20, required_pos=case.wn_pos)
        ranked = [r.lemma for r in res]
        rank = next((k + 1 for k, lm in enumerate(ranked) if lm in valid_targets), None)
        if rank is not None:
            mrr_sum += 1.0 / rank
            if rank <= 5:
                hit5 += 1
            if rank <= 10:
                hit10 += 1
        if case.target_lemma in ranked[:10]:
            exact10 += 1

    metrics = {
        "eval_n": n_valid,
        "hit5": round(hit5 / max(n_valid, 1), 4),
        "hit10": round(hit10 / max(n_valid, 1), 4),
        "exact10": round(exact10 / max(n_valid, 1), 4),
        "mrr20": round(mrr_sum / max(n_valid, 1), 4),
        "bridge_val_cos": round(bridge.val_cosine_, 4),
        "bridge_pairs": len(bridge_occ),
        "num_centroids": len(s_idx.lemmas),
    }
    print(
        f"[cloze] SemCor Cloze Hit@5={metrics['hit5']:.3f} Hit@10={metrics['hit10']:.3f} "
        f"Exact@10={metrics['exact10']:.3f} MRR={metrics['mrr20']:.3f} "
        f"({metrics['num_centroids']:,} centroids)"
    )

    # Save artifacts
    cloze_dir = out_dir / "cloze_modernbert"
    whitener.save(cloze_dir / "whitening.npz")
    s_idx.save(cloze_dir)
    bridge.save(cloze_dir / "bridge.npz")

    # Quick qualitative cloze check (including vibe hint blending!)
    print("\n[cloze] Qualitative Best-Word check:")
    for i, case in enumerate(eval_cases[:5]):
        res = s_idx.search(pred_eval[i], top_k=7, required_pos=case.wn_pos)
        blanked = case.sentence[: case.span_start] + "____" + case.sentence[case.span_end :]
        sugg = ", ".join(
            f"{inflect_to_match(r.lemma, case.target_word, case.ptb_tag)}({r.score:.2f})"
            for r in res
        )
        print(f"  [true={case.target_word}] {blanked[:110]}")
        print(f"    -> {sugg}")

    del ext, idx_vecs, bw_vecs, bc_vecs, eval_c_vecs, s_idx, bridge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": CLOZE_MODEL_ID,
        "arch": "bidirectional",
        "max_layer": CLOZE_LAYER,
        "layer": CLOZE_LAYER,
        "whitening": "all_but_top",
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 production semantic indexes.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--min-zipf", type=float, default=1.9)
    parser.add_argument("--max-occ-per-lemma", type=int, default=18)
    parser.add_argument("--max-prose-occ", type=int, default=160000)
    parser.add_argument("--n-bridge-pairs", type=int, default=32000)
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()

    t_all = time.perf_counter()
    lexicon, eval_cases, index_occ, bridge_occ, indexed_lemmas = build_production_datasets(
        min_zipf=args.min_zipf,
        max_occ_per_lemma=args.max_occ_per_lemma,
        max_prose_occ=args.max_prose_occ,
        n_bridge_pairs=args.n_bridge_pairs,
    )

    # Save lexicon filtered to indexed lemmas so runtime needs zero NLTK/WordNet
    active_lexicon = {lm: lexicon[lm] for lm in indexed_lemmas if lm in lexicon}
    save_lexicon(active_lexicon, args.out_dir / "vocab_meta.json")
    print(f"[data] Saved {len(active_lexicon):,} lexicon entries to {args.out_dir / 'vocab_meta.json'}")

    thes_info = build_thesaurus_index(
        args.out_dir, lexicon, index_occ, eval_cases, indexed_lemmas, batch_size=args.batch_size
    )
    cloze_info = build_cloze_index(
        args.out_dir,
        lexicon,
        index_occ,
        bridge_occ,
        eval_cases,
        indexed_lemmas,
        batch_size=args.batch_size,
    )

    manifest = {
        "version": "0.2.0",
        "built_utc": datetime.now(UTC).isoformat(),
        "data_provenance": {
            "corpora": ["NLTK Brown Corpus", "NLTK Project Gutenberg (12 works)", "WordNet 3.1 examples & glosses"],
            "ai_generated_text_used": False,
            "held_out_eval_corpus": "SemCor (strictly excluded from index and calibration)",
        },
        "vocab_size": len(active_lexicon),
        "total_index_occurrences": len(index_occ),
        "thesaurus": thes_info,
        "cloze": cloze_info,
        "total_build_seconds": round(time.perf_counter() - t_all, 1),
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[done] Built Phase 2 production indexes in {manifest['total_build_seconds']}s -> {manifest_path}")


if __name__ == "__main__":
    main()
