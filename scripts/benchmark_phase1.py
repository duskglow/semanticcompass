"""Phase 1 Science & Model Benchmark.

Compares truncated middle-layer directional representations across:
  1. Qwen/Qwen2.5-0.5B       (causal, 24 layers, echo framing + W_bridge)
  2. Qwen/Qwen2.5-1.5B       (causal, 28 layers, echo framing + W_bridge)
  3. answerdotai/ModernBERT-large (bidirectional, 28 layers, native [MASK] + W_bridge)

All indexing, calibration, and evaluation data are drawn strictly from
public-domain / open-licensed human prose (Project Gutenberg, Brown Corpus,
SemCor, WordNet) with strict sentence-level deduplication between index/train
and held-out evaluation splits. Zero token generation is used anywhere.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from nltk.corpus import wordnet as wn

from llm_writing_tools.corpora import (
    SemCorEvalCase,
    WordSpan,
    ensure_nltk_corpora,
    iter_human_corpus_sentences,
    load_semcor_eval_cases,
)
from llm_writing_tools.geometry import (
    ClozeBridge,
    DirectionalSenseIndex,
    WhiteningMode,
    WhiteningTransform,
)
from llm_writing_tools.lexicon import (
    STOP_LEMMAS,
    build_wordnet_lexicon,
    get_lemmas_for_word,
    inflect_to_match,
)
from llm_writing_tools.model_extractor import (
    ArchType,
    ExtractionQuery,
    TruncatedMiddleLayerExtractor,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    arch: ArchType
    layers: tuple[int, ...]
    use_echo_for_causal: bool = True


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Qwen2.5-0.5B (echo)",
        model_id="Qwen/Qwen2.5-0.5B",
        arch="causal",
        layers=(6, 8, 12, 16, 20),
        use_echo_for_causal=True,
    ),
    ModelSpec(
        name="Qwen2.5-1.5B (echo)",
        model_id="Qwen/Qwen2.5-1.5B",
        arch="causal",
        layers=(6, 10, 14, 18, 22),
        use_echo_for_causal=True,
    ),
    ModelSpec(
        name="ModernBERT-large",
        model_id="answerdotai/ModernBERT-large",
        arch="bidirectional",
        layers=(10, 14, 18, 22, 26),
        use_echo_for_causal=False,
    ),
)


@dataclass
class LayerMetrics:
    model_name: str
    model_id: str
    arch: str
    layer: int
    whitening: str
    thesaurus_n: int
    thesaurus_hit5: float
    thesaurus_hit10: float
    thesaurus_mrr20: float
    cloze_n: int
    cloze_hit5: float
    cloze_hit10: float
    cloze_mrr20: float
    cloze_exact10: float
    bridge_val_cos: float
    cpu_ms_fp32: float | None = None


def _norm_sent(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _collect_wordnet_example_occurrences(
    lexicon: dict,
    max_per_lemma: int = 3,
) -> list[tuple[str, WordSpan]]:
    """Harvest WordNet's own human-authored example sentences for broad vocabulary coverage."""
    out: list[tuple[str, WordSpan]] = []
    counts: dict[str, int] = {}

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
            if lemma not in lexicon or counts.get(lemma, 0) >= max_per_lemma:
                continue
            pattern = re.compile(rf"\b({re.escape(lemma)}[a-z]*)\b", re.IGNORECASE)
            for ex in examples:
                if len(ex) < 12 or len(ex) > 220:
                    continue
                m = pattern.search(ex)
                if not m:
                    continue
                matched_word = m.group(1)
                # Ensure matched surface form actually belongs to this lemma
                if lemma not in get_lemmas_for_word(matched_word, pos):
                    continue
                out.append(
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
                if counts[lemma] >= max_per_lemma:
                    break
    return out


def prepare_datasets(
    n_eval: int = 250,
    max_corpus_sentences: int = 25000,
    max_occ_per_lemma: int = 12,
    max_total_index_occ: int = 35000,
    n_bridge_pairs: int = 6000,
    seed: int = 42,
):
    """Build strictly disjoint human-prose index, bridge-calibration, and eval splits."""
    ensure_nltk_corpora()
    print("[data] Building WordNet + wordfreq lexicon...")
    lexicon = build_wordnet_lexicon(min_zipf=2.0)
    print(f"[data] Curated lexicon size: {len(lexicon):,} lemmas")

    print("[data] Loading SemCor linguist-annotated evaluation cases...")
    eval_cases = load_semcor_eval_cases(max_cases=n_eval, seed=seed)
    eval_sent_norms = {_norm_sent(c.sentence) for c in eval_cases}
    print(f"[data] Loaded {len(eval_cases)} SemCor eval cases")

    print("[data] Loading Brown + Project Gutenberg human sentences (excluding SemCor eval)...")
    corpus_sents = iter_human_corpus_sentences(
        sources=("brown", "gutenberg"),
        max_sentences=max_corpus_sentences,
        seed=seed,
    )

    # Filter out any sentence that overlaps with the SemCor eval set
    clean_corpus = [(s, spans) for s, spans in corpus_sents if _norm_sent(s) not in eval_sent_norms]
    print(f"[data] Clean non-overlapping corpus sentences: {len(clean_corpus):,}")

    # 1. Gather word occurrences for the sense index (balanced across lemmas)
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
            if len(index_occ) >= max_total_index_occ:
                break
        if len(index_occ) >= max_total_index_occ:
            break

    # Supplement with WordNet human-written dictionary examples for rare/literary lemmas
    wn_examples = _collect_wordnet_example_occurrences(lexicon, max_per_lemma=2)
    added_wn = 0
    for sent, sp in wn_examples:
        if _norm_sent(sent) in eval_sent_norms:
            continue
        if lemma_counts.get(sp.lemma, 0) >= 3:
            continue
        index_occ.append((sent, sp))
        lemma_counts[sp.lemma] = lemma_counts.get(sp.lemma, 0) + 1
        added_wn += 1

    indexed_lemmas = set(lemma_counts.keys())
    print(
        f"[data] Index occurrences: {len(index_occ):,} across {len(indexed_lemmas):,} unique lemmas "
        f"(+{added_wn:,} from WordNet examples)"
    )

    # 2. Gather cloze bridge calibration pairs (content words with both left & right context)
    bridge_occ: list[tuple[str, WordSpan]] = []
    seen_bridge_sents: set[str] = set()
    for sent, spans in clean_corpus:
        if sent in seen_bridge_sents:
            continue
        # Pick one mid-sentence content word per sentence for diverse bridge calibration
        mid_spans = [
            sp
            for sp in spans
            if sp.lemma in indexed_lemmas
            and sp.lemma not in STOP_LEMMAS
            and sp.start >= 8
            and (len(sent) - sp.end) >= 8
        ]
        if not mid_spans:
            continue
        chosen = mid_spans[len(mid_spans) // 2]
        bridge_occ.append((sent, chosen))
        seen_bridge_sents.add(sent)
        if len(bridge_occ) >= n_bridge_pairs:
            break

    print(f"[data] Bridge calibration pairs: {len(bridge_occ):,}")
    return lexicon, eval_cases, index_occ, bridge_occ, indexed_lemmas


def evaluate_layer(
    model_spec: ModelSpec,
    layer: int,
    whitening_mode: WhiteningMode,
    index_occ: list[tuple[str, WordSpan]],
    index_vecs: np.ndarray,
    bridge_word_vecs: np.ndarray,
    bridge_cloze_vecs: np.ndarray,
    eval_cases: list[SemCorEvalCase],
    eval_word_vecs: np.ndarray,
    eval_cloze_vecs: np.ndarray,
    lexicon: dict,
    indexed_lemmas: set[str],
) -> tuple[LayerMetrics, DirectionalSenseIndex, WhiteningTransform, ClozeBridge]:
    """Fit whitener, sense index, and cloze bridge at `layer`, then score both tasks."""
    # Fit whitener on a balanced sample of index activations
    whitener = WhiteningTransform(mode=whitening_mode, drop_top_k=5).fit(index_vecs)

    # Group raw vectors by lemma for sense clustering
    lemma_to_vecs: dict[str, list[np.ndarray]] = {}
    for (_, sp), vec in zip(index_occ, index_vecs):
        lemma_to_vecs.setdefault(sp.lemma, []).append(vec)
    lemma_to_pos = {lm: lexicon[lm].pos_tags for lm in lemma_to_vecs if lm in lexicon}

    sense_index = DirectionalSenseIndex.from_word_occurrences(
        lemma_to_vecs=lemma_to_vecs,
        lemma_to_pos=lemma_to_pos,
        whitener=whitener,
        max_senses_per_word=3,
        min_occurrences_for_split=6,
    )

    # Fit linear directional bridge: blank_cursor -> whitened observed-word space
    y_bridge_whitened = whitener.transform(bridge_word_vecs)
    bridge = ClozeBridge().fit(bridge_cloze_vecs, y_bridge_whitened)

    # Evaluate Task 1: Contextual Semantic Thesaurus
    q_word_whitened = whitener.transform(eval_word_vecs)
    t_n = 0
    t_hit5 = 0
    t_hit10 = 0
    t_mrr_sum = 0.0

    # Evaluate Task 2: Best Word (Fill-in-the-Blank)
    q_cloze_pred = bridge.project(eval_cloze_vecs)
    c_n = 0
    c_hit5 = 0
    c_hit10 = 0
    c_exact10 = 0
    c_mrr_sum = 0.0

    for idx, case in enumerate(eval_cases):
        gold_syns_in_idx = {g for g in case.gold_synonyms if g in indexed_lemmas}
        exclude = get_lemmas_for_word(case.target_word, case.wn_pos) | {case.target_lemma}

        if gold_syns_in_idx:
            t_n += 1
            res = sense_index.search(
                q_word_whitened[idx],
                top_k=20,
                exclude_lemmas=exclude,
                required_pos=case.wn_pos,
            )
            ranked = [r.lemma for r in res]
            first_rank = next((r_i + 1 for r_i, lm in enumerate(ranked) if lm in gold_syns_in_idx), None)
            if first_rank is not None:
                t_mrr_sum += 1.0 / first_rank
                if first_rank <= 5:
                    t_hit5 += 1
                if first_rank <= 10:
                    t_hit10 += 1

        # Cloze evaluation: credit exact original lemma OR any verified contextual synonym
        valid_cloze_targets = ({case.target_lemma} | set(case.gold_synonyms)) & indexed_lemmas
        if valid_cloze_targets:
            c_n += 1
            res_c = sense_index.search(
                q_cloze_pred[idx],
                top_k=20,
                required_pos=case.wn_pos,
            )
            ranked_c = [r.lemma for r in res_c]
            first_c = next((r_i + 1 for r_i, lm in enumerate(ranked_c) if lm in valid_cloze_targets), None)
            if first_c is not None:
                c_mrr_sum += 1.0 / first_c
                if first_c <= 5:
                    c_hit5 += 1
                if first_c <= 10:
                    c_hit10 += 1
            if case.target_lemma in ranked_c[:10]:
                c_exact10 += 1

    metrics = LayerMetrics(
        model_name=model_spec.name,
        model_id=model_spec.model_id,
        arch=model_spec.arch,
        layer=layer,
        whitening=whitening_mode,
        thesaurus_n=t_n,
        thesaurus_hit5=t_hit5 / max(t_n, 1),
        thesaurus_hit10=t_hit10 / max(t_n, 1),
        thesaurus_mrr20=t_mrr_sum / max(t_n, 1),
        cloze_n=c_n,
        cloze_hit5=c_hit5 / max(c_n, 1),
        cloze_hit10=c_hit10 / max(c_n, 1),
        cloze_mrr20=c_mrr_sum / max(c_n, 1),
        cloze_exact10=c_exact10 / max(c_n, 1),
        bridge_val_cos=bridge.val_cosine_,
    )
    return metrics, sense_index, whitener, bridge


def collect_showcase_examples(
    eval_cases: list[SemCorEvalCase],
    eval_word_vecs: np.ndarray,
    eval_cloze_vecs: np.ndarray,
    sense_index: DirectionalSenseIndex,
    whitener: WhiteningTransform,
    bridge: ClozeBridge,
    n_examples: int = 10,
) -> list[dict]:
    """Produce human-readable literary examples for qualitative inspection."""
    q_w = whitener.transform(eval_word_vecs)
    q_c = bridge.project(eval_cloze_vecs)
    out = []

    for idx, case in enumerate(eval_cases[:n_examples]):
        exclude = get_lemmas_for_word(case.target_word, case.wn_pos) | {case.target_lemma}
        thes = sense_index.search(q_w[idx], top_k=8, exclude_lemmas=exclude, required_pos=case.wn_pos)
        cloze = sense_index.search(q_c[idx], top_k=8, required_pos=case.wn_pos)
        cloze_mmr = sense_index.search(q_c[idx], top_k=8, required_pos=case.wn_pos, mmr_lambda=0.65)

        highlighted = (
            case.sentence[: case.span_start]
            + f"**[{case.target_word}]**"
            + case.sentence[case.span_end :]
        )
        blanked = case.sentence[: case.span_start] + "____" + case.sentence[case.span_end :]

        out.append(
            {
                "highlighted": highlighted,
                "blanked": blanked,
                "target": case.target_word,
                "ptb_tag": case.ptb_tag,
                "sense": f"{case.synset_name}: {case.definition}",
                "gold_synonyms": list(case.gold_synonyms[:8]),
                "thesaurus_top8": [
                    f"{inflect_to_match(r.lemma, case.target_word, case.ptb_tag)} ({r.score:.2f})"
                    for r in thes
                ],
                "cloze_top8": [
                    f"{inflect_to_match(r.lemma, case.target_word, case.ptb_tag)} ({r.score:.2f})"
                    for r in cloze
                ],
                "cloze_mmr_top8": [
                    f"{inflect_to_match(r.lemma, case.target_word, case.ptb_tag)} ({r.score:.2f})"
                    for r in cloze_mmr
                ],
            }
        )
    return out


def run_benchmark(args: argparse.Namespace) -> None:
    lexicon, eval_cases, index_occ, bridge_occ, indexed_lemmas = prepare_datasets(
        n_eval=args.n_eval,
        max_corpus_sentences=args.max_corpus_sentences,
        max_total_index_occ=args.max_index_occ,
        n_bridge_pairs=args.n_bridge_pairs,
    )

    index_queries = [ExtractionQuery(s, sp.start, sp.end, mode="word") for s, sp in index_occ]
    bridge_word_queries = [ExtractionQuery(s, sp.start, sp.end, mode="word") for s, sp in bridge_occ]
    bridge_cloze_queries = [ExtractionQuery(s, sp.start, sp.end, mode="cloze") for s, sp in bridge_occ]
    eval_word_queries = [ExtractionQuery(c.sentence, c.span_start, c.span_end, mode="word") for c in eval_cases]
    eval_cloze_queries = [ExtractionQuery(c.sentence, c.span_start, c.span_end, mode="cloze") for c in eval_cases]

    models_to_run = list(DEFAULT_MODELS)
    if args.include_no_echo_ablation:
        models_to_run.append(
            ModelSpec(
                name="Qwen2.5-0.5B (no-echo ablation)",
                model_id="Qwen/Qwen2.5-0.5B",
                arch="causal",
                layers=(12, 15),
                use_echo_for_causal=False,
            )
        )

    all_metrics: list[LayerMetrics] = []
    showcases: dict[str, list[dict]] = {}

    for spec in models_to_run:
        print(f"\n{'=' * 72}")
        print(f"[model] Loading truncated {spec.name} ({spec.model_id}) up to layer {max(spec.layers)}")
        t_start = time.perf_counter()
        extractor = TruncatedMiddleLayerExtractor(
            model_id=spec.model_id,
            max_layer=max(spec.layers),
            arch=spec.arch,
            device="cuda",
            use_echo_for_causal=spec.use_echo_for_causal,
        )
        print(
            f"[model] Loaded {extractor.max_layer}/{extractor.total_layers} layers "
            f"(dim={extractor.hidden_size}) on {extractor.device} ({extractor.dtype}) "
            f"in {time.perf_counter() - t_start:.1f}s"
        )

        # Single multi-layer GPU sweep for all datasets
        t_ext = time.perf_counter()
        idx_by_l = extractor.extract_layers(index_queries, spec.layers, batch_size=args.batch_size)
        bw_by_l = extractor.extract_layers(bridge_word_queries, spec.layers, batch_size=args.batch_size)
        bc_by_l = extractor.extract_layers(bridge_cloze_queries, spec.layers, batch_size=args.batch_size)
        ew_by_l = extractor.extract_layers(eval_word_queries, spec.layers, batch_size=args.batch_size)
        ec_by_l = extractor.extract_layers(eval_cloze_queries, spec.layers, batch_size=args.batch_size)
        print(f"[model] Extracted all activations across {len(spec.layers)} layers in {time.perf_counter() - t_ext:.1f}s")

        best_thes_layer = spec.layers[0]
        best_thes_mrr = -1.0
        best_cloze_layer = spec.layers[-1]
        best_cloze_mrr = -1.0

        # Sweep layers with default all_but_top whitening
        for lyr in spec.layers:
            m, _, _, _ = evaluate_layer(
                spec,
                lyr,
                "all_but_top",
                index_occ,
                idx_by_l[lyr],
                bw_by_l[lyr],
                bc_by_l[lyr],
                eval_cases,
                ew_by_l[lyr],
                ec_by_l[lyr],
                lexicon,
                indexed_lemmas,
            )
            all_metrics.append(m)
            print(
                f"  L{lyr:02d} [all_but_top] | Thes Hit@5={m.thesaurus_hit5:.3f} Hit@10={m.thesaurus_hit10:.3f} "
                f"MRR={m.thesaurus_mrr20:.3f} | Cloze Hit@5={m.cloze_hit5:.3f} Hit@10={m.cloze_hit10:.3f} "
                f"Exact@10={m.cloze_exact10:.3f} MRR={m.cloze_mrr20:.3f} (bridge cos={m.bridge_val_cos:.3f})"
            )
            if m.thesaurus_mrr20 > best_thes_mrr:
                best_thes_mrr = m.thesaurus_mrr20
                best_thes_layer = lyr
            if m.cloze_mrr20 > best_cloze_mrr:
                best_cloze_mrr = m.cloze_mrr20
                best_cloze_layer = lyr

        # Compare whitening modes on this model's best thesaurus layer, AND test cross-layer Cloze Bridge
        # (tapping best_cloze_layer for blank cursor -> projecting into best_thes_layer word space!)
        best_w_mode: WhiteningMode = "all_but_top"
        best_w_mrr = -1.0
        best_bundle = None

        for w_mode in ("none", "center", "all_but_top", "zca"):
            m, s_idx, whit, br = evaluate_layer(
                spec,
                best_thes_layer,
                w_mode,
                index_occ,
                idx_by_l[best_thes_layer],
                bw_by_l[best_thes_layer],
                bc_by_l[best_cloze_layer],
                eval_cases,
                ew_by_l[best_thes_layer],
                ec_by_l[best_cloze_layer],
                lexicon,
                indexed_lemmas,
            )
            m.model_name = (
                f"{spec.name} [L{best_thes_layer}/L{best_cloze_layer}]"
                if best_cloze_layer != best_thes_layer
                else spec.name
            )
            all_metrics.append(m)
            print(
                f"  L{best_thes_layer:02d}->L{best_cloze_layer:02d} [{w_mode:11s}] | "
                f"Thes Hit@5={m.thesaurus_hit5:.3f} Hit@10={m.thesaurus_hit10:.3f} MRR={m.thesaurus_mrr20:.3f} | "
                f"Cross-Cloze Hit@5={m.cloze_hit5:.3f} Hit@10={m.cloze_hit10:.3f} "
                f"Exact@10={m.cloze_exact10:.3f} MRR={m.cloze_mrr20:.3f} (bridge cos={m.bridge_val_cos:.3f})"
            )
            comb = m.thesaurus_mrr20 + m.cloze_mrr20
            if comb > best_w_mrr or best_bundle is None:
                best_w_mrr = comb
                best_w_mode = w_mode
                best_bundle = (m, s_idx, whit, br)

        # Measure realistic single-query CPU FP32 baseline latency on best thesaurus layer
        sample_para = (
            "Emma Woodhouse, handsome, clever, and rich, with a comfortable home and happy "
            "disposition, seemed to unite some of the best blessings of existence; and had lived "
            "nearly twenty-one years in the world with very little to distress or vex her. "
            "She was the youngest of the two daughters of a most affectionate, indulgent father; "
            "and had, in consequence of her sister's marriage, been mistress of his house from a "
            "very early period. Her mother had died too long ago for her to have more than an "
            "indistinct remembrance of her caresses."
        )
        t_word = "distress"
        t_pos = sample_para.index(t_word)
        sample_q = ExtractionQuery(
            sentence=sample_para,
            span_start=t_pos,
            span_end=t_pos + len(t_word),
            mode="word",
        )
        cpu_ms = extractor.benchmark_single_query_cpu_ms(sample_q, layer=best_thes_layer)
        print(f"  [CPU baseline FP32] L{best_thes_layer:02d} single-query latency: {cpu_ms:.1f} ms")
        assert best_bundle is not None
        best_m, best_s_idx, best_whit, best_br = best_bundle
        best_m.cpu_ms_fp32 = cpu_ms

        showcases[f"{best_m.model_name} ({best_w_mode})"] = collect_showcase_examples(
            eval_cases,
            ew_by_l[best_thes_layer],
            ec_by_l[best_cloze_layer],
            best_s_idx,
            best_whit,
            best_br,
            n_examples=10,
        )

        # Free VRAM before loading next backbone
        del extractor, idx_by_l, bw_by_l, bc_by_l, ew_by_l, ec_by_l, best_bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Persist structured JSON + human-readable Markdown report
    out_dir = Path("data/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase1_results.json").write_text(
        json.dumps(
            {
                "metrics": [asdict(m) for m in all_metrics],
                "showcases": showcases,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# Phase 1 Benchmark Results",
        "",
        "All metrics measured on held-out SemCor human sentences with zero token generation.",
        "",
        "| Model | Layer | Whitening | Thes Hit@5 | Thes Hit@10 | Thes MRR@20 | Cloze Hit@5 | Cloze Hit@10 | Cloze Exact@10 | Cloze MRR@20 | Bridge Cos | CPU FP32 (ms) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in all_metrics:
        cpu_str = f"{m.cpu_ms_fp32:.0f}" if m.cpu_ms_fp32 is not None else "—"
        md_lines.append(
            f"| {m.model_name} | L{m.layer} | `{m.whitening}` | "
            f"{m.thesaurus_hit5:.3f} | {m.thesaurus_hit10:.3f} | {m.thesaurus_mrr20:.3f} | "
            f"{m.cloze_hit5:.3f} | {m.cloze_hit10:.3f} | {m.cloze_exact10:.3f} | "
            f"{m.cloze_mrr20:.3f} | {m.bridge_val_cos:.3f} | {cpu_str} |"
        )

    md_lines.append("")
    md_lines.append("## Qualitative Human-Prose Showcase")
    for label, items in showcases.items():
        md_lines.append(f"\n### {label}\n")
        for i, ex in enumerate(items[:6], start=1):
            md_lines.append(f"**{i}.** {ex['highlighted']}")
            md_lines.append(f"- *Sense*: `{ex['sense']}` | *WordNet synonyms*: {', '.join(ex['gold_synonyms'])}")
            md_lines.append(f"- *Thesaurus top 8*: {', '.join(ex['thesaurus_top8'])}")
            md_lines.append(f"- *Best-word (blank) top 8*: {', '.join(ex['cloze_top8'])}")
            md_lines.append(f"- *Best-word (MMR diverse) top 8*: {', '.join(ex['cloze_mmr_top8'])}")
            md_lines.append("")

    report_path = out_dir / "phase1_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n[done] Wrote benchmark report to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 non-generative middle-layer benchmark.")
    parser.add_argument("--n-eval", type=int, default=250)
    parser.add_argument("--max-corpus-sentences", type=int, default=25000)
    parser.add_argument("--max-index-occ", type=int, default=35000)
    parser.add_argument("--n-bridge-pairs", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--include-no-echo-ablation", action="store_true", default=True)
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
