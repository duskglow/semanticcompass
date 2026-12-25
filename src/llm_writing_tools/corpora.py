"""Strictly public-domain and open-licensed human prose corpora via NLTK.

Data provenance guarantee:
Every sentence loaded by this module comes from human-written, public-domain
or open-licensed linguistic corpora (Project Gutenberg, Brown Corpus, SemCor,
and WordNet). Zero AI-generated text is used anywhere in indexing, calibration,
or evaluation.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import nltk
from nltk.corpus import brown, gutenberg, semcor
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

NLTK_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "nltk_data"


def _resolve_nltk_runtime_dir() -> Path:
    """Return a runtime NLTK data directory safe for NLTK 3.10+ pathsec on Windows OneDrive.

    OneDrive-synced directories on Windows report `st_nlink > 1` on synced files,
    which NLTK 3.10.4's `pathsec` rejects. When detected, we mirror the already-cached
    corpora to a local temp directory outside OneDrive.
    """
    probe = NLTK_DATA_DIR / "corpora" / "wordnet.zip"
    if not probe.exists():
        probe = NLTK_DATA_DIR / "corpora" / "wordnet" / "lexnames"
    if probe.exists():
        try:
            if os.lstat(probe).st_nlink > 1:
                local_dir = Path(tempfile.gettempdir()) / "llm_writing_tools_nltk_data"
                if not (local_dir / "corpora" / "brown").exists():
                    shutil.copytree(NLTK_DATA_DIR, local_dir, dirs_exist_ok=True)
                return local_dir
        except OSError:
            pass
    return NLTK_DATA_DIR


def _activate_nltk_path() -> Path:
    runtime_dir = _resolve_nltk_runtime_dir()
    if str(runtime_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(runtime_dir))
    return runtime_dir


_activate_nltk_path()


REQUIRED_NLTK_PACKAGES = (
    "wordnet",
    "omw-1.4",
    "semcor",
    "brown",
    "gutenberg",
    "punkt_tab",
    "averaged_perceptron_tagger_eng",
)

# Simple punctuation detokenizer for NLTK word-tokenized corpora
_NO_SPACE_BEFORE = re.compile(r"\s+([.,!?;:%\)\]\}'’”])")
_NO_SPACE_AFTER = re.compile(r"([\(\[\{‘“])\s+")
_CONTRACTION_SPACE = re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)
_DOUBLE_QUOTE_PAIR = re.compile(r"``\s*(.*?)\s*''")

# Function/light words that writers do not look up in a semantic thesaurus
_EVAL_STOP_LEMMAS = frozenset(
    {
        "be", "have", "do", "say", "get", "make", "go", "take", "come", "see",
        "know", "give", "use", "find", "tell", "ask", "seem", "feel", "try",
        "leave", "call", "keep", "let", "put", "set", "become", "bring", "begin",
        "not", "also", "very", "just", "only", "now", "then", "more", "most",
        "well", "here", "there", "even", "still", "too", "much", "many", "other",
        "such", "own", "same", "thing", "time", "way", "day", "man", "year",
        "one", "two", "three", "first", "last", "new", "good", "old", "big",
        "little", "long", "great", "right", "back", "down", "out", "up", "off",
        "over", "again", "away", "never", "always", "often", "ever", "already",
        "yet", "almost", "enough", "quite", "rather", "perhaps", "maybe", "really",
        "actually", "probably", "soon", "once", "ago", "far", "near", "so", "as",
    }
)


@dataclass(frozen=True)
class WordSpan:
    """A single word occurrence with exact character offsets inside a sentence."""

    text: str
    start: int
    end: int
    ptb_tag: str
    lemma: str
    wn_pos: str  # 'n', 'v', 'a', 'r'


@dataclass(frozen=True)
class SemCorEvalCase:
    """A real human sentence from SemCor with a linguist-verified WordNet sense."""

    sentence: str
    target_word: str
    span_start: int
    span_end: int
    ptb_tag: str
    wn_pos: str
    target_lemma: str
    synset_name: str
    definition: str
    gold_synonyms: tuple[str, ...]  # Other lemmas in the same (or similar-to) synset


def ensure_nltk_corpora(quiet: bool = True) -> None:
    """Download required public-domain NLTK corpora into project-local data/raw/nltk_data."""
    NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
    runtime_dir = _activate_nltk_path()
    for pkg in REQUIRED_NLTK_PACKAGES:
        # Check both unzipped directories and .zip archives to avoid redundant network calls
        if pkg == "averaged_perceptron_tagger_eng":
            prefix = "taggers"
        elif pkg == "punkt_tab":
            prefix = "tokenizers"
        else:
            prefix = "corpora"
        found = False
        for suffix in ("", ".zip"):
            try:
                nltk.data.find(f"{prefix}/{pkg}{suffix}")
                found = True
                break
            except LookupError:
                continue
        if not found:
            nltk.download(pkg, download_dir=str(runtime_dir), quiet=quiet)


def ptb_to_wn_pos(ptb_tag: str) -> str | None:
    """Map a Penn Treebank POS tag to a WordNet POS code ('n', 'v', 'a', 'r')."""
    if not ptb_tag:
        return None
    if ptb_tag.startswith("NN"):
        return "n"
    if ptb_tag.startswith("VB"):
        return "v"
    if ptb_tag.startswith("JJ"):
        return "a"
    if ptb_tag.startswith("RB"):
        return "r"
    return None


def _reconstruct_sentence_with_spans(
    tokens: list[str],
) -> tuple[str, list[tuple[int, int]]]:
    """Reconstruct natural English text from token list while tracking exact char spans."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    in_open_quote = False

    for idx, raw_tok in enumerate(tokens):
        tok = '"' if raw_tok in ("``", "''") else raw_tok
        needs_space = idx > 0

        if tok in (".", ",", "!", "?", ";", ":", "%", ")", "]", "}", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m"):
            needs_space = False
        elif tok == '"':
            if in_open_quote:
                needs_space = False
                in_open_quote = False
            else:
                in_open_quote = True
        elif idx > 0 and parts and parts[-1] in ("(", "[", "{", "`") or idx > 0 and parts and parts[-1] == '"' and in_open_quote:
            needs_space = False

        if needs_space:
            parts.append(" ")
            cursor += 1

        start = cursor
        parts.append(tok)
        cursor += len(tok)
        spans.append((start, cursor))

    return "".join(parts), spans


def _is_clean_english_word(token: str) -> bool:
    """Return True for purely alphabetic words of length >= 2."""
    return len(token) >= 2 and token.isalpha() and token.isascii()


def _synset_synonyms(synset, exclude_lemma: str) -> tuple[str, ...]:
    """Collect single-word human-verified synonyms from a WordNet synset + similar_tos."""
    candidates: set[str] = set()
    excl = exclude_lemma.lower()

    for lemma_obj in synset.lemmas():
        name = lemma_obj.name().lower()
        if "_" not in name and "-" not in name and name.isalpha() and name != excl:
            candidates.add(name)

    # For adjectives, WordNet links close contextual synonyms via similar_tos()
    for sim_syn in synset.similar_tos():
        for lemma_obj in sim_syn.lemmas():
            name = lemma_obj.name().lower()
            if "_" not in name and "-" not in name and name.isalpha() and name != excl:
                candidates.add(name)

    return tuple(sorted(candidates))


def load_semcor_eval_cases(
    max_cases: int = 300,
    min_sentence_words: int = 10,
    max_sentence_words: int = 45,
    seed: int = 42,
) -> list[SemCorEvalCase]:
    """Load real human sentences from SemCor with verified WordNet contextual synonyms.

    Filters to cases where:
    - The target word is a single alphabetic content word (noun, verb, adj, adv).
    - The linguist-annotated WordNet synset has at least one other single-word synonym.
    - The target word is not at the very beginning or end (so both left & right context exist).
    """
    ensure_nltk_corpora()
    cases: list[SemCorEvalCase] = []

    for tagged_sent in semcor.tagged_sents(tag="both"):
        tokens: list[str] = []
        # Map token index -> (ptb_tag, lemma_obj)
        annotations: dict[int, tuple[str, object]] = {}

        for node in tagged_sent:
            if not isinstance(node, nltk.Tree):
                continue
            label = node.label()
            leaves = node.leaves()
            if not leaves:
                continue

            if isinstance(label, nltk.corpus.reader.wordnet.Lemma):
                # Multi-word or single-word sense-annotated subtree
                if len(leaves) == 1:
                    # Extract nested POS tree if present
                    ptb_tag = ""
                    if len(node) == 1 and isinstance(node[0], nltk.Tree):
                        ptb_tag = str(node[0].label())
                    annotations[len(tokens)] = (ptb_tag, label)
                tokens.extend(leaves)
            else:
                tokens.extend(leaves)

        if not (min_sentence_words <= len(tokens) <= max_sentence_words):
            continue

        sentence, spans = _reconstruct_sentence_with_spans(tokens)
        if len(sentence) > 320:
            continue

        for tok_idx, (ptb_tag, lemma_obj) in annotations.items():
            # Require at least 2 tokens of left context and 2 tokens of right context
            if tok_idx < 2 or tok_idx > len(tokens) - 3:
                continue

            word = tokens[tok_idx]
            if not _is_clean_english_word(word) or word[0].isupper():
                continue

            wn_pos = ptb_to_wn_pos(ptb_tag)
            if wn_pos is None:
                continue

            synset = lemma_obj.synset()
            target_lemma = lemma_obj.name().lower()
            if "_" in target_lemma or not target_lemma.isalpha() or len(target_lemma) < 3:
                continue
            if target_lemma in _EVAL_STOP_LEMMAS:
                continue
            if zipf_frequency(target_lemma, "en") < 3.2:
                continue

            gold = _synset_synonyms(synset, exclude_lemma=target_lemma)
            # Exclude trivial stop-word synonyms and ultra-rare spelling variants
            gold = tuple(
                g
                for g in gold
                if g not in _EVAL_STOP_LEMMAS
                and len(g) >= 3
                and zipf_frequency(g, "en") >= 2.6
            )
            if not gold:
                continue

            start, end = spans[tok_idx]
            if sentence[start:end] != word:
                continue

            cases.append(
                SemCorEvalCase(
                    sentence=sentence,
                    target_word=word,
                    span_start=start,
                    span_end=end,
                    ptb_tag=ptb_tag,
                    wn_pos=wn_pos,
                    target_lemma=target_lemma,
                    synset_name=synset.name(),
                    definition=synset.definition(),
                    gold_synonyms=gold,
                )
            )

    rng = random.Random(seed)
    rng.shuffle(cases)
    # Deduplicate by (sentence, span_start) and balance slightly so no single word dominates
    selected: list[SemCorEvalCase] = []
    lemma_counts: dict[str, int] = {}
    seen_sent_ids: set[str] = set()

    for case in cases:
        if case.sentence in seen_sent_ids:
            continue
        if lemma_counts.get(case.target_lemma, 0) >= 3:
            continue
        selected.append(case)
        seen_sent_ids.add(case.sentence)
        lemma_counts[case.target_lemma] = lemma_counts.get(case.target_lemma, 0) + 1
        if len(selected) >= max_cases:
            break

    return selected


def iter_human_corpus_sentences(
    sources: tuple[str, ...] = ("brown", "gutenberg"),
    min_words: int = 8,
    max_words: int = 45,
    max_sentences: int | None = None,
    seed: int = 42,
) -> list[tuple[str, list[WordSpan]]]:
    """Load human-written sentences with POS-tagged word spans from Brown & Gutenberg.

    Returns a shuffled list of `(sentence_text, word_spans)` tuples where each
    `WordSpan` is a clean alphabetic content word (noun/verb/adj/adv) with exact
    character offsets inside `sentence_text`.
    """
    ensure_nltk_corpora()
    raw_tagged: list[list[tuple[str, str]]] = []

    if "brown" in sources:
        for sent in brown.tagged_sents():
            if min_words <= len(sent) <= max_words:
                # Strip Brown '-HL'/'-TL'/'-NC' suffixes so tags match PTB prefixes cleanly
                cleaned = [(w, t.split("-")[0]) for w, t in sent]
                raw_tagged.append(cleaned)

    if "gutenberg" in sources:
        # Take clean literary prose novels/essays from NLTK Gutenberg
        prose_files = [
            "austen-emma.txt",
            "austen-persuasion.txt",
            "austen-sense.txt",
            "bryant-stories.txt",
            "burgess-busterbrown.txt",
            "carroll-alice.txt",
            "chesterton-ball.txt",
            "chesterton-brown.txt",
            "chesterton-thursday.txt",
            "edgeworth-parents.txt",
            "melville-moby_dick.txt",
            "milton-paradise.txt",
        ]
        gutenberg_sents: list[list[str]] = []
        for fid in prose_files:
            for sent in gutenberg.sents(fid):
                if min_words <= len(sent) <= max_words:
                    gutenberg_sents.append(sent)

        rng = random.Random(seed)
        rng.shuffle(gutenberg_sents)
        if max_sentences is not None:
            # Cap tagging work proportionally when caller only needs a subset
            gutenberg_sents = gutenberg_sents[: max_sentences]

        raw_tagged.extend(nltk.pos_tag_sents(gutenberg_sents))

    rng = random.Random(seed)
    rng.shuffle(raw_tagged)

    results: list[tuple[str, list[WordSpan]]] = []
    for tagged_sent in raw_tagged:
        tokens = [w for w, _ in tagged_sent]
        sentence, spans = _reconstruct_sentence_with_spans(tokens)
        if len(sentence) > 320:
            continue

        word_spans: list[WordSpan] = []
        for idx, (word, ptb_tag) in enumerate(tagged_sent):
            if not _is_clean_english_word(word):
                continue
            # Skip likely proper nouns mid-sentence
            if idx > 0 and word[0].isupper():
                continue
            wn_pos = ptb_to_wn_pos(ptb_tag)
            if wn_pos is None:
                continue
            lemma = wn.morphy(word.lower(), wn_pos) or word.lower()
            if not _is_clean_english_word(lemma):
                continue
            start, end = spans[idx]
            if sentence[start:end] != word:
                continue
            word_spans.append(
                WordSpan(
                    text=word,
                    start=start,
                    end=end,
                    ptb_tag=ptb_tag,
                    lemma=lemma,
                    wn_pos=wn_pos,
                )
            )

        if word_spans:
            results.append((sentence, word_spans))
            if max_sentences is not None and len(results) >= max_sentences:
                break

    return results


def iter_word_occurrences(
    sentences: Iterable[tuple[str, list[WordSpan]]],
    allowed_lemmas: set[str] | None = None,
) -> Iterable[tuple[str, WordSpan]]:
    """Flatten `(sentence, word_spans)` into `(sentence, span)` pairs."""
    for sentence, spans in sentences:
        for span in spans:
            if allowed_lemmas is not None and span.lemma not in allowed_lemmas:
                continue
            yield sentence, span
