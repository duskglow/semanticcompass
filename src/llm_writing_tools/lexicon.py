"""Curated English lexicon, metadata, antonyms, and grammatical inflection matching.

Built exclusively from WordNet (human-curated lexical database) and wordfreq
frequency ranks, with runtime inflection via lemminflect so suggested words
match the writer's exact tense, number, and capitalization.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lemminflect

# Very common function/auxiliary words that rarely make useful thesaurus targets
STOP_LEMMAS = frozenset(
    {
        "be",
        "have",
        "do",
        "say",
        "get",
        "make",
        "go",
        "take",
        "come",
        "see",
        "know",
        "give",
        "use",
        "find",
        "tell",
        "ask",
        "work",
        "seem",
        "feel",
        "try",
        "leave",
        "call",
        "not",
        "also",
        "very",
        "just",
        "only",
        "now",
        "then",
        "more",
        "most",
        "well",
        "here",
        "there",
        "even",
        "still",
        "too",
        "much",
        "many",
        "other",
        "such",
        "own",
        "same",
        "thing",
        "time",
        "way",
        "day",
        "man",
        "year",
    }
)


def zipf_to_rarity_tier(zipf: float) -> str:
    """Categorize Zipf frequency into writer-friendly rarity tiers."""
    if zipf >= 4.6:
        return "common"
    if zipf >= 3.5:
        return "standard"
    if zipf >= 2.5:
        return "literary"
    return "rare"


@dataclass(frozen=True)
class LexiconEntry:
    """Metadata for a single clean English lemma."""

    lemma: str
    pos_tags: tuple[str, ...]  # Subset of ('n', 'v', 'a', 'r')
    zipf: float  # Word frequency on Zipf scale (~1.0 rare .. ~6.5 very common)
    rarity: str  # 'common' | 'standard' | 'literary' | 'rare'
    gloss: str  # Short primary WordNet definition
    antonyms: tuple[str, ...] = ()  # Direct WordNet antonym lemmas


def build_wordnet_lexicon(
    min_zipf: float = 1.8,
    max_words: int | None = None,
) -> dict[str, LexiconEntry]:
    """Build a curated dictionary of single-word English content lemmas from WordNet.

    Extracts POS tags, Zipf frequency, writer rarity tier, concise gloss, and
    direct WordNet antonyms (including satellite/similar-to antonym propagation
    so e.g. 'cold' knows 'warm'/'hot' and 'bright' knows 'dark'/'dim').
    """
    from nltk.corpus import wordnet as wn
    from wordfreq import zipf_frequency

    from llm_writing_tools.corpora import ensure_nltk_corpora

    ensure_nltk_corpora()
    pos_map: dict[str, set[str]] = {}
    gloss_map: dict[str, str] = {}
    antonym_map: dict[str, set[str]] = {}

    for synset in wn.all_synsets():
        pos = synset.pos()
        if pos == "s":  # Adjective satellite -> adjective
            pos = "a"
        if pos not in ("n", "v", "a", "r"):
            continue
        gloss = synset.definition()
        syn_lemmas = synset.lemmas()

        for lemma_obj in syn_lemmas:
            name = lemma_obj.name().lower()
            if "_" in name or "-" in name or len(name) < 2 or not name.isalpha() or not name.isascii():
                continue
            pos_map.setdefault(name, set()).add(pos)
            if name not in gloss_map:
                gloss_map[name] = gloss

            # Collect direct antonyms + head-synset antonyms (important for adjectives)
            for ant in lemma_obj.antonyms():
                ant_name = ant.name().lower()
                if "_" not in ant_name and "-" not in ant_name and ant_name.isalpha() and ant_name != name:
                    antonym_map.setdefault(name, set()).add(ant_name)
                    antonym_map.setdefault(ant_name, set()).add(name)
                    # Also include direct synonyms of the antonym's synset for clean antonym suppression
                    for ant_peer in ant.synset().lemmas():
                        peer_name = ant_peer.name().lower()
                        if (
                            "_" not in peer_name
                            and "-" not in peer_name
                            and peer_name.isalpha()
                            and peer_name != name
                        ):
                            antonym_map.setdefault(name, set()).add(peer_name)

        # Propagate head-adjective antonyms to satellite adjectives (e.g. 'hot' <-> 'cold'/'cool')
        if synset.pos() == "s":
            for head_syn in synset.similar_tos():
                head_ants: set[str] = set()
                for hl in head_syn.lemmas():
                    for ant in hl.antonyms():
                        an = ant.name().lower()
                        if "_" not in an and "-" not in an and an.isalpha():
                            head_ants.add(an)
                if head_ants:
                    for lemma_obj in syn_lemmas:
                        name = lemma_obj.name().lower()
                        if name in pos_map:
                            for an in head_ants:
                                if an != name:
                                    antonym_map.setdefault(name, set()).add(an)

    entries: list[LexiconEntry] = []
    for lemma, poses in pos_map.items():
        z = float(zipf_frequency(lemma, "en"))
        if z < min_zipf:
            continue
        ants = tuple(sorted(a for a in antonym_map.get(lemma, ()) if a in pos_map))
        entries.append(
            LexiconEntry(
                lemma=lemma,
                pos_tags=tuple(sorted(poses)),
                zipf=round(z, 2),
                rarity=zipf_to_rarity_tier(z),
                gloss=gloss_map.get(lemma, ""),
                antonyms=ants,
            )
        )

    entries.sort(key=lambda e: e.zipf, reverse=True)
    if max_words is not None:
        entries = entries[:max_words]

    return {e.lemma: e for e in entries}


def save_lexicon(lexicon: dict[str, LexiconEntry], path: Path) -> None:
    """Persist curated lexicon metadata to compact JSON (removes runtime NLTK dependency)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {lemma: asdict(entry) for lemma, entry in lexicon.items()}
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def load_lexicon(path: Path) -> dict[str, LexiconEntry]:
    """Load prebuilt lexicon metadata from JSON without touching NLTK/WordNet."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        lemma: LexiconEntry(
            lemma=d["lemma"],
            pos_tags=tuple(d["pos_tags"]),
            zipf=float(d["zipf"]),
            rarity=d["rarity"],
            gloss=d["gloss"],
            antonyms=tuple(d.get("antonyms", ())),
        )
        for lemma, d in raw.items()
    }


def match_capitalization(word: str, template: str) -> str:
    """Match capitalization style of `template` (UPPER, Title, or lower)."""
    if not template or not word:
        return word
    if template.isupper() and len(template) > 1:
        return word.upper()
    if template[0].isupper():
        return word[0].upper() + word[1:]
    return word


def inflect_to_match(
    candidate_lemma: str,
    target_word: str,
    target_ptb_tag: str | None = None,
) -> str:
    """Inflect a candidate lemma to match the target word's grammatical form and casing.

    Example:
        inflect_to_match("dash", "Sprinted", "VBD") -> "Dashed"
        inflect_to_match("shadow", "clouds", "NNS") -> "shadows"
    """
    inflected = candidate_lemma
    if target_ptb_tag and target_ptb_tag in (
        "NNS",
        "VBD",
        "VBG",
        "VBN",
        "VBP",
        "VBZ",
        "JJR",
        "JJS",
        "RBR",
        "RBS",
    ):
        forms = lemminflect.getInflection(candidate_lemma, tag=target_ptb_tag)
        if forms:
            inflected = forms[0]
    return match_capitalization(inflected, target_word)


def get_lemmas_for_word(word: str, wn_pos: str | None = None, use_wordnet: bool = True) -> set[str]:
    """Return candidate base lemmas and inflections for an English word (for self-exclusion)."""
    low = word.lower()
    out = {low}
    if use_wordnet:
        from nltk.corpus import wordnet as wn

        poses = (wn_pos,) if wn_pos in ("n", "v", "a", "r") else ("n", "v", "a", "r")
        for p in poses:
            m = wn.morphy(low, p)
            if m:
                out.add(m.lower())
    for forms in lemminflect.getAllLemmas(low).values():
        for f in forms:
            out.add(f.lower())
    # Also exclude inflections of each base lemma (e.g. 'banks' when querying 'bank')
    extra: set[str] = set()
    for base in out:
        for infl_forms in lemminflect.getAllInflections(base).values():
            for inf in infl_forms:
                extra.add(inf.lower())
    out |= extra
    return out
