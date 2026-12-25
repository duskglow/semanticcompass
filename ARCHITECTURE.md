# Architecture: Non-Generative Middle-Layer Directional Analysis

This document explains how `llm-writing-tools` works internally so writers and developers can audit every step of the pipeline.

## Architectural Guarantee: Zero Token Generation

A standard generative LLM executes two parts:
1. **Transformer Trunk** (layers $0 \dots N$): builds contextual hidden-state vectors $h^{(\ell)}_i \in \mathbb{R}^d$ for each token position $i$.
2. **Language Modeling Head** ($W_U \in \mathbb{R}^{|V| \times d}$) + **Autoregressive Sampling Loop**: projects the final layer to vocabulary probabilities and samples new tokens one by one.

In `llm-writing-tools`, we **physically remove** both the upper layers ($L+1 \dots N$) and the language-modeling head ($W_U$). The runtime engine executes a single forward pass up to middle layer $L$ (typically 50%–65% of model depth, where contextual lexical meaning peaks before late layers specialize in next-token prediction).

## 1. Contextual Semantic Thesaurus

Given a paragraph $P$ and a highlighted word span $(s_0, s_1)$:
1. **Full Context in One Pass**:
   - Bidirectional backbones (e.g., ModernBERT) attend left and right natively.
   - Causal backbones (e.g., Qwen2.5) use **Echo Framing** (`P + "\n\n" + P[:s1]`), so the highlighted word in the second copy attends backward over the entire passage (including all words after it) in a single non-generative forward pass.
2. **Anisotropy Removal (Whitening)**:
   - Raw transformer activations lie inside a narrow cone. We apply an offline-calibrated centering + principal-component removal / regularized ZCA transform $T$ and L2-normalize.
3. **Sense-Aware Directional Search**:
   - We compute cosine similarity against an offline index of clean English words (from WordNet), where each polysemous word is represented by 1–4 contextual sense centroids extracted from public-domain human literature (Project Gutenberg, Brown Corpus).
   - We exclude the target word's own lemma, match part of speech, and inflect the chosen lemma (via `lemminflect`) to match the writer's exact tense, number, and capitalization.

## 2. "What Is the Best Word?" (Fill-in-the-Blank)

Given a paragraph $P$ with a missing word blank `____`:
1. Extract the middle-layer activation $h^{(L)}_{\text{cursor}}$ at the blank slot (at `[MASK]` for bidirectional models, or at the final prefix token of an echo-framed passage for causal models).
2. Map $h^{(L)}_{\text{cursor}}$ from predictive/slot space into observed-word semantic space via a lightweight offline-fitted linear ridge projection:
   $$\hat{h}_{\text{word}} = \text{norm}\bigl(h^{(L)}_{\text{cursor}}\, W_{\text{bridge}} + b\bigr)$$
3. Optionally shift $\hat{h}_{\text{word}}$ toward a writer-provided "vibe" word vector, then search the exact same sense-aware vocabulary index using directional cosine similarity (with optional MMR diversification for open-ended blanks).
