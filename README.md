# Semantic Compass (`llm-writing-tools`)

A transparent, open-source writing assistant that harnesses the middle-layer semantic geometry of small open-weight language models **with zero token generation**.

## Architectural Guarantee: Zero Token Generation

Writers rightly distrust generative AI tools that try to rewrite their voice or invent prose. Every layer of this codebase is built to be audited:

1. **Physically stripped output heads**: Before export to ONNX, the upper transformer blocks and language-modeling output heads (`lm_head`, `decoder`, MLM heads) are **physically deleted**. Automated graph audits (`scripts/export_onnx.py`) and runtime tests (`tests/test_api.py`) verify that no vocabulary-projection logits and no autoregressive decoding path exist in the deployed models.
2. **Zero PyTorch or `transformers` in production**: The CPU serving engine ([engine.py](src/llm_writing_tools/engine.py)) imports **only** `onnxruntime`, `tokenizers`, `numpy`, and `lemminflect`. An automated subprocess test (`test_runtime_imports_zero_pytorch_or_transformers`) enforces this guarantee.
3. **100% human-written reference data**: All 40,071 dictionary entries, sense centroids, directional nuance axes, and cloze calibration weights were built exclusively from public-domain / open-licensed human literature and dictionaries (Brown Corpus, 12 Project Gutenberg works, and WordNet 3.1 examples/glosses). Zero AI-generated text was used anywhere.
4. **Private & ephemeral**: Paragraphs are processed in RAM for ~40–55 ms on CPU and immediately discarded—never logged or stored.

---

## Core Tools

### 1. Contextual Semantic Thesaurus
- Paste a paragraph and click or highlight any word.
- Runs a single non-generative forward pass through **`Qwen/Qwen2.5-0.5B` truncated to layers 1–14 of 24** with echo framing (so the target word attends to both left and right paragraph context).
- Fuses early-lexical **Layer 8** (exact word meaning) with deep contextual **Layer 13** (polysemy & metaphor disambiguation) and searches 53,143 contextual sense centroids across 40,071 English lemmas.
- Automatically filters direct WordNet antonyms (surfaced separately), matches tense/number/capitalization via `lemminflect`, and supports linear **Directional Nuance Steering** sliders (*Casual ↔ Formal*, *Subtle ↔ Vivid*, *Harsh ↔ Warm*).

### 2. Best Word Finder ("What Is the Best Word?")
- Insert `___` anywhere in a paragraph to find the best missing word.
- Runs a single forward pass through **`answerdotai/ModernBERT-large` truncated to layers 1–26 of 28** (MLM decoder stripped).
- Maps the `[MASK]` slot's middle-layer activation into observed-word semantic space via a closed-form linear ridge bridge ($W_{\text{bridge}}$, calibrated on 32,000 human prose pairs) and searches the curated English dictionary by cosine similarity—with optional **tip-of-the-tongue vibe blending** and **MMR diversity**.

---

## Benchmark Highlights (Held-Out SemCor Human Prose, 40,071 Lemmas)

| Tool | Backbone (Truncated, No LM Head) | Held-Out SemCor Quality | Weight-Only INT8 Size | CPU Latency (ONNX) |
| :--- | :--- | :--- | :---: | :---: |
| **Semantic Thesaurus** | `Qwen2.5-0.5B` (L1–L14, fused L8+L13) | **70.4% Hit@10 · 59.6% Hit@5 · 0.444 MRR** | **451 MB** (`0.9999` cos) | **~150 ms** (*39 ms FP32*) |
| **Best Word (Cloze)** | `ModernBERT-large` (L1–L26, linear $W_{\text{bridge}}$) | **61.2% Hit@10 · 54.4% Exact@10 · 0.417 MRR** | **414 MB** (`0.99995` cos) | **~250 ms** (*47 ms FP32*) |

---

## Quick Start (Local Development)

### 1. Install dependencies
```bash
python -m venv .venv
.venv\Scripts\activate   # or: source .venv/bin/activate
pip install -e ".[offline,serve,dev]"
```

### 2. Reproducibly download public-domain corpora & open-weight models
```bash
python scripts/download_assets.py
```

### 3. Build the 40k-lemma directional indexes & export truncated ONNX models
```bash
python scripts/build_index.py
python scripts/export_onnx.py
```

### 4. Build the frontend & run the CPU web server
```bash
npm --prefix web install
npm --prefix web run build
uvicorn llm_writing_tools.api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 5. Run the audit & test suite
```bash
pytest -v
```

---

## Production Docker Deployment (CPU-Only)

After running steps 2–3 once to generate `data/index/` and `data/models/onnx/`, build and run the lean CPU container (contains **no PyTorch, no CUDA, and no NLTK**):

```bash
docker build -t semantic-compass .
docker run -p 8000:8000 semantic-compass
```

---

## Project Layout

- `src/llm_writing_tools/engine.py` — Pure-CPU ONNX Runtime inference engine (zero PyTorch/transformers/NLTK).
- `src/llm_writing_tools/geometry.py` — Anisotropy whitening, multi-layer fusion, sense indexing, nuance steering, and `ClozeBridge`.
- `src/llm_writing_tools/lexicon.py` — Curated WordNet lexicon metadata, antonym lists, and `lemminflect` inflection matching.
- `src/llm_writing_tools/api.py` — FastAPI backend with rate limiting, size caps, zero text logging, and transparency audit endpoint.
- `src/llm_writing_tools/model_extractor.py` — Offline truncated middle-layer extractor used only during benchmarking/indexing.
- `scripts/` — Reproducible offline scripts (`download_assets.py`, `benchmark_phase1.py`, `build_index.py`, `export_onnx.py`).
- `web/` — Editorial React + Vite + TypeScript + Tailwind frontend.
- `tests/` — Geometry, non-generative structural guarantees, runtime import audit, and end-to-end API tests.

---

## License & Contributing

- Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).
- Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and our Individual Contributor License Agreement in [CLA.md](CLA.md).
