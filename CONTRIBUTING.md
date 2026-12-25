# Contributing to Semantic Compass

Thanks for your interest in contributing to **Semantic Compass** (`llm-writing-tools`)!

## Core Project Principles

Before opening a pull request, please keep these three non-negotiable guarantees in mind:

1. **Zero token generation**: The production runtime (`src/llm_writing_tools/engine.py` and `api.py`) must never load a language-modeling head (`lm_head` / MLM decoder), never run autoregressive sampling, and never import `torch`, `transformers`, or `nltk`.
2. **Human-written reference data only**: Offline indexing, calibration, and benchmarks must strictly use public-domain or open-licensed human text—never AI-generated corpora.
3. **CPU-friendly production**: Production serving targets lean CPU-only ONNX Runtime execution.

## License & Contributor License Agreement (CLA)

- This repository is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).
- To allow the project to operate the hosted service at `semanticcompass.com` and sustain ongoing development after beta, all accepted pull requests require signing our Individual Contributor License Agreement in [CLA.md](CLA.md).
- When you open your first pull request on GitHub, our automated CLA check will prompt you to comment:
  ```text
  I have read the CLA Document and I hereby sign the CLA
  ```
  You keep copyright to your work while granting the maintainer rights to host and relicense accepted contributions.

## Local Development & Verification

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[offline,serve,dev]"
```

Before opening a PR, please run all three checks:

```bash
# 1. Python linter
ruff check src tests scripts

# 2. Unit tests + non-generative runtime import audit
pytest -v

# 3. Frontend type-check & production bundle
npm --prefix web ci
npm --prefix web run build
```

*(API integration tests in `tests/test_api.py` automatically skip if you haven't built the local binary indexes yet, while the geometry, structural, and zero-PyTorch runtime import audits always run.)*
