"""Download public-domain NLTK corpora and Phase 1 open-weight model snapshots locally."""

from __future__ import annotations

from huggingface_hub import snapshot_download

from llm_writing_tools.corpora import ensure_nltk_corpora
from llm_writing_tools.model_extractor import HF_CACHE_DIR

PHASE1_MODELS = (
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "answerdotai/ModernBERT-large",
)


def main() -> None:
    print("[1/2] Downloading public-domain NLTK corpora...")
    ensure_nltk_corpora(quiet=False)

    print(f"\n[2/2] Downloading Phase 1 open-weight models into {HF_CACHE_DIR}...")
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for model_id in PHASE1_MODELS:
        print(f"  -> {model_id}")
        snapshot_download(
            repo_id=model_id,
            cache_dir=str(HF_CACHE_DIR),
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*"],
        )
    print("\nAll assets cached locally.")


if __name__ == "__main__":
    main()
