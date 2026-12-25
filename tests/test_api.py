"""End-to-end tests for the pure-CPU ONNX runtime engine and FastAPI backend.

Includes an explicit subprocess audit proving that importing the production
runtime (`engine.py` / `api.py`) never loads PyTorch, `transformers`, or NLTK.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

INDEX_READY = (
    Path("data/index/manifest.json").exists()
    and Path("data/models/onnx/export_manifest.json").exists()
)


def test_runtime_imports_zero_pytorch_or_transformers():
    """Verify production serving modules do not import torch, transformers, or nltk."""
    code = (
        "import sys; "
        "import llm_writing_tools.engine; "
        "import llm_writing_tools.api; "
        "loaded = [m for m in ('torch', 'transformers', 'nltk') if m in sys.modules]; "
        "assert not loaded, f'Forbidden runtime imports found: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.skipif(not INDEX_READY, reason="Requires built Phase 2 index and Phase 3 ONNX models")
def test_end_to_end_cpu_api():
    from llm_writing_tools.api import create_app
    from llm_writing_tools.engine import NonGenerativeWritingEngine

    engine = NonGenerativeWritingEngine()
    app = create_app(engine=engine)

    async def _run_suite() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health & Transparency audit
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["zero_token_generation"] is True

            r_trans = await client.get("/api/transparency")
            assert r_trans.status_code == 200
            t_data = r_trans.json()
            assert t_data["zero_token_generation"] is True
            assert t_data["pytorch_loaded"] is False
            assert t_data["models"]["thesaurus"]["no_lm_head_verified"] is True
            assert t_data["models"]["best_word"]["no_lm_head_verified"] is True

            # 2. Static frontend serving check (when built)
            if Path("web/dist/index.html").exists():
                for spa_path in ("/", "/about", "/privacy"):
                    r_page = await client.get(spa_path)
                    assert r_page.status_code == 200
                    assert "Semantic Compass" in r_page.text
                for missing in ("/.env", "/api/config", "/robots.txt"):
                    assert (await client.get(missing)).status_code == 404

            # 3. Input size cap enforcement
            r_too_long = await client.post(
                "/api/thesaurus",
                json={"text": "a" * 1600, "span_start": 0, "span_end": 4},
            )
            assert r_too_long.status_code == 422

            # 4. Semantic Thesaurus: contextual polysemy + inflection + antonym exclusion
            sent = "She sprinted across the muddy bank of the river in the cold wind."
            s0 = sent.index("sprinted")
            r_thes = await client.post(
                "/api/thesaurus",
                json={
                    "text": sent,
                    "span_start": s0,
                    "span_end": s0 + len("sprinted"),
                    "match_inflection": True,
                    "exclude_antonyms": True,
                },
            )
            assert r_thes.status_code == 200
            data = r_thes.json()
            assert data["mode"] == "thesaurus"
            assert len(data["suggestions"]) >= 5
            assert data["inferred_pos"] == "v"

            # Polysemy check: "bright student" should surface clever/smart/brilliant, not "dark"
            sent_b = "She was a bright student who solved the puzzle in seconds."
            b0 = sent_b.index("bright")
            r_bright = await client.post(
                "/api/thesaurus",
                json={
                    "text": sent_b,
                    "span_start": b0,
                    "span_end": b0 + len("bright"),
                    "exclude_antonyms": True,
                },
            )
            assert r_bright.status_code == 200
            bright_lemmas = [s["lemma"] for s in r_bright.json()["suggestions"][:10]]
            assert any(w in bright_lemmas for w in ("clever", "smart", "intelligent", "brilliant"))
            assert "dark" not in bright_lemmas

            # Directional nuance steering check
            sent_stub = "The stubborn captain refused to turn back despite the gathering storm."
            st0 = sent_stub.index("stubborn")
            r_warm = await client.post(
                "/api/thesaurus",
                json={
                    "text": sent_stub,
                    "span_start": st0,
                    "span_end": st0 + len("stubborn"),
                    "steering": {"connotation": 0.35},
                },
            )
            assert r_warm.status_code == 200
            assert len(r_warm.json()["suggestions"]) >= 5

            # 5. Best Word (Cloze): right-context dependent blank + optional vibe hint
            cloze_sent = (
                "They were put on control diets to ___ as accurately as possible, "
                "the normal cholesterol level of their blood."
            )
            c0 = cloze_sent.index("___")
            r_cloze = await client.post(
                "/api/best-word",
                json={
                    "text": cloze_sent,
                    "blank_start": c0,
                    "blank_end": c0 + 3,
                    "pos_filter": "v",
                },
            )
            assert r_cloze.status_code == 200
            cloze_lemmas = [s["lemma"] for s in r_cloze.json()["suggestions"][:10]]
            assert any(w in cloze_lemmas for w in ("determine", "ascertain", "measure", "evaluate"))

            # Vibe hint + MMR diversity check
            vibe_sent = "The detective paused at the threshold, struck by a ___ silence in the empty parlor."
            v0 = vibe_sent.index("___")
            r_vibe = await client.post(
                "/api/best-word",
                json={
                    "text": vibe_sent,
                    "blank_start": v0,
                    "blank_end": v0 + 3,
                    "hint_word": "eerie",
                    "hint_strength": 0.4,
                    "pos_filter": "a",
                    "diversify": True,
                },
            )
            assert r_vibe.status_code == 200
            assert len(r_vibe.json()["suggestions"]) >= 5

    asyncio.run(_run_suite())
