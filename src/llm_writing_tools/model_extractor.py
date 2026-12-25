"""Truncated middle-layer hidden-state extractor with zero token generation.

Transparency & architectural guarantee:
This module loads ONLY the base transformer trunk (`AutoModel`)—never a causal
or masked language-modeling head (`AutoModelForCausalLM` / `AutoModelForMaskedLM`)—
and physically truncates the transformer stack after `max_layer`. No vocabulary
projection matrix (`lm_head`) and no autoregressive decoding loop exist in this
extractor.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

HF_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "models" / "hf_cache"


ArchType = Literal["causal", "bidirectional"]


@dataclass(frozen=True)
class ExtractionQuery:
    """A single word or cloze-blank extraction request."""

    sentence: str
    span_start: int
    span_end: int
    mode: Literal["word", "cloze"] = "word"


class TruncatedMiddleLayerExtractor:
    """Single-pass middle-layer activation extractor for causal or bidirectional transformers."""

    def __init__(
        self,
        model_id: str,
        max_layer: int,
        arch: ArchType,
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        use_echo_for_causal: bool = True,
    ) -> None:
        self.model_id = model_id
        self.arch = arch
        self.use_echo_for_causal = use_echo_for_causal
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

        if dtype is None:
            if self.device.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        self.dtype = dtype

        cache_dir = str(HF_CACHE_DIR) if HF_CACHE_DIR.exists() else None
        local_only = HF_CACHE_DIR.exists()

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, use_fast=True, cache_dir=cache_dir, local_files_only=local_only
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        # Right-padding ensures token indices from offset_mapping align cleanly with batch dim
        self.tokenizer.padding_side = "right"

        config = AutoConfig.from_pretrained(
            model_id, cache_dir=cache_dir, local_files_only=local_only
        )
        self.total_layers = int(config.num_hidden_layers)
        self.hidden_size = int(config.hidden_size)
        self.max_layer = min(max_layer, self.total_layers)

        # Load ONLY the base trunk (no lm_head, no generative projection)
        if getattr(config, "model_type", "") == "modernbert" and hasattr(config, "reference_compile"):
            # Avoid Triton torch.compile path on Windows
            config.reference_compile = False
        self.model = AutoModel.from_pretrained(
            model_id,
            config=config,
            dtype=self.dtype,
            cache_dir=cache_dir,
            local_files_only=local_only,
        )
        self._assert_no_generation_head()
        self._truncate_to_layer(self.max_layer)
        self.model.to(self.device)
        self.model.eval()

    def _assert_no_generation_head(self) -> None:
        """Fail closed if the loaded module exposes any language-modeling output head."""
        forbidden_attrs = ("lm_head", "cls", "head", "decoder", "predictions")
        for attr in forbidden_attrs:
            if hasattr(self.model, attr):
                raise RuntimeError(
                    f"Refusing to run: model {self.model_id} exposes generative/LM head '{attr}'."
                )

    def _truncate_to_layer(self, max_layer: int) -> None:
        """Physically discard transformer blocks above `max_layer` and neutralize final norm.

        Neutralizing the final norm ensures `hidden_states[max_layer]` matches the exact
        unmodified intermediate residual stream of the full model at layer `max_layer`.
        """
        if hasattr(self.model, "layers"):
            self.model.layers = self.model.layers[:max_layer]
        elif hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layer"):
            self.model.encoder.layer = self.model.encoder.layer[:max_layer]
        else:
            raise ValueError(f"Unsupported transformer block structure on {type(self.model).__name__}")

        # Keep intermediate residual stream consistent across all requested layers
        for norm_attr in ("norm", "final_norm"):
            if hasattr(self.model, norm_attr):
                setattr(self.model, norm_attr, torch.nn.Identity())

    def _prepare_text_and_span(self, query: ExtractionQuery) -> tuple[str, tuple[int, int] | None, bool]:
        """Format input text for causal (with optional echo) or bidirectional extraction.

        Returns:
            `(formatted_text, target_char_span_or_none, use_last_token)`
        """
        sent = query.sentence
        s0, s1 = query.span_start, query.span_end

        if query.mode == "word":
            if self.arch == "causal" and self.use_echo_for_causal:
                # Echo framing: target word in second copy attends to full right context of first copy
                prefix = sent + "\n\n"
                formatted = prefix + sent[:s1]
                offset = len(prefix)
                return formatted, (offset + s0, offset + s1), False
            return sent, (s0, s1), False

        # Cloze mode ("What is the best word?")
        if self.arch == "bidirectional":
            mask_tok = self.tokenizer.mask_token
            if not mask_tok:
                raise ValueError(f"Bidirectional model {self.model_id} has no mask_token")
            formatted = sent[:s0] + mask_tok + sent[s1:]
            return formatted, (s0, s0 + len(mask_tok)), False

        # Causal cloze mode: echo the full masked sentence, then stop right before the blank
        masked_sent = sent[:s0] + "____" + sent[s1:]
        left_prefix = sent[:s0].rstrip()
        if self.use_echo_for_causal:
            formatted = f"{masked_sent}\n\n{left_prefix}" if left_prefix else f"{masked_sent}\n\n"
        else:
            formatted = left_prefix if left_prefix else " "
        return formatted, None, True

    @staticmethod
    def _span_to_token_indices(
        offsets: Sequence[tuple[int, int]],
        span_start: int,
        span_end: int,
        seq_len: int,
    ) -> list[int]:
        """Map a character span `[span_start, span_end)` to overlapping subword token indices."""
        matched: list[int] = []
        for tok_idx in range(seq_len):
            t0, t1 = offsets[tok_idx]
            if t0 == t1:
                continue  # Special or padding token
            overlap = min(t1, span_end) - max(t0, span_start)
            if overlap > 0:
                matched.append(tok_idx)
        return matched

    @torch.inference_mode()
    def extract_layers(
        self,
        queries: Sequence[ExtractionQuery],
        layers: Sequence[int],
        batch_size: int = 32,
        max_length: int = 256,
    ) -> dict[int, np.ndarray]:
        """Extract hidden-state vectors at multiple middle layers in batched forward passes.

        Returns:
            Dict mapping each `layer` in `layers` to a float32 array of shape `(len(queries), hidden_size)`.
        """
        for lyr in layers:
            if not (1 <= lyr <= self.max_layer):
                raise ValueError(f"Requested layer {lyr} outside [1, {self.max_layer}]")

        out_buffers: dict[int, list[np.ndarray]] = {lyr: [] for lyr in layers}

        for start_i in range(0, len(queries), batch_size):
            batch_q = queries[start_i : start_i + batch_size]
            texts: list[str] = []
            spans: list[tuple[int, int] | None] = []
            last_flags: list[bool] = []

            for q in batch_q:
                txt, sp, use_last = self._prepare_text_and_span(q)
                texts.append(txt)
                spans.append(sp)
                last_flags.append(use_last)

            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping").tolist()
            attn_mask = enc["attention_mask"]
            seq_lens = attn_mask.sum(dim=1).tolist()

            inputs = {k: v.to(self.device) for k, v in enc.items()}
            fwd_kwargs = {"output_hidden_states": True}
            if self.arch == "causal":
                fwd_kwargs["use_cache"] = False
            outputs = self.model(**inputs, **fwd_kwargs)
            hidden_states = outputs.hidden_states  # Tuple of length max_layer + 1

            # Determine target token indices for every item in the batch
            batch_tok_indices: list[list[int]] = []
            for b_idx in range(len(batch_q)):
                seq_len = int(seq_lens[b_idx])
                if last_flags[b_idx]:
                    batch_tok_indices.append([max(0, seq_len - 1)])
                else:
                    sp = spans[b_idx]
                    assert sp is not None
                    matched = self._span_to_token_indices(offsets_batch[b_idx], sp[0], sp[1], seq_len)
                    if not matched:
                        # Fallback to last content token if truncation clipped the span
                        matched = [max(0, seq_len - 1)]
                    if self.arch == "causal":
                        # In causal transformers, the final subword aggregates the full word
                        batch_tok_indices.append([matched[-1]])
                    else:
                        batch_tok_indices.append(matched)

            for lyr in layers:
                h_layer = hidden_states[lyr]  # (B, T, D)
                vecs = []
                for b_idx, tok_ids in enumerate(batch_tok_indices):
                    if len(tok_ids) == 1:
                        v = h_layer[b_idx, tok_ids[0]]
                    else:
                        v = h_layer[b_idx, tok_ids].mean(dim=0)
                    vecs.append(v.float().cpu().numpy())
                out_buffers[lyr].append(np.stack(vecs, axis=0))

        return {lyr: np.concatenate(chunks, axis=0) for lyr, chunks in out_buffers.items()}

    @torch.inference_mode()
    def benchmark_single_query_cpu_ms(
        self,
        sample_query: ExtractionQuery,
        layer: int,
        warmup: int = 2,
        runs: int = 8,
    ) -> float:
        """Measure realistic single-request CPU latency (FP32 PyTorch baseline) at `layer`.

        Note: Production ONNX Runtime INT8 will be substantially faster than FP32 PyTorch.
        """
        orig_device = self.device
        orig_dtype = self.dtype

        # Temporarily copy truncated model to CPU FP32 for an honest baseline
        cache_dir = str(HF_CACHE_DIR) if HF_CACHE_DIR.exists() else None
        local_only = HF_CACHE_DIR.exists()
        cpu_config = AutoConfig.from_pretrained(
            self.model_id, cache_dir=cache_dir, local_files_only=local_only
        )
        if getattr(cpu_config, "model_type", "") == "modernbert" and hasattr(
            cpu_config, "reference_compile"
        ):
            cpu_config.reference_compile = False
        cpu_model = AutoModel.from_pretrained(
            self.model_id,
            config=cpu_config,
            dtype=torch.float32,
            cache_dir=cache_dir,
            local_files_only=local_only,
        )
        if hasattr(cpu_model, "layers"):
            cpu_model.layers = cpu_model.layers[:layer]
        elif hasattr(cpu_model, "encoder") and hasattr(cpu_model.encoder, "layer"):
            cpu_model.encoder.layer = cpu_model.encoder.layer[:layer]
        cpu_model.eval()

        txt, _, _ = self._prepare_text_and_span(sample_query)
        enc = self.tokenizer([txt], return_tensors="pt")
        cpu_fwd_kwargs = {"use_cache": False} if self.arch == "causal" else {}

        for _ in range(warmup):
            _ = cpu_model(**enc, **cpu_fwd_kwargs)

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = cpu_model(**enc, **cpu_fwd_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs

        del cpu_model
        self.device = orig_device
        self.dtype = orig_dtype
        return elapsed_ms
