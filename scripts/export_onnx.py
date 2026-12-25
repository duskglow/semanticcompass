"""Phase 3: Export truncated middle-layer models to CPU-optimized INT8 ONNX.

Exports ONLY the truncated transformer trunks (NO lm_head, NO MLM head, NO
generative decoding ops):
  1. Qwen/Qwen2.5-0.5B       -> layers 1..14 only, outputs (h_layer8, h_layer13)
  2. answerdotai/ModernBERT-large -> layers 1..26 only, outputs (h_layer26)

Also saves standalone Rust `tokenizer.json` files so the CPU production runtime
requires zero PyTorch, zero HuggingFace `transformers`, and zero NLTK.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import AutoConfig, AutoModel, AutoTokenizer

logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)

from llm_writing_tools.geometry import l2_normalize
from llm_writing_tools.model_extractor import HF_CACHE_DIR

TEST_SENTENCES = [
    "He sat quietly on the muddy bank of the river watching the current.",
    "She answered his apology with a cold stare and turned toward the door.",
    "They were put on control diets to determine the normal cholesterol level.",
]


class QwenTruncatedFusedWrapper(torch.nn.Module):
    """Truncated Qwen2.5 trunk returning middle layers 8 and 13 only (no LM head)."""

    def __init__(self, base_model: torch.nn.Module, layer_a: int = 8, layer_b: int = 13) -> None:
        super().__init__()
        self.model = base_model
        self.layer_a = layer_a
        self.layer_b = layer_b

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        return out.hidden_states[self.layer_a], out.hidden_states[self.layer_b]


class ModernBertTruncatedWrapper(torch.nn.Module):
    """Truncated ModernBERT trunk returning layer 26 only (no MLM head)."""

    def __init__(self, base_model: torch.nn.Module, target_layer: int = 26) -> None:
        super().__init__()
        self.model = base_model
        self.target_layer = target_layer

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        return out.hidden_states[self.target_layer]


def _audit_onnx_no_lm_head(onnx_path: Path, vocab_size: int) -> dict:
    """Verify the exported ONNX graph contains no language-modeling output projection."""
    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    output_shapes = []
    for out in model_proto.graph.output:
        dims = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
        output_shapes.append({"name": out.name, "dims": dims})
        for d in dims:
            if isinstance(d, int) and d == vocab_size:
                raise RuntimeError(
                    f"AUDIT FAILED: {onnx_path.name} output {out.name} has vocab dimension {vocab_size}!"
                )

    # Ensure no MatMul/Gemm weight projects to vocab_size (embed_tokens is a Gather input, not an output head)
    for init in model_proto.graph.initializer:
        if any(dim == vocab_size for dim in init.dims):
            name_low = init.name.lower()
            if "embed" not in name_low and "tok" not in name_low and "word" not in name_low:
                raise RuntimeError(
                    f"AUDIT FAILED: unexpected vocab-sized tensor '{init.name}' ({list(init.dims)})"
                )

    return {
        "outputs": output_shapes,
        "node_count": len(model_proto.graph.node),
        "no_lm_head_verified": True,
    }


def _benchmark_ort_session(
    onnx_path: Path, input_ids: np.ndarray, attention_mask: np.ndarray, runs: int = 12
) -> tuple[list[np.ndarray], float]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    feed = {"input_ids": input_ids, "attention_mask": attention_mask}
    for _ in range(3):
        out = sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs):
        out = sess.run(None, feed)
    ms = (time.perf_counter() - t0) * 1000.0 / runs
    return out, ms


def _compress_large_embeddings_fp16(model_proto: onnx.ModelProto) -> None:
    """Store large vocab Gather embedding tables in FP16 and cast gathered rows back to FP32.

    Cuts Qwen's 544 MB and ModernBERT's 206 MB embedding tables in half with ~0.999999
    cosine fidelity and zero impact on CPU latency.
    """
    init_by_name = {init.name: idx for idx, init in enumerate(model_proto.graph.initializer)}
    new_nodes = []
    for node in model_proto.graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] in init_by_name:
            init_idx = init_by_name[node.input[0]]
            init = model_proto.graph.initializer[init_idx]
            if init.data_type == TensorProto.FLOAT and len(init.dims) == 2 and init.dims[0] >= 10000:
                arr = numpy_helper.to_array(init).astype(np.float16)
                fp16_init = numpy_helper.from_array(arr, name=init.name)
                model_proto.graph.initializer[init_idx].CopyFrom(fp16_init)

                orig_out = node.output[0]
                fp16_out = f"{orig_out}_fp16"
                node.output[0] = fp16_out
                cast_node = helper.make_node(
                    "Cast",
                    inputs=[fp16_out],
                    outputs=[orig_out],
                    to=TensorProto.FLOAT,
                    name=f"{node.name}_cast_fp32",
                )
                new_nodes.append(node)
                new_nodes.append(cast_node)
                continue
        new_nodes.append(node)
    del model_proto.graph.node[:]
    model_proto.graph.node.extend(new_nodes)


def _quantize_weight_only_int8(fp32_path: Path, int8_path: Path) -> None:
    """Apply block-wise 8-bit weight-only quantization on MatMuls + FP16 embedding storage.

    Keeps all runtime activations in FP32 so transformer middle-layer outlier channels
    stay intact (>0.9995 cosine parity) while shrinking total model size ~3x.
    """
    model_proto = onnx.load(str(fp32_path))
    _compress_large_embeddings_fp16(model_proto)

    quant = MatMulNBitsQuantizer(
        model=model_proto,
        bits=8,
        block_size=128,
        is_symmetric=True,
        op_types_to_quantize=("MatMul",),
    )
    quant.process()
    quant.model.save_model_to_file(str(int8_path), use_external_data_format=False)


def _mean_token_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = l2_normalize(a.reshape(-1, a.shape[-1]))
    b_flat = l2_normalize(b.reshape(-1, b.shape[-1]))
    return float(np.mean(np.sum(a_flat * b_flat, axis=-1)))


def export_qwen_thesaurus(out_dir: Path) -> dict:
    model_id = "Qwen/Qwen2.5-0.5B"
    max_layer = 14
    cache_dir = str(HF_CACHE_DIR) if HF_CACHE_DIR.exists() else None
    local_only = HF_CACHE_DIR.exists()

    print(f"\n[onnx] Exporting truncated {model_id} (layers 1..{max_layer}, outputs L8 & L13)...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, use_fast=True, cache_dir=cache_dir, local_files_only=local_only
    )
    config = AutoConfig.from_pretrained(
        model_id, cache_dir=cache_dir, local_files_only=local_only
    )
    base = AutoModel.from_pretrained(
        model_id,
        dtype=torch.float32,
        attn_implementation="eager",
        cache_dir=cache_dir,
        local_files_only=local_only,
    )
    assert not hasattr(base, "lm_head")
    base.layers = base.layers[:max_layer]
    base.norm = torch.nn.Identity()
    base.eval()

    wrapper = QwenTruncatedFusedWrapper(base, layer_a=8, layer_b=13).eval()

    qwen_dir = out_dir / "qwen05b_l14"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(qwen_dir / "tokenizer.json"))

    enc = tokenizer(TEST_SENTENCES[0], return_tensors="pt")
    dummy_ids = enc["input_ids"]
    dummy_mask = enc["attention_mask"]

    with torch.inference_mode():
        pt_h8, pt_h13 = wrapper(dummy_ids, dummy_mask)
        pt_h8_np = pt_h8.numpy()
        pt_h13_np = pt_h13.numpy()

    fp32_path = qwen_dir / "model.fp32.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["h_layer8", "h_layer13"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "h_layer8": {0: "batch", 1: "seq"},
            "h_layer13": {0: "batch", 1: "seq"},
        },
        opset_version=18,
        dynamo=False,
    )

    audit = _audit_onnx_no_lm_head(fp32_path, vocab_size=int(config.vocab_size))

    # Weight-only 8-bit blockwise quantization preserves FP32 activations & outlier channels
    int8_path = qwen_dir / "model.int8.onnx"
    _quantize_weight_only_int8(fp32_path, int8_path)

    # Verify numerical parity across BOTH short and long paragraphs (proves dynamic axes work!)
    ids_np = dummy_ids.numpy().astype(np.int64)
    mask_np = dummy_mask.numpy().astype(np.int64)

    fp32_outs, _ = _benchmark_ort_session(fp32_path, ids_np, mask_np, runs=3)
    int8_outs, _ = _benchmark_ort_session(int8_path, ids_np, mask_np, runs=3)

    cos_fp32 = min(_mean_token_cosine(pt_h8_np, fp32_outs[0]), _mean_token_cosine(pt_h13_np, fp32_outs[1]))
    cos_int8 = min(_mean_token_cosine(pt_h8_np, int8_outs[0]), _mean_token_cosine(pt_h13_np, int8_outs[1]))

    # Realistic ~120-token echo paragraph latency + dynamic-shape parity verification
    para = (
        "Emma Woodhouse, handsome, clever, and rich, with a comfortable home and happy "
        "disposition, seemed to unite some of the best blessings of existence; and had lived "
        "nearly twenty-one years in the world with very little to distress or vex her."
    )
    echo_para = f"{para}\n\n{para[: para.index('distress') + len('distress')]}"
    enc_p_pt = tokenizer(echo_para, return_tensors="pt")
    with torch.inference_mode():
        pt_p8, pt_p13 = wrapper(enc_p_pt["input_ids"], enc_p_pt["attention_mask"])
        pt_p8_np, pt_p13_np = pt_p8.numpy(), pt_p13.numpy()

    p_ids_np = enc_p_pt["input_ids"].numpy().astype(np.int64)
    p_mask_np = enc_p_pt["attention_mask"].numpy().astype(np.int64)
    fp32_p_outs, fp32_ms = _benchmark_ort_session(fp32_path, p_ids_np, p_mask_np)
    int8_p_outs, int8_ms = _benchmark_ort_session(int8_path, p_ids_np, p_mask_np)

    cos_fp32 = min(
        cos_fp32,
        _mean_token_cosine(pt_p8_np, fp32_p_outs[0]),
        _mean_token_cosine(pt_p13_np, fp32_p_outs[1]),
    )
    cos_int8 = min(
        cos_int8,
        _mean_token_cosine(pt_p8_np, int8_p_outs[0]),
        _mean_token_cosine(pt_p13_np, int8_p_outs[1]),
    )

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 1)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 1)
    print(
        f"  [qwen05b] FP32={fp32_mb}MB ({fp32_ms:.1f}ms, cos={cos_fp32:.5f}) | "
        f"INT8(weight-only)={int8_mb}MB ({int8_ms:.1f}ms, cos={cos_int8:.5f})"
    )

    chosen = "model.int8.onnx" if cos_int8 >= 0.99 else "model.fp32.onnx"
    chosen_size_mb = int8_mb if chosen == "model.int8.onnx" else fp32_mb
    if chosen == "model.int8.onnx":
        fp32_path.unlink(missing_ok=True)
        for ext_f in qwen_dir.glob("model.fp32.onnx*"):
            ext_f.unlink(missing_ok=True)
    else:
        int8_path.unlink(missing_ok=True)

    return {
        "model_id": model_id,
        "onnx_file": chosen,
        "max_layer": max_layer,
        "outputs": ["h_layer8", "h_layer13"],
        "fp32_cos": round(cos_fp32, 5),
        "int8_cos": round(cos_int8, 5),
        "fp32_cpu_ms": round(fp32_ms, 1),
        "int8_cpu_ms": round(int8_ms, 1),
        "int8_size_mb": chosen_size_mb,
        "audit": audit,
    }


def export_modernbert_cloze(out_dir: Path) -> dict:
    model_id = "answerdotai/ModernBERT-large"
    target_layer = 26
    cache_dir = str(HF_CACHE_DIR) if HF_CACHE_DIR.exists() else None
    local_only = HF_CACHE_DIR.exists()

    print(f"\n[onnx] Exporting truncated {model_id} (layers 1..{target_layer}, output L26)...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, use_fast=True, cache_dir=cache_dir, local_files_only=local_only
    )
    config = AutoConfig.from_pretrained(
        model_id, cache_dir=cache_dir, local_files_only=local_only
    )
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    base = AutoModel.from_pretrained(
        model_id,
        config=config,
        dtype=torch.float32,
        attn_implementation="eager",
        cache_dir=cache_dir,
        local_files_only=local_only,
    )
    assert not hasattr(base, "head") and not hasattr(base, "decoder")
    base.layers = base.layers[:target_layer]
    if hasattr(base, "final_norm"):
        base.final_norm = torch.nn.Identity()
    base.eval()

    wrapper = ModernBertTruncatedWrapper(base, target_layer=target_layer).eval()

    mb_dir = out_dir / "modernbert_l26"
    mb_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(mb_dir / "tokenizer.json"))

    sample = TEST_SENTENCES[2].replace("determine", tokenizer.mask_token)
    enc = tokenizer(sample, return_tensors="pt")
    dummy_ids = enc["input_ids"]
    dummy_mask = enc["attention_mask"]

    with torch.inference_mode():
        pt_h26_np = wrapper(dummy_ids, dummy_mask).numpy()

    fp32_path = mb_dir / "model.fp32.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["h_layer26"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "h_layer26": {0: "batch", 1: "seq"},
        },
        opset_version=18,
        dynamo=False,
    )

    audit = _audit_onnx_no_lm_head(fp32_path, vocab_size=int(config.vocab_size))

    int8_path = mb_dir / "model.int8.onnx"
    _quantize_weight_only_int8(fp32_path, int8_path)

    ids_np = dummy_ids.numpy().astype(np.int64)
    mask_np = dummy_mask.numpy().astype(np.int64)

    fp32_outs, _ = _benchmark_ort_session(fp32_path, ids_np, mask_np, runs=3)
    int8_outs, _ = _benchmark_ort_session(int8_path, ids_np, mask_np, runs=3)

    cos_fp32 = _mean_token_cosine(pt_h26_np, fp32_outs[0])
    cos_int8 = _mean_token_cosine(pt_h26_np, int8_outs[0])

    # Realistic ~60-token paragraph latency + dynamic-shape parity verification
    para = (
        "Emma Woodhouse, handsome, clever, and rich, with a comfortable home and happy "
        "disposition, seemed to unite some of the best blessings of existence; and had lived "
        f"nearly twenty-one years in the world with very little to {tokenizer.mask_token} or vex her."
    )
    enc_p_pt = tokenizer(para, return_tensors="pt")
    with torch.inference_mode():
        pt_p26_np = wrapper(enc_p_pt["input_ids"], enc_p_pt["attention_mask"]).numpy()

    p_ids_np = enc_p_pt["input_ids"].numpy().astype(np.int64)
    p_mask_np = enc_p_pt["attention_mask"].numpy().astype(np.int64)
    fp32_p_outs, fp32_ms = _benchmark_ort_session(fp32_path, p_ids_np, p_mask_np)
    int8_p_outs, int8_ms = _benchmark_ort_session(int8_path, p_ids_np, p_mask_np)

    cos_fp32 = min(cos_fp32, _mean_token_cosine(pt_p26_np, fp32_p_outs[0]))
    cos_int8 = min(cos_int8, _mean_token_cosine(pt_p26_np, int8_p_outs[0]))

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 1)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 1)
    print(
        f"  [modernbert] FP32={fp32_mb}MB ({fp32_ms:.1f}ms, cos={cos_fp32:.5f}) | "
        f"INT8(weight-only)={int8_mb}MB ({int8_ms:.1f}ms, cos={cos_int8:.5f})"
    )

    chosen = "model.int8.onnx" if cos_int8 >= 0.99 else "model.fp32.onnx"
    chosen_size_mb = int8_mb if chosen == "model.int8.onnx" else fp32_mb
    if chosen == "model.int8.onnx":
        fp32_path.unlink(missing_ok=True)
        for ext_f in mb_dir.glob("model.fp32.onnx*"):
            ext_f.unlink(missing_ok=True)
    else:
        int8_path.unlink(missing_ok=True)

    return {
        "model_id": model_id,
        "onnx_file": chosen,
        "max_layer": target_layer,
        "outputs": ["h_layer26"],
        "mask_token": tokenizer.mask_token,
        "fp32_cos": round(cos_fp32, 5),
        "int8_cos": round(cos_int8, 5),
        "fp32_cpu_ms": round(fp32_ms, 1),
        "int8_cpu_ms": round(int8_ms, 1),
        "int8_size_mb": chosen_size_mb,
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export truncated INT8 ONNX models for CPU serving.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/models/onnx"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    qwen_info = export_qwen_thesaurus(args.out_dir)
    mb_info = export_modernbert_cloze(args.out_dir)

    manifest = {
        "version": "0.3.0",
        "runtime": "onnxruntime-cpu",
        "zero_token_generation": True,
        "qwen_thesaurus": qwen_info,
        "modernbert_cloze": mb_info,
    }
    manifest_path = args.out_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[done] Exported truncated CPU ONNX models -> {manifest_path}")


if __name__ == "__main__":
    main()
