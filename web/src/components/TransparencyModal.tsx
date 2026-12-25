import { CheckCircle2, Cpu, FileCode2, ShieldCheck, X } from "lucide-react";
import type { TransparencyInfo } from "../api";

interface Props {
  open: boolean;
  onClose: () => void;
  info: TransparencyInfo | null;
}

export function TransparencyModal({ open, onClose, info }: Props) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="max-h-[88vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-[#ded8cc] bg-[#faf8f4] p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-[#e7e1d5] pb-4">
          <div>
            <div className="mb-1 inline-flex items-center gap-1.5 rounded-full bg-[#e6f1ee] px-2.5 py-0.5 text-xs font-medium text-[#21514a]">
              <ShieldCheck className="h-3.5 w-3.5" />
              Architectural Guarantee · Zero Token Generation
            </div>
            <h2 className="font-display text-3xl text-[#1f1e1c]">
              How This Tool Works Without Generative AI
            </h2>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#6e6a63] transition hover:bg-[#ede8de] hover:text-[#1f1e1c]"
            aria-label="Close"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-5 space-y-5 text-sm leading-relaxed text-[#3c3a36]">
          <p>
            Unlike generative AI assistants, this tool <strong>cannot write prose</strong>. Before
            deployment, we physically strip away the upper layers and language-modeling output head
            (<code className="font-mono-code rounded bg-[#efeae0] px-1 py-0.5 text-xs">lm_head</code>)
            from two small open-weight transformers. Each request executes a{" "}
            <strong>single forward pass</strong> on CPU to read a word&apos;s middle-layer semantic
            direction, then finds nearest real English dictionary words via cosine geometry.
          </p>

          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-[#e3ddd1] bg-[#f4f0e8] p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#736e65]">
                <Cpu className="h-3.5 w-3.5 text-[#9a3f2b]" />
                Semantic Thesaurus Engine
              </div>
              <p className="mt-2 font-medium text-[#1f1e1c]">
                {info?.models.thesaurus.backbone ?? "Qwen/Qwen2.5-0.5B"}
              </p>
              <ul className="mt-2 space-y-1 text-xs text-[#59554d]">
                <li>
                  Truncated layers: <strong>{info?.models.thesaurus.truncated_layers ?? "1..14 of 24"}</strong>
                </li>
                <li>
                  Tapped middle layers:{" "}
                  <strong>
                    {info ? info.models.thesaurus.tapped_layers.map((l) => `L${l}`).join(" + ") : "L8 + L13"}
                  </strong>
                </li>
                <li>
                  Model size (INT8 ONNX):{" "}
                  <strong>{info?.models.thesaurus.size_mb ?? "~280"} MB</strong>
                </li>
                <li className="flex items-center gap-1 text-[#21514a]">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Graph audit: LM head physically absent
                </li>
              </ul>
            </div>

            <div className="rounded-xl border border-[#e3ddd1] bg-[#f4f0e8] p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#736e65]">
                <Cpu className="h-3.5 w-3.5 text-[#21514a]" />
                Best Word (Cloze) Engine
              </div>
              <p className="mt-2 font-medium text-[#1f1e1c]">
                {info?.models.best_word.backbone ?? "answerdotai/ModernBERT-large"}
              </p>
              <ul className="mt-2 space-y-1 text-xs text-[#59554d]">
                <li>
                  Truncated layers: <strong>{info?.models.best_word.truncated_layers ?? "1..26 of 28"}</strong>
                </li>
                <li>
                  Projection: <strong>Linear ridge bridge (W_bridge)</strong>
                </li>
                <li>
                  Model size (INT8 ONNX):{" "}
                  <strong>{info?.models.best_word.size_mb ?? "~360"} MB</strong>
                </li>
                <li className="flex items-center gap-1 text-[#21514a]">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Graph audit: MLM decoder physically absent
                </li>
              </ul>
            </div>
          </div>

          <div className="rounded-xl border border-[#e3ddd1] bg-white/70 p-4">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#736e65]">
              <FileCode2 className="h-3.5 w-3.5" />
              Data Provenance & Privacy
            </div>
            <ul className="mt-2 list-disc space-y-1.5 pl-5 text-xs text-[#4d4a44]">
              <li>
                <strong>100% human-written reference data</strong>: Vocabulary sense centroids (
                {info ? info.vocab_size.toLocaleString() : "~40,000"} English lemmas) and
                directional calibration matrices were built exclusively from public-domain human
                corpora ({info?.data_provenance.corpora.join(", ") ?? "Brown Corpus, Project Gutenberg, WordNet"}).
                Zero AI-generated text was used.
              </li>
              <li>
                <strong>Zero PyTorch in production</strong>: Runtime uses only{" "}
                <code className="font-mono-code rounded bg-[#efeae0] px-1">
                  {info?.runtime_ml_dependencies.join(", ") ?? "onnxruntime, tokenizers, numpy"}
                </code>{" "}
                on CPU.
              </li>
              <li>
                <strong>No AI training &amp; no stored manuscripts</strong>: Your writing is
                processed ephemerally in volatile memory and never used to train models. Anonymized
                product results may be used to improve ranking quality (see our Privacy Policy).
              </li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
