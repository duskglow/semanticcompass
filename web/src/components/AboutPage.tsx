import { ArrowLeft, BookOpen, Compass, Cpu, Layers, ShieldCheck } from "lucide-react";
import type { TransparencyInfo } from "../api";

interface Props {
  onNavigate: (path: "/" | "/about" | "/privacy") => void;
  onOpenAudit: () => void;
  info: TransparencyInfo | null;
}

export function AboutPage({ onNavigate, onOpenAudit, info }: Props) {
  return (
    <article className="mx-auto max-w-3xl px-5 py-10">
      <button
        onClick={() => onNavigate("/")}
        className="mb-6 inline-flex items-center gap-1.5 text-xs font-medium text-[#6e6961] transition hover:text-[#1f1e1c]"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        Back to Semantic Compass
      </button>

      <header className="border-b border-[#e6e0d4] pb-6">
        <div className="mb-2 inline-flex items-center gap-1.5 rounded-full bg-[#f3e7e2] px-2.5 py-0.5 text-xs font-medium text-[#8a3a27]">
          <Compass className="h-3.5 w-3.5" />
          Public Beta
        </div>
        <h1 className="font-display text-4xl leading-tight text-[#1f1e1c] sm:text-5xl">
          About Semantic Compass
        </h1>
        <p className="font-prose mt-3 text-lg leading-relaxed text-[#4f4b45]">
          A precision writing instrument that uses the language geometry inside modern language
          models—without ever generating a single word of prose.
        </p>
      </header>

      <div className="mt-8 space-y-8 text-[15px] leading-relaxed text-[#35332f]">
        {/* Plain-Language Section */}
        <section className="space-y-3">
          <h2 className="font-display text-3xl text-[#1f1e1c]">How It Works (In Plain English)</h2>
          <p>
            Most writers have good reason to distrust generative AI: chatbots flatten voice, invent
            clichés, and try to take over the page. Semantic Compass starts from a different idea—
            <strong>you stay the author of every sentence</strong>.
          </p>
          <p>
            Inside a language model, long before it ever tries to generate text, its middle layers
            build a remarkably rich geometric map of meaning. In that map, the word{" "}
            <em>&ldquo;cold&rdquo;</em> in <em>&ldquo;a cold winter wind&rdquo;</em> sits in a
            completely different neighborhood from <em>&ldquo;cold&rdquo;</em> in{" "}
            <em>&ldquo;a cold stare&rdquo;</em>—and both sit in a structured space where directions
            correspond to nuance like formality, intensity, and warmth.
          </p>
          <p>
            Semantic Compass removes the text-generation machinery completely and uses only that
            middle-layer meaning map as a compass through a curated dictionary of{" "}
            <strong>{info ? info.vocab_size.toLocaleString() : "40,071"} real English words</strong>:
          </p>
          <ul className="list-disc space-y-2 pl-5 text-[#45423c]">
            <li>
              <strong>Contextual Semantic Thesaurus:</strong> Paste a paragraph and click any word.
              Instead of dumping a static alphabetized list of loosely related words, Semantic
              Compass reads the exact sense of your word in context and surfaces its nearest
              real-dictionary neighbors—matched to your tense, number, and capitalization.
            </li>
            <li>
              <strong>Best Word Finder:</strong> Leave a{" "}
              <code className="font-mono-code rounded bg-[#efeae0] px-1.5 py-0.5 text-xs">___</code>{" "}
              blank anywhere in your paragraph (with an optional tip-of-the-tongue vibe word) to
              find words that fit both the surrounding sentence and the feeling you&apos;re after.
            </li>
          </ul>
        </section>

        {/* Beta & Pricing Notice */}
        <section className="rounded-2xl border border-[#dfd7c8] bg-[#f4f0e8] p-5">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#8a3a27]">
            <BookOpen className="h-4 w-4" />
            Beta Status &amp; Pricing
          </div>
          <p className="mt-2 text-sm text-[#3c3a36]">
            Semantic Compass is currently in <strong>public beta</strong> and is{" "}
            <strong>free to use</strong> while we test performance, refine our dictionary indexes,
            and gather feedback from writers. While it is free for now,{" "}
            <strong>
              we reserve the right to charge for Semantic Compass (or introduce paid plans) after it
              comes out of beta
            </strong>
            .
          </p>
        </section>

        {/* Technical Explanation */}
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-3xl text-[#1f1e1c]">
              Under the Hood (For the Technically Curious)
            </h2>
            <button
              onClick={onOpenAudit}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#c6ded8] bg-[#e9f3f0] px-3 py-1 text-xs font-medium text-[#1f4d46] transition hover:bg-[#dcebe6]"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Inspect Live Model Audit
            </button>
          </div>

          <p className="text-sm text-[#4a4741]">
            Every claim here is verifiable in our open-source repository. Neither model deployed on
            this server has a language-modeling output head (
            <code className="font-mono-code rounded bg-[#efeae0] px-1 text-xs">lm_head</code>) or a
            decoding loop—they execute a single truncated forward pass on CPU via ONNX Runtime.
          </p>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-xl border border-[#e3ddd1] bg-white p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#736e65]">
                <Layers className="h-4 w-4 text-[#9a3f2b]" />
                1. Semantic Thesaurus Pipeline
              </div>
              <p className="mt-2 text-xs leading-relaxed text-[#4f4b45]">
                Uses <strong>Qwen2.5-0.5B truncated at layer 14 of 24</strong> with{" "}
                <em>echo framing</em> (repeating the prefix after the full paragraph in one pass so
                the highlighted word attends to both left and right context). We fuse centered
                hidden states from <strong>Layer 8</strong> (lexical precision) and{" "}
                <strong>Layer 13</strong> (contextual polysemy &amp; metaphor), apply optional
                linear steering vectors (<em>register</em>, <em>intensity</em>, <em>connotation</em>
                ), and run cosine search over 53,143 sense centroids built from public-domain human
                prose. Direct WordNet antonyms are separated out, and surviving lemmas are inflected
                to match your grammar via <code className="font-mono-code">lemminflect</code>.
              </p>
            </div>

            <div className="rounded-xl border border-[#e3ddd1] bg-white p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#736e65]">
                <Cpu className="h-4 w-4 text-[#21514a]" />
                2. Best Word (Cloze) Pipeline
              </div>
              <p className="mt-2 text-xs leading-relaxed text-[#4f4b45]">
                Uses <strong>ModernBERT-large truncated at layer 26 of 28</strong> (with the masked
                language modeling decoder stripped). Because a{" "}
                <code className="font-mono-code">[MASK]</code> slot&apos;s hidden state lives in a
                predictive subspace rather than observed-word space, an offline-calibrated closed-form
                linear ridge map (<strong>W_bridge</strong>, fitted on 32,000 human prose pairs)
                projects the blank vector directly into our whitened dictionary space—supporting
                multi-token literary words, optional vibe-word vector blending, and Maximal Marginal
                Relevance (MMR) diversification with zero autoregressive decoding.
              </p>
            </div>
          </div>

          <p className="text-xs text-[#6a655d]">
            <strong>Reference Data Provenance:</strong> All dictionary entries, sense centroids,
            whitening transforms, and linear bridges were computed exclusively from public-domain
            and open-licensed human corpora (Brown Corpus, 12 Project Gutenberg works, and WordNet
            3.1). Zero AI-generated text was used to build the indexes.
          </p>
        </section>

        <div className="border-t border-[#e6e0d4] pt-6 text-xs text-[#6e6961]">
          Have questions about how your text is handled? Read our{" "}
          <button
            onClick={() => onNavigate("/privacy")}
            className="font-medium text-[#9a3f2b] underline-offset-2 hover:underline"
          >
            Privacy Policy
          </button>
          .
        </div>
      </div>
    </article>
  );
}
