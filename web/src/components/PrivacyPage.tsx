import { ArrowLeft, ShieldCheck } from "lucide-react";

interface Props {
  onNavigate: (path: "/" | "/about" | "/privacy") => void;
}

export function PrivacyPage({ onNavigate }: Props) {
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
        <div className="mb-2 inline-flex items-center gap-1.5 rounded-full bg-[#e9f3f0] px-2.5 py-0.5 text-xs font-medium text-[#1f4d46]">
          <ShieldCheck className="h-3.5 w-3.5" />
          Plain-English Privacy Policy
        </div>
        <h1 className="font-display text-4xl leading-tight text-[#1f1e1c] sm:text-5xl">
          Privacy Policy
        </h1>
        <p className="mt-2 text-xs text-[#757068]">
          Last updated: December 2026 · semanticcompass.com (Beta)
        </p>
      </header>

      <div className="mt-8 space-y-6 text-[15px] leading-relaxed text-[#35332f]">
        {/* TL;DR Summary Card */}
        <div className="rounded-2xl border border-[#c6ded8] bg-[#e9f3f0]/60 p-5 text-sm text-[#1e433d]">
          <p className="font-semibold">The short version:</p>
          <p className="mt-1.5">
            We will <strong>not</strong> train AI models on your writing, and we have{" "}
            <strong>no interest in keeping your data</strong>. We may use anonymized or aggregate
            product results (such as suggestion performance, filter usage, and error diagnostics) to
            improve Semantic Compass.
          </p>
        </div>

        <section className="space-y-2">
          <h2 className="font-display text-2xl text-[#1f1e1c]">1. No AI Training on Your Writing</h2>
          <p>
            We do not train, fine-tune, or distill any language models on the text you enter into
            Semantic Compass. Our production models are static, truncated, non-generative ONNX
            graphs that perform read-only directional analysis. Your prose remains yours.
          </p>
        </section>

        <section className="space-y-2">
          <h2 className="font-display text-2xl text-[#1f1e1c]">
            2. Ephemeral Processing — We Don&apos;t Keep Your Manuscripts
          </h2>
          <p>
            When you submit a paragraph for a Semantic Thesaurus or Best Word lookup, the text is
            held briefly in volatile server memory to compute its middle-layer semantic vector and
            return dictionary suggestions, then discarded. We have no interest in storing, building
            a profile from, or selling your writing.
          </p>
        </section>

        <section className="space-y-2">
          <h2 className="font-display text-2xl text-[#1f1e1c]">
            3. Using Results to Improve the Product
          </h2>
          <p>
            To make Semantic Compass sharper and more reliable for writers, we may collect or analyze
            limited, non-manuscript result data—such as which dictionary suggestions work well,
            anonymized ranking/scoring statistics, feature usage (e.g., nuance sliders or part-of-speech
            filters), latency metrics, and technical error reports. We use this strictly to improve
            search quality, fix bugs, and refine our lexicon—never to train generative models or
            reconstruct your writing.
          </p>
        </section>

        <section className="space-y-2">
          <h2 className="font-display text-2xl text-[#1f1e1c]">
            4. Operational &amp; Security Data
          </h2>
          <p>
            Like any public web service, our web server and reverse proxy temporarily process
            standard technical request metadata (such as your IP address for in-memory rate limiting
            and abuse prevention, HTTP status codes, and response times) to keep the site fast and
            available. We do not run third-party advertising trackers or sell visitor data.
          </p>
        </section>

        <section className="space-y-2">
          <h2 className="font-display text-2xl text-[#1f1e1c]">5. Open-Source Verification</h2>
          <p>
            Because writers should not have to take privacy claims on faith, Semantic Compass is
            developed with public source inspection in mind. You can review the exact serving code,
            automated non-generative tests, and live runtime architecture directly.
          </p>
        </section>

        <section className="space-y-2">
          <h2 className="font-display text-2xl text-[#1f1e1c]">6. Changes During &amp; After Beta</h2>
          <p>
            Semantic Compass is currently in beta. If we introduce accounts, optional paid plans
            after beta, or change how data is handled, we will update this policy clearly and revise
            the &ldquo;Last updated&rdquo; date above before those changes take effect.
          </p>
        </section>

        <div className="border-t border-[#e6e0d4] pt-6 text-xs text-[#6e6961]">
          Want to learn how the non-generative engine works? Visit the{" "}
          <button
            onClick={() => onNavigate("/about")}
            className="font-medium text-[#9a3f2b] underline-offset-2 hover:underline"
          >
            About page
          </button>
          .
        </div>
      </div>
    </article>
  );
}
