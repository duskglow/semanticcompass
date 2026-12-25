import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRightLeft,
  BookOpen,
  Compass,
  Edit3,
  Eraser,
  Eye,
  HelpCircle,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Undo2,
} from "lucide-react";
import {
  fetchTransparency,
  queryBestWord,
  queryThesaurus,
  type PosFilter,
  type QueryResponse,
  type RarityTier,
  type SteeringValues,
  type TransparencyInfo,
  type WordSuggestion,
} from "./api";
import { AboutPage } from "./components/AboutPage";
import { PrivacyPage } from "./components/PrivacyPage";
import { TransparencyModal } from "./components/TransparencyModal";

type PageRoute = "/" | "/about" | "/privacy";

function normalizeRoute(pathname: string): PageRoute {
  const clean = pathname.replace(/\/+$/, "") || "/";
  if (clean === "/about") return "/about";
  if (clean === "/privacy") return "/privacy";
  return "/";
}

interface TokenSegment {
  text: string;
  start: number;
  end: number;
  kind: "word" | "blank" | "other";
}

interface ActiveTarget {
  mode: "thesaurus" | "best_word";
  start: number;
  end: number;
  label: string;
}

const TOKEN_RE = /(_{3,}|\[blank\]|[A-Za-z]+(?:'[A-Za-z]+)?)/gi;

const STARTER_PASSAGES = [
  {
    label: "Austen · Emma (Thesaurus)",
    text: "Emma Woodhouse, handsome, clever, and rich, with a comfortable home and happy disposition, seemed to unite some of the best blessings of existence; and had lived nearly twenty-one years in the world with very little to distress or vex her.",
    defaultWord: "distress",
  },
  {
    label: "Polysemy · Cold Stare",
    text: "A bitter wind rattled the shutters while the stubborn captain answered her plea with a cold stare, standing above the muddy bank of the river.",
    defaultWord: "cold",
  },
  {
    label: "Fill-in-the-Blank · Best Word",
    text: "The detective paused at the threshold, struck by a ___ silence that seemed to settle over the empty parlor as the rain tapped steadily against the glass.",
    defaultWord: "___",
  },
];

const POS_LABELS: Record<string, string> = {
  n: "noun",
  v: "verb",
  a: "adj",
  r: "adv",
};

const RARITY_STYLES: Record<RarityTier, string> = {
  common: "bg-[#ece8df] text-[#524e47]",
  standard: "bg-[#e7eef0] text-[#35535c]",
  literary: "bg-[#f3e7e2] text-[#8a3a27]",
  rare: "bg-[#ede5f2] text-[#5d3d73]",
};

function tokenizeProse(text: string): TokenSegment[] {
  const segments: TokenSegment[] = [];
  let cursor = 0;
  TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = TOKEN_RE.exec(text)) !== null) {
    if (match.index > cursor) {
      segments.push({
        text: text.slice(cursor, match.index),
        start: cursor,
        end: match.index,
        kind: "other",
      });
    }
    const raw = match[0];
    const isBlank = raw.startsWith("_") || raw.toLowerCase() === "[blank]";
    segments.push({
      text: raw,
      start: match.index,
      end: match.index + raw.length,
      kind: isBlank ? "blank" : "word",
    });
    cursor = match.index + raw.length;
  }
  if (cursor < text.length) {
    segments.push({
      text: text.slice(cursor),
      start: cursor,
      end: text.length,
      kind: "other",
    });
  }
  return segments;
}

export default function App() {
  const [route, setRoute] = useState<PageRoute>(() => normalizeRoute(window.location.pathname));
  const [text, setText] = useState(STARTER_PASSAGES[0].text);
  const [history, setHistory] = useState<string[]>([]);
  const [editorView, setEditorView] = useState<"edit" | "inspect">("edit");
  const [caretSegment, setCaretSegment] = useState<TokenSegment | null>(null);
  const [target, setTarget] = useState<ActiveTarget | null>(() => {
    const t = STARTER_PASSAGES[0].text;
    const w = STARTER_PASSAGES[0].defaultWord;
    const idx = t.indexOf(w);
    return idx >= 0 ? { mode: "thesaurus", start: idx, end: idx + w.length, label: w } : null;
  });

  // Controls
  const [posFilter, setPosFilter] = useState<PosFilter>("auto");
  const [selectedRarities, setSelectedRarities] = useState<RarityTier[]>([]);
  const [matchInflection, setMatchInflection] = useState(true);
  const [excludeAntonyms, setExcludeAntonyms] = useState(true);
  const [steering, setSteering] = useState<SteeringValues>({
    register: 0,
    intensity: 0,
    connotation: 0,
  });
  const [hintWord, setHintWord] = useState("");
  const [hintStrength, setHintStrength] = useState(0.35);
  const [diversify, setDiversify] = useState(false);
  const [showSliders, setShowSliders] = useState(true);

  // Results & UI state
  const [response, setResponse] = useState<QueryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [previewWord, setPreviewWord] = useState<string | null>(null);
  const [transparency, setTransparency] = useState<TransparencyInfo | null>(null);
  const [modalOpen, setModalOpen] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const requestSeqRef = useRef(0);

  const segments = useMemo(() => tokenizeProse(text), [text]);
  const hasBlank = useMemo(() => segments.some((s) => s.kind === "blank"), [segments]);

  const navigate = useCallback((next: PageRoute) => {
    if (next !== normalizeRoute(window.location.pathname)) {
      window.history.pushState({}, "", next);
    }
    setRoute(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  useEffect(() => {
    const onPop = () => setRoute(normalizeRoute(window.location.pathname));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Fetch live architecture transparency metadata once on mount
  useEffect(() => {
    fetchTransparency()
      .then(setTransparency)
      .catch(() => {
        // Backend may still be starting during dev
      });
  }, []);

  const runLookup = useCallback(
    async (active: ActiveTarget) => {
      const seq = ++requestSeqRef.current;
      setLoading(true);
      setError(null);
      try {
        const raritiesArg = selectedRarities.length > 0 ? selectedRarities : null;
        const res =
          active.mode === "thesaurus"
            ? await queryThesaurus({
                text,
                span_start: active.start,
                span_end: active.end,
                pos_filter: posFilter,
                rarities: raritiesArg,
                steering,
                match_inflection: matchInflection,
                exclude_antonyms: excludeAntonyms,
                top_k: 18,
              })
            : await queryBestWord({
                text,
                blank_start: active.start,
                blank_end: active.end,
                hint_word: hintWord.trim() || null,
                hint_strength: hintStrength,
                pos_filter: posFilter,
                rarities: raritiesArg,
                diversify,
                top_k: 18,
              });
        if (seq === requestSeqRef.current) {
          setResponse(res);
        }
      } catch (err) {
        if (seq === requestSeqRef.current) {
          setError(err instanceof Error ? err.message : "Lookup failed");
        }
      } finally {
        if (seq === requestSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [
      text,
      posFilter,
      selectedRarities,
      steering,
      matchInflection,
      excludeAntonyms,
      hintWord,
      hintStrength,
      diversify,
    ]
  );

  // Re-run lookup cleanly whenever target or controls change (debounced slightly for sliders/hint)
  useEffect(() => {
    if (!target) return;
    if (target.end > text.length || target.start < 0) return;
    const timer = setTimeout(() => {
      void runLookup(target);
    }, 110);
    return () => clearTimeout(timer);
  }, [target, text, runLookup]);

  const selectSegment = (seg: TokenSegment) => {
    if (seg.kind === "other") return;
    setPreviewWord(null);
    setTarget({
      mode: seg.kind === "blank" ? "best_word" : "thesaurus",
      start: seg.start,
      end: seg.end,
      label: seg.text,
    });
  };

  const applyReplacement = (suggestion: WordSuggestion) => {
    if (!target) return;
    setHistory((prev) => [...prev.slice(-19), text]);
    const nextText = text.slice(0, target.start) + suggestion.word + text.slice(target.end);
    const nextEnd = target.start + suggestion.word.length;
    setText(nextText);
    setPreviewWord(null);
    setTarget({
      mode: "thesaurus",
      start: target.start,
      end: nextEnd,
      label: suggestion.word,
    });
  };

  const handleUndo = () => {
    if (history.length === 0) return;
    const previous = history[history.length - 1];
    setHistory((prev) => prev.slice(0, -1));
    setText(previous);
    setTarget(null);
    setResponse(null);
  };

  const insertBlankAtCursor = () => {
    const el = textareaRef.current;
    const pos = el && editorView === "edit" ? el.selectionStart : text.length;
    const end = el && editorView === "edit" ? el.selectionEnd : text.length;
    const needsLeadSpace = pos > 0 && !/\s/.test(text[pos - 1]);
    const needsTrailSpace = end < text.length && !/[\s.,!?;:]/.test(text[end]);
    const inserted = `${needsLeadSpace ? " " : ""}___${needsTrailSpace ? " " : ""}`;
    const blankStart = pos + (needsLeadSpace ? 1 : 0);
    const blankEnd = blankStart + 3;

    setHistory((prev) => [...prev.slice(-19), text]);
    const nextText = text.slice(0, pos) + inserted + text.slice(end);
    setText(nextText);
    setEditorView("inspect");
    setTarget({ mode: "best_word", start: blankStart, end: blankEnd, label: "___" });
  };

  const replaceActiveWordWithBlank = () => {
    if (!target || target.mode !== "thesaurus") return;
    setHistory((prev) => [...prev.slice(-19), text]);
    const nextText = text.slice(0, target.start) + "___" + text.slice(target.end);
    setText(nextText);
    setTarget({ mode: "best_word", start: target.start, end: target.start + 3, label: "___" });
  };

  const clearAndWriteOwn = () => {
    if (text.trim()) {
      setHistory((prev) => [...prev.slice(-19), text]);
    }
    setText("");
    setTarget(null);
    setResponse(null);
    setCaretSegment(null);
    setError(null);
    setEditorView("edit");
    setTimeout(() => {
      textareaRef.current?.focus();
    }, 0);
  };

  const loadStarter = (idx: number) => {
    const s = STARTER_PASSAGES[idx];
    setHistory((prev) => [...prev.slice(-19), text]);
    setText(s.text);
    setCaretSegment(null);
    setPosFilter("auto");
    setSelectedRarities([]);
    setSteering({ register: 0, intensity: 0, connotation: 0 });
    setHintWord("");
    const pos = s.text.indexOf(s.defaultWord);
    if (pos >= 0) {
      setTarget({
        mode: s.defaultWord === "___" ? "best_word" : "thesaurus",
        start: pos,
        end: pos + s.defaultWord.length,
        label: s.defaultWord,
      });
    }
  };

  const toggleRarity = (tier: RarityTier) => {
    setSelectedRarities((prev) =>
      prev.includes(tier) ? prev.filter((t) => t !== tier) : [...prev, tier]
    );
  };

  const findSegmentAtOffset = (content: string, offset: number): TokenSegment | null => {
    const segs = tokenizeProse(content);
    for (const seg of segs) {
      if (seg.kind !== "other" && offset >= seg.start && offset <= seg.end) {
        return seg;
      }
    }
    return null;
  };

  const handleTextareaSelect = () => {
    const el = textareaRef.current;
    if (!el) return;
    let s = el.selectionStart;
    let e = el.selectionEnd;

    // Single click / caret placement: remember the word under the cursor for 1-click inspection
    if (e <= s) {
      setCaretSegment(findSegmentAtOffset(text, s));
      return;
    }

    // Trim whitespace around highlighted selection
    while (s < e && /\s/.test(text[s])) s++;
    while (e > s && /\s/.test(text[e - 1])) e--;
    const selected = text.slice(s, e);
    if (!selected || selected.length > 40) return;
    if (/^_{3,}$|^\[blank\]$/i.test(selected)) {
      setCaretSegment(null);
      setTarget({ mode: "best_word", start: s, end: e, label: selected });
    } else if (/^[A-Za-z]+(?:'[A-Za-z]+)?$/.test(selected)) {
      setCaretSegment(null);
      setTarget({ mode: "thesaurus", start: s, end: e, label: selected });
    }
  };

  const handleProseChange = (nextVal: string) => {
    const clamped = nextVal.slice(0, 1500);
    setText(clamped);
    setCaretSegment(null);

    // If the writer types or pastes a ___ blank, automatically target it for Best Word mode
    const blankMatch = /(_{3,}|\[blank\])/i.exec(clamped);
    if (blankMatch && blankMatch.index !== undefined) {
      setTarget({
        mode: "best_word",
        start: blankMatch.index,
        end: blankMatch.index + blankMatch[0].length,
        label: blankMatch[0],
      });
    } else {
      setTarget(null);
    }
  };

  const steeringActive =
    Math.abs(steering.register) > 0.01 ||
    Math.abs(steering.intensity) > 0.01 ||
    Math.abs(steering.connotation) > 0.01;

  return (
    <div className="flex min-h-screen flex-col bg-[#faf8f4] text-[#1f1e1c]">
      {/* Header */}
      <header className="border-b border-[#e6e0d4] bg-[#faf8f4]/90 backdrop-blur-sm">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-5 py-4">
          <button
            onClick={() => navigate("/")}
            className="flex items-center gap-3 text-left transition hover:opacity-85"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#1f1e1c] text-[#faf8f4]">
              <Compass className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-display text-2xl leading-none tracking-tight">
                  Semantic Compass
                </span>
                <span className="rounded-full bg-[#efeae0] px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-[#6e6961]">
                  Beta
                </span>
              </div>
              <p className="mt-0.5 text-xs text-[#6d6961]">
                Contextual Thesaurus &amp; Best-Word Finder · Middle-Layer Geometry
              </p>
            </div>
          </button>

          <nav className="flex flex-wrap items-center gap-2 sm:gap-4">
            <button
              onClick={() => navigate("/")}
              className={`text-xs font-medium transition ${
                route === "/" ? "text-[#9a3f2b]" : "text-[#5e5a53] hover:text-[#1f1e1c]"
              }`}
            >
              Tool
            </button>
            <button
              onClick={() => navigate("/about")}
              className={`text-xs font-medium transition ${
                route === "/about" ? "text-[#9a3f2b]" : "text-[#5e5a53] hover:text-[#1f1e1c]"
              }`}
            >
              About
            </button>
            <button
              onClick={() => navigate("/privacy")}
              className={`text-xs font-medium transition ${
                route === "/privacy" ? "text-[#9a3f2b]" : "text-[#5e5a53] hover:text-[#1f1e1c]"
              }`}
            >
              Privacy
            </button>

            <button
              onClick={() => setModalOpen(true)}
              className="inline-flex items-center gap-2 rounded-full border border-[#c6ded8] bg-[#e9f3f0] px-3.5 py-1.5 text-xs font-medium text-[#1f4d46] transition hover:bg-[#dcebe6]"
            >
              <ShieldCheck className="h-4 w-4" />
              <span>0% Token Generation · Inspect</span>
            </button>
          </nav>
        </div>
      </header>

      {route === "/about" ? (
        <div className="flex-1">
          <AboutPage
            onNavigate={navigate}
            onOpenAudit={() => setModalOpen(true)}
            info={transparency}
          />
        </div>
      ) : route === "/privacy" ? (
        <div className="flex-1">
          <PrivacyPage onNavigate={navigate} />
        </div>
      ) : (
        /* Main Editorial Workspace */
        <main className="mx-auto grid w-full max-w-6xl flex-1 gap-6 px-5 py-7 lg:grid-cols-12">
        {/* Left Column: Prose Canvas */}
        <section className="flex flex-col gap-4 lg:col-span-7">
          {/* Starter Passages + Clear for Own Prose */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={clearAndWriteOwn}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#1f1e1c] px-3.5 py-1 text-xs font-medium text-[#faf8f4] transition hover:bg-[#383632]"
            >
              <Edit3 className="h-3 w-3" />
              Paste / Write Your Own
            </button>
            <span className="text-xs text-[#8a847a]">or try:</span>
            {STARTER_PASSAGES.map((p, idx) => (
              <button
                key={p.label}
                onClick={() => loadStarter(idx)}
                className="rounded-full border border-[#e2dcd0] bg-[#f4f0e8] px-3 py-1 text-xs text-[#45423c] transition hover:border-[#c9bfae] hover:bg-[#ece6da]"
              >
                {p.label}
              </button>
            ))}
          </div>

          {/* Canvas Card */}
          <div className="rounded-2xl border border-[#e2dcd0] bg-white shadow-[0_2px_16px_rgba(31,30,28,0.04)]">
            {/* Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#ece7dc] px-4 py-3">
              <div className="inline-flex rounded-lg bg-[#f3efe7] p-0.5 text-xs">
                <button
                  onClick={() => setEditorView("edit")}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                    editorView === "edit"
                      ? "bg-white text-[#1f1e1c] shadow-xs"
                      : "text-[#6b665e] hover:text-[#1f1e1c]"
                  }`}
                >
                  <Edit3 className="h-3.5 w-3.5" />
                  Write / Paste
                </button>
                <button
                  onClick={() => setEditorView("inspect")}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                    editorView === "inspect"
                      ? "bg-white text-[#1f1e1c] shadow-xs"
                      : "text-[#6b665e] hover:text-[#1f1e1c]"
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" />
                  Click Words
                </button>
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={insertBlankAtCursor}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#dfd8cb] bg-[#faf8f4] px-2.5 py-1.5 text-xs font-medium text-[#3b3834] transition hover:border-[#b9afa0] hover:bg-[#f2ede3]"
                  title="Insert a ___ blank to trigger Best Word mode"
                >
                  <HelpCircle className="h-3.5 w-3.5 text-[#21514a]" />
                  Insert Blank (___)
                </button>

                {text.length > 0 && (
                  <button
                    onClick={clearAndWriteOwn}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#dfd8cb] px-2.5 py-1.5 text-xs font-medium text-[#5c5851] transition hover:bg-[#f2ede3]"
                    title="Clear prose box"
                  >
                    <Eraser className="h-3.5 w-3.5" />
                    Clear
                  </button>
                )}

                {history.length > 0 && (
                  <button
                    onClick={handleUndo}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#dfd8cb] px-2.5 py-1.5 text-xs font-medium text-[#5c5851] transition hover:bg-[#f2ede3]"
                  >
                    <Undo2 className="h-3.5 w-3.5" />
                    Undo
                  </button>
                )}
              </div>
            </div>

            {/* Interactive Prose Area */}
            <div className="min-h-[260px] p-6">
              {editorView === "inspect" ? (
                text.trim().length === 0 ? (
                  <div className="flex min-h-[200px] flex-col items-center justify-center gap-3 text-center">
                    <p className="text-sm text-[#7a756c]">
                      No prose yet—paste or write a paragraph first.
                    </p>
                    <button
                      onClick={clearAndWriteOwn}
                      className="rounded-lg bg-[#1f1e1c] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#383632]"
                    >
                      Switch to Write / Paste
                    </button>
                  </div>
                ) : (
                  <div className="font-prose text-[1.28rem] leading-[1.9] tracking-[-0.005em] text-[#22201d]">
                    {segments.map((seg, i) => {
                      const isSelected =
                        target !== null && target.start === seg.start && target.end === seg.end;
                      if (seg.kind === "other") {
                        return (
                          <span key={i} className="whitespace-pre-wrap">
                            {seg.text}
                          </span>
                        );
                      }
                      if (seg.kind === "blank") {
                        return (
                          <button
                            key={i}
                            onClick={() => selectSegment(seg)}
                            className={`mx-0.5 inline-flex items-baseline rounded-md px-2 py-0.5 font-sans text-sm font-medium transition ${
                              isSelected
                                ? "bg-[#21514a] text-white ring-2 ring-[#21514a]/25"
                                : "border border-dashed border-[#21514a] bg-[#e9f3f0] text-[#1f4d46] hover:bg-[#d8ebe6]"
                            }`}
                          >
                            {isSelected && previewWord ? previewWord : "___"}
                          </button>
                        );
                      }
                      return (
                        <button
                          key={i}
                          onClick={() => selectSegment(seg)}
                          className={`rounded px-0.5 transition ${
                            isSelected
                              ? "bg-[#9a3f2b] text-white shadow-xs"
                              : "hover:bg-[#f3e7e2] hover:text-[#7a2e1d]"
                          }`}
                        >
                          {isSelected && previewWord ? previewWord : seg.text}
                        </button>
                      );
                    })}
                  </div>
                )
              ) : (
                <textarea
                  ref={textareaRef}
                  value={text}
                  onChange={(e) => handleProseChange(e.target.value)}
                  onMouseUp={handleTextareaSelect}
                  onKeyUp={handleTextareaSelect}
                  placeholder="Paste or type your paragraph here…&#10;&#10;• Double-click or highlight any word for contextual synonyms&#10;• Type ___ anywhere to find the best missing word"
                  rows={8}
                  className="font-prose w-full resize-y bg-transparent text-[1.22rem] leading-[1.85] text-[#22201d] outline-none placeholder:text-[#a69f94]"
                />
              )}
            </div>

            {/* Footer bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#f0ebe1] px-5 py-2.5 text-xs text-[#7a756c]">
              <div className="flex flex-wrap items-center gap-2">
                {editorView === "edit" && caretSegment ? (
                  <button
                    onClick={() => selectSegment(caretSegment)}
                    className="inline-flex items-center gap-1.5 rounded-full bg-[#9a3f2b] px-3 py-1 text-xs font-medium text-white transition hover:bg-[#7f3221]"
                  >
                    {caretSegment.kind === "blank"
                      ? "Find best word for ___"
                      : `Find synonyms for “${caretSegment.text}”`}
                  </button>
                ) : (
                  <span>
                    {editorView === "edit"
                      ? "Type or paste your own prose. Double-click or highlight any word, or type ___ for a missing word."
                      : "Click any word for contextual synonyms, or click ___ to find the best missing word."}
                  </span>
                )}
              </div>
              <span className="font-mono-code text-[11px]">{text.length} / 1500</span>
            </div>
          </div>

          {/* Quick Tip Box */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#e7e1d5] bg-[#f4f0e8]/80 px-4 py-3 text-xs text-[#59554d]">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 shrink-0 text-[#9a3f2b]" />
              <span>
                {hasBlank
                  ? "Blank detected — click the green ___ marker to explore Best Word candidates."
                  : "Want to test Best Word mode? Replace any word with ___ or click Insert Blank above."}
              </span>
            </div>
            {target?.mode === "thesaurus" && (
              <button
                onClick={replaceActiveWordWithBlank}
                className="inline-flex items-center gap-1 rounded-md border border-[#d6cfc2] bg-white px-2.5 py-1 font-medium text-[#21514a] transition hover:bg-[#e9f3f0]"
              >
                <ArrowRightLeft className="h-3 w-3" />
                Blank out &ldquo;{target.label}&rdquo;
              </button>
            )}
          </div>
        </section>

        {/* Right Column: Semantic Compass Results */}
        <aside className="flex flex-col gap-4 lg:col-span-5">
          <div className="rounded-2xl border border-[#e2dcd0] bg-white p-5 shadow-[0_2px_16px_rgba(31,30,28,0.04)]">
            {/* Active Mode Header */}
            <div className="flex items-start justify-between gap-2 border-b border-[#eee9df] pb-3.5">
              <div>
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ${
                      target?.mode === "best_word"
                        ? "bg-[#e7f2ef] text-[#21514a]"
                        : "bg-[#f5e8e3] text-[#9a3f2b]"
                    }`}
                  >
                    {target?.mode === "best_word" ? "Best Word (Cloze)" : "Semantic Thesaurus"}
                  </span>
                  {response?.inferred_pos && (
                    <span className="rounded bg-[#f2eee6] px-1.5 py-0.5 text-[11px] text-[#66615a]">
                      {POS_LABELS[response.inferred_pos] ?? response.inferred_pos}
                      {response.inferred_ptb_tag ? ` · ${response.inferred_ptb_tag}` : ""}
                    </span>
                  )}
                </div>
                <h2 className="font-display mt-1.5 text-2xl text-[#1f1e1c]">
                  {target
                    ? target.mode === "best_word"
                      ? "Best fit for blank"
                      : `Neighbors for “${target.label}”`
                    : "Select a word or blank"}
                </h2>
              </div>

              {response && (
                <span className="font-mono-code rounded-md bg-[#f5f2eb] px-2 py-1 text-[11px] text-[#6d6860]">
                  {response.latency_ms.toFixed(0)} ms
                </span>
              )}
            </div>

            {/* Mode-Specific Controls */}
            {target?.mode === "thesaurus" && (
              <div className="mt-4 space-y-3 border-b border-[#eee9df] pb-4">
                <div className="flex items-center justify-between">
                  <button
                    onClick={() => setShowSliders((v) => !v)}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#4a4640] hover:text-[#1f1e1c]"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5 text-[#9a3f2b]" />
                    Directional Nuance Steering
                  </button>
                  {steeringActive && (
                    <button
                      onClick={() => setSteering({ register: 0, intensity: 0, connotation: 0 })}
                      className="inline-flex items-center gap-1 text-[11px] text-[#9a3f2b] hover:underline"
                    >
                      <RotateCcw className="h-3 w-3" />
                      Reset
                    </button>
                  )}
                </div>

                {showSliders && (
                  <div className="space-y-2.5 rounded-xl bg-[#faf8f4] p-3">
                    {(
                      [
                        ["register", "Casual", "Formal"],
                        ["intensity", "Subtle", "Vivid"],
                        ["connotation", "Harsh", "Warm"],
                      ] as const
                    ).map(([key, leftLbl, rightLbl]) => (
                      <div key={key} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                        <span className="col-span-3 text-right text-[#6e6961]">{leftLbl}</span>
                        <input
                          type="range"
                          min={-0.45}
                          max={0.45}
                          step={0.05}
                          value={steering[key]}
                          onChange={(e) =>
                            setSteering((prev) => ({ ...prev, [key]: parseFloat(e.target.value) }))
                          }
                          className="col-span-6 h-1.5 cursor-pointer"
                        />
                        <span className="col-span-3 text-[#6e6961]">{rightLbl}</span>
                      </div>
                    ))}
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-[#59554d]">
                  <label className="inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={matchInflection}
                      onChange={(e) => setMatchInflection(e.target.checked)}
                      className="accent-[#9a3f2b]"
                    />
                    Match tense &amp; case
                  </label>
                  <label className="inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={excludeAntonyms}
                      onChange={(e) => setExcludeAntonyms(e.target.checked)}
                      className="accent-[#9a3f2b]"
                    />
                    Hide antonyms
                  </label>
                </div>
              </div>
            )}

            {target?.mode === "best_word" && (
              <div className="mt-4 space-y-3 border-b border-[#eee9df] pb-4">
                <div>
                  <label className="mb-1 flex items-center gap-1.5 text-xs font-semibold text-[#4a4640]">
                    <Sparkles className="h-3.5 w-3.5 text-[#21514a]" />
                    Optional tip-of-the-tongue vibe
                  </label>
                  <input
                    type="text"
                    value={hintWord}
                    onChange={(e) => setHintWord(e.target.value)}
                    placeholder="e.g. ominous, gentle, abrupt, melancholy..."
                    className="w-full rounded-lg border border-[#dfd8cb] bg-[#faf8f4] px-3 py-1.5 text-xs text-[#1f1e1c] outline-none focus:border-[#21514a]"
                  />
                </div>
                {hintWord.trim() && (
                  <div className="flex items-center gap-2 text-[11px] text-[#6e6961]">
                    <span>Context</span>
                    <input
                      type="range"
                      min={0.1}
                      max={0.7}
                      step={0.05}
                      value={hintStrength}
                      onChange={(e) => setHintStrength(parseFloat(e.target.value))}
                      className="flex-1 cursor-pointer"
                    />
                    <span>Vibe ({hintStrength.toFixed(2)})</span>
                  </div>
                )}
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-[#59554d]">
                  <input
                    type="checkbox"
                    checked={diversify}
                    onChange={(e) => setDiversify(e.target.checked)}
                    className="accent-[#21514a]"
                  />
                  Diversify semantic angles (MMR)
                </label>
              </div>
            )}

            {/* Shared POS & Rarity Filters */}
            {target && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#eee9df] pb-3 text-[11px]">
                <div className="flex flex-wrap items-center gap-1">
                  {(
                    [
                      ["auto", "Auto"],
                      ["any", "Any"],
                      ["n", "Noun"],
                      ["v", "Verb"],
                      ["a", "Adj"],
                      ["r", "Adv"],
                    ] as const
                  ).map(([code, lbl]) => (
                    <button
                      key={code}
                      onClick={() => setPosFilter(code)}
                      className={`rounded-md px-2 py-1 font-medium transition ${
                        posFilter === code
                          ? "bg-[#1f1e1c] text-white"
                          : "bg-[#f3efe7] text-[#635e56] hover:bg-[#e8e2d7]"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-1">
                  {(["common", "standard", "literary", "rare"] as const).map((tier) => {
                    const active = selectedRarities.includes(tier);
                    return (
                      <button
                        key={tier}
                        onClick={() => toggleRarity(tier)}
                        className={`rounded-md px-2 py-0.5 capitalize transition ${
                          active
                            ? "ring-1 ring-[#1f1e1c] " + RARITY_STYLES[tier]
                            : "bg-[#f6f3ec] text-[#7a756c] hover:text-[#1f1e1c]"
                        }`}
                      >
                        {tier}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Suggestions List */}
            <div className="mt-3">
              {error && (
                <div className="rounded-lg border border-[#e7c4bc] bg-[#fdf1ee] px-3 py-2 text-xs text-[#8f2d1b]">
                  {error}
                </div>
              )}

              {!target && (
                <p className="py-10 text-center text-sm text-[#8a847a]">
                  Click any word in the paragraph—or insert a <code className="font-mono-code">___</code>{" "}
                  blank—to inspect contextual neighbors.
                </p>
              )}

              {target && loading && !response && (
                <p className="py-10 text-center text-xs text-[#8a847a]">
                  Computing middle-layer activations on CPU…
                </p>
              )}

              {target && response && (
                <div className={`space-y-1.5 transition-opacity ${loading ? "opacity-60" : "opacity-100"}`}>
                  {response.suggestions.length === 0 ? (
                    <p className="py-8 text-center text-xs text-[#8a847a]">
                      No matches under current filters—try switching POS to Any or clearing rarity filters.
                    </p>
                  ) : (
                    response.suggestions.map((s) => (
                      <button
                        key={`${s.lemma}-${s.word}`}
                        onClick={() => applyReplacement(s)}
                        onMouseEnter={() => setPreviewWord(s.word)}
                        onMouseLeave={() => setPreviewWord(null)}
                        className="group flex w-full flex-col rounded-xl border border-transparent bg-[#faf8f4] px-3.5 py-2.5 text-left transition hover:border-[#d9d0c1] hover:bg-[#f3eee4]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-baseline gap-2">
                            <span className="font-prose text-lg font-medium text-[#1f1e1c] group-hover:text-[#9a3f2b]">
                              {s.word}
                            </span>
                            {s.word.toLowerCase() !== s.lemma && (
                              <span className="text-[11px] text-[#8a847a]">({s.lemma})</span>
                            )}
                          </div>
                          <div className="flex items-center gap-2">
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-medium capitalize ${
                                RARITY_STYLES[s.rarity]
                              }`}
                            >
                              {s.rarity}
                            </span>
                            <span className="font-mono-code w-10 text-right text-[11px] text-[#6d6860]">
                              {Math.round(Math.max(0, s.score) * 100)}%
                            </span>
                          </div>
                        </div>
                        {s.gloss && (
                          <p className="mt-0.5 line-clamp-1 text-xs text-[#6f6a62]">{s.gloss}</p>
                        )}
                      </button>
                    ))
                  )}
                </div>
              )}

              {/* Separate Antonyms Strip */}
              {response && response.antonyms.length > 0 && (
                <div className="mt-4 border-t border-[#eee9df] pt-3">
                  <div className="text-[11px] font-medium text-[#7a756c]">
                    Direct antonyms (filtered out):
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {response.antonyms.map((ant) => (
                      <span
                        key={ant}
                        className="rounded-md bg-[#f4f0e8] px-2 py-0.5 text-[11px] text-[#66615a]"
                      >
                        {ant}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </aside>
      </main>
      )}

      {/* Minimal Editorial Footer */}
      <footer className="border-t border-[#e6e0d4] bg-[#f5f1e9]/70">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-5 py-4 text-xs text-[#6e6961]">
          <div>
            <span className="font-medium text-[#3c3a36]">semanticcompass.com</span> · Free during
            beta · No AI training on your writing
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <button onClick={() => navigate("/about")} className="hover:text-[#1f1e1c]">
              About
            </button>
            <button onClick={() => navigate("/privacy")} className="hover:text-[#1f1e1c]">
              Privacy Policy
            </button>
            <button onClick={() => setModalOpen(true)} className="hover:text-[#1f1e1c]">
              Model Audit
            </button>
          </div>
        </div>
      </footer>

      <TransparencyModal
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        info={transparency}
      />
    </div>
  );
}
