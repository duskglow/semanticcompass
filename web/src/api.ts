export type PosFilter = "auto" | "any" | "n" | "v" | "a" | "r";
export type RarityTier = "common" | "standard" | "literary" | "rare";

export interface SteeringValues {
  register: number;
  intensity: number;
  connotation: number;
}

export interface WordSuggestion {
  word: string;
  lemma: string;
  score: number;
  pos_tags: string[];
  rarity: RarityTier;
  gloss: string;
}

export interface QueryResponse {
  mode: "thesaurus" | "best_word";
  target_word: string;
  inferred_pos: string | null;
  inferred_ptb_tag: string | null;
  latency_ms: number;
  suggestions: WordSuggestion[];
  antonyms: string[];
}

export interface TransparencyInfo {
  zero_token_generation: boolean;
  runtime_ml_dependencies: string[];
  pytorch_loaded: boolean;
  vocab_size: number;
  data_provenance: {
    corpora: string[];
    ai_generated_text_used: boolean;
    held_out_eval_corpus: string;
  };
  models: {
    thesaurus: {
      backbone: string;
      truncated_layers: string;
      tapped_layers: number[];
      onnx_file: string;
      size_mb: number;
      no_lm_head_verified: boolean;
    };
    best_word: {
      backbone: string;
      truncated_layers: string;
      onnx_file: string;
      size_mb: number;
      no_lm_head_verified: boolean;
    };
  };
}

async function postJson<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function queryThesaurus(params: {
  text: string;
  span_start: number;
  span_end: number;
  pos_filter: PosFilter;
  rarities: RarityTier[] | null;
  steering: SteeringValues;
  match_inflection: boolean;
  exclude_antonyms: boolean;
  top_k?: number;
}): Promise<QueryResponse> {
  return postJson<QueryResponse>("/api/thesaurus", params);
}

export function queryBestWord(params: {
  text: string;
  blank_start: number;
  blank_end: number;
  hint_word: string | null;
  hint_strength: number;
  pos_filter: PosFilter;
  rarities: RarityTier[] | null;
  diversify: boolean;
  top_k?: number;
}): Promise<QueryResponse> {
  return postJson<QueryResponse>("/api/best-word", params);
}

export async function fetchTransparency(): Promise<TransparencyInfo> {
  const res = await fetch("/api/transparency");
  if (!res.ok) throw new Error(`Failed to fetch architecture info (${res.status})`);
  return (await res.json()) as TransparencyInfo;
}
