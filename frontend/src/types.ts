export type RetrievalMode = "bm25" | "dense" | "hybrid" | "hybrid_rerank";
export type LLMBackend = "extractive" | "ollama" | "openai" | "gemini";
export type ClaimVerdict = "SUPPORTED" | "UNSUPPORTED" | "CONTRADICTED";

export interface DocumentChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  source_filename: string;
  section: string;
  page: number | null;
  chunk_index: number;
  text: string;
  word_count: number;
}

export interface DocumentInfo {
  doc_id: string;
  title: string;
  source_filename: string;
  chunk_count: number;
  total_words: number;
  preview: string;
}

export interface RetrievedChunk {
  chunk: DocumentChunk;
  rank: number;
  bm25_score: number;
  dense_score: number;
  rrf_score: number;
  rerank_score: number;
  final_score: number;
}

export interface ClaimVerification {
  claim_id: string;
  text: string;
  cited_indices: number[];
  verdict: ClaimVerdict;
  entailment_score: number;
  neutral_score: number;
  contradiction_score: number;
  best_evidence_chunk_id: string | null;
  best_evidence_snippet: string;
  explanation: string;
  re_retrieved: boolean;
}

export interface StageLatency {
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  verification_ms: number;
  guardrail_ms: number;
  total_ms: number;
}

export interface QueryRequest {
  query: string;
  retrieval_mode: RetrievalMode;
  top_k: number;
  enable_guardrail: boolean;
  llm_backend?: LLMBackend;
  inject_hallucination: boolean;
}

export interface QueryResponse {
  query: string;
  retrieval_mode: RetrievalMode;
  llm_backend_used: string;
  raw_answer: string;
  guarded_answer: string;
  abstained: boolean;
  raw_faithfulness: number;
  guarded_faithfulness: number;
  supported_count: number;
  unsupported_count: number;
  contradicted_count: number;
  claims: ClaimVerification[];
  evidence: RetrievedChunk[];
  latency: StageLatency;
  backends: Record<string, string>;
}

export interface ModeEvalMetrics {
  mode: RetrievalMode;
  guardrail_enabled: boolean;
  num_queries: number;
  recall_at_3: number;
  recall_at_5: number;
  mrr: number;
  ndcg_at_5: number;
  faithfulness: number;
  abstention_accuracy: number;
  hallucination_catch_rate: number;
  mean_latency_ms: number;
  p95_latency_ms: number;
}

export interface EvalQueryResult {
  id: string;
  question: string;
  category: string;
  answerable: boolean;
  recall_at_3: number;
  recall_at_5: number;
  reciprocal_rank: number;
  ndcg_at_5: number;
  faithfulness: number;
  abstained: boolean;
  contradiction_caught: boolean | null;
  latency_ms: number;
}

export interface EvalSummary {
  generated_at: string;
  corpus_doc_count: number;
  corpus_chunk_count: number;
  benchmark_size: number;
  backends: Record<string, string>;
  modes: ModeEvalMetrics[];
  per_query_best_mode: EvalQueryResult[];
}

export interface QueryHistoryItem {
  timestamp: string;
  query: string;
  retrieval_mode: RetrievalMode;
  llm_backend_used: string;
  raw_faithfulness: number;
  guarded_faithfulness: number;
  abstained: boolean;
  total_ms: number;
  claim_counts: Record<string, number>;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  doc_count: number;
  chunk_count: number;
  backends: Record<string, string>;
  offline_mode: boolean;
}
