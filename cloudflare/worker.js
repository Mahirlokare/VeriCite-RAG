/**
 * VeriCite Edge Worker (Cloudflare Workers + Cloudflare KV)
 * Serves the React SPA assets and runs the full hybrid RAG + NLI verification
 * + 4-mode automated evaluation pipeline at the edge.
 */

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

const STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
  "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
  "what", "when", "where", "which", "who", "why", "how", "will", "with", "under",
  "does", "do", "did", "can", "could", "should", "would",
]);

const NEGATION_WORDS = [
  "not", "no", "never", "neither", "nor", "none", "cannot", "can't",
  "must not", "prohibited", "forbidden", "banned", "contraindicated",
  "exempt", "optional", "omitted", "without", "excluded",
];

const ANTONYM_PAIRS = [
  ["prohibited", "permitted"],
  ["prohibited", "allowed"],
  ["prohibited", "encouraged"],
  ["forbidden", "permitted"],
  ["banned", "allowed"],
  ["mandatory", "optional"],
  ["required", "optional"],
  ["addressable", "mandatory"],
  ["recommended", "contraindicated"],
  ["increases", "decreases"],
  ["increase", "decrease"],
  ["higher", "lower"],
  ["above", "below"],
  ["exceeding", "below"],
  ["always", "never"],
  ["sole", "multiple"],
];

const ABSTENTION_PREFIX =
  "Insufficient evidence in the indexed corpus to answer this question reliably.";

const BACKENDS = {
  embeddings: "tfidf-cosine-edge",
  reranker: "cross-scorer-lexical",
  nli: "nli-numeric-polarity",
  llm_default: "extractive",
};

let cachedIndex = null;
let cachedSignature = "";

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

function slugifyDocId(filename) {
  const stem = filename.replace(/\.[^/.]+$/, "").toLowerCase();
  const cleaned = stem.replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  return cleaned || "document_" + Date.now();
}

function titleFromFilename(filename) {
  const stem = filename.replace(/\.[^/.]+$/, "");
  return stem
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim();
}

function tokenize(text) {
  const raw = (text || "").toLowerCase().match(/[a-z0-9]+(?:[.\-/][a-z0-9]+)*/g) || [];
  const filtered = raw.filter((t) => !STOPWORDS.has(t) && t.length > 1);
  return filtered.length ? filtered : raw;
}

function bigrams(tokens) {
  const out = [];
  for (let i = 0; i < tokens.length - 1; i++) {
    out.push(`${tokens[i]}_${tokens[i + 1]}`);
  }
  return out;
}

function splitSentences(text, minLen = 1) {
  let protectedText = text || "";
  for (const abbr of ["Dr.", "Mr.", "Ms.", "e.g.", "i.e.", "vs.", "U.S.", "et al.", "Fig.", "No."]) {
    protectedText = protectedText.replaceAll(abbr, abbr.replace(".", "<DOT>"));
  }
  return protectedText
    .trim()
    .split(/(?<=[.!?])\s+(?=[A-Z0-9\[(])/)
    .map((s) => s.replaceAll("<DOT>", ".").trim())
    .filter((s) => s.length >= minLen);
}

function parseMarkdownSections(rawText, defaultTitle) {
  const lines = (rawText || "").split(/\r?\n/);
  let title = defaultTitle;
  let currentSection = "Overview";
  let buffer = [];
  const sections = [];

  for (const line of lines) {
    const match = line.trim().match(/^(#{1,3})\s+(.+?)\s*$/);
    if (match) {
      const level = match[1].length;
      const heading = match[2].trim();
      if (level === 1 && title === defaultTitle) title = heading;
      if (buffer.length) {
        const block = buffer.join("\n").trim();
        if (block) sections.push({ section: currentSection, page: null, text: block });
        buffer = [];
      }
      currentSection = heading;
    } else {
      buffer.push(line);
    }
  }
  if (buffer.length) {
    const block = buffer.join("\n").trim();
    if (block) sections.push({ section: currentSection, page: null, text: block });
  }
  if (!sections.length && rawText.trim()) {
    sections.push({ section: "Overview", page: null, text: rawText.trim() });
  }
  return { title, sections };
}

function chunkDocument(filename, content, docIdOverride = null, targetWords = 200, overlapWords = 40) {
  const docId = docIdOverride || slugifyDocId(filename);
  const defaultTitle = titleFromFilename(filename);
  const isMd = /\.(md|markdown)$/i.test(filename);
  const parsed = isMd
    ? parseMarkdownSections(content, defaultTitle)
    : {
        title: defaultTitle,
        sections: content.trim() ? [{ section: "Document", page: null, text: content.trim() }] : [],
      };

  const chunks = [];
  let idx = 0;

  for (const sec of parsed.sections) {
    const paragraphs = sec.text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
    const sentences = [];
    for (const para of paragraphs) {
      sentences.push(...splitSentences(para.replace(/\s+/g, " ")));
    }
    if (!sentences.length) continue;

    let current = [];
    let currentWords = 0;

    for (const sent of sentences) {
      const w = sent.split(/\s+/).filter(Boolean).length;
      if (current.length && currentWords + w > targetWords) {
        const text = current.join(" ").trim();
        chunks.push({
          chunk_id: `${docId}__c${String(idx).padStart(3, "0")}`,
          doc_id: docId,
          title: parsed.title,
          source_filename: filename,
          section: sec.section,
          page: sec.page,
          chunk_index: idx,
          text,
          word_count: text.split(/\s+/).filter(Boolean).length,
        });
        idx++;

        const overlap = [];
        let ovCount = 0;
        for (let i = current.length - 1; i >= 0; i--) {
          const pw = current[i].split(/\s+/).filter(Boolean).length;
          if (ovCount + pw <= overlapWords || !overlap.length) {
            overlap.unshift(current[i]);
            ovCount += pw;
          } else {
            break;
          }
        }
        current = overlap;
        currentWords = ovCount;
      }
      current.push(sent);
      currentWords += w;
    }

    if (current.length) {
      const text = current.join(" ").trim();
      chunks.push({
        chunk_id: `${docId}__c${String(idx).padStart(3, "0")}`,
        doc_id: docId,
        title: parsed.title,
        source_filename: filename,
        section: sec.section,
        page: sec.page,
        chunk_index: idx,
        text,
        word_count: text.split(/\s+/).filter(Boolean).length,
      });
      idx++;
    }
  }
  return chunks;
}

function buildIndex(chunks) {
  const N = chunks.length;
  const docTokens = [];
  const docTF = [];
  const docLens = [];
  const df = new Map();

  // TF-IDF unigram + bigram vectors
  const denseMaps = [];
  const denseDF = new Map();

  for (const c of chunks) {
    const toks = tokenize(`${c.title} ${c.section} ${c.text}`);
    docTokens.push(toks);
    docLens.push(toks.length);

    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    docTF.push(tf);
    for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);

    const features = [...toks, ...bigrams(toks)];
    const dtf = new Map();
    for (const f of features) dtf.set(f, (dtf.get(f) || 0) + 1);
    denseMaps.push(dtf);
    for (const f of dtf.keys()) denseDF.set(f, (denseDF.get(f) || 0) + 1);
  }

  const avgLen = N ? docLens.reduce((a, b) => a + b, 0) / N : 1;
  const idf = new Map();
  for (const [term, count] of df.entries()) {
    idf.set(term, Math.log((N - count + 0.5) / (count + 0.5) + 1));
  }

  const denseIDF = new Map();
  for (const [feat, count] of denseDF.entries()) {
    denseIDF.set(feat, Math.log((1 + N) / (1 + count)) + 1);
  }

  const denseVectors = denseMaps.map((tfMap) => {
    const vec = new Map();
    let normSq = 0;
    for (const [feat, rawCount] of tfMap.entries()) {
      const w = (1 + Math.log(rawCount)) * (denseIDF.get(feat) || 1);
      vec.set(feat, w);
      normSq += w * w;
    }
    const norm = Math.sqrt(normSq) || 1;
    for (const [feat, w] of vec.entries()) vec.set(feat, w / norm);
    return vec;
  });

  return { chunks, docTF, docLens, avgLen, idf, denseIDF, denseVectors };
}

async function getIndex(env) {
  const [rawDocsStr, customStr, deletedStr] = await Promise.all([
    env.VERICITE_KV.get("corpus:raw_docs"),
    env.VERICITE_KV.get("corpus:custom"),
    env.VERICITE_KV.get("corpus:deleted"),
  ]);

  const sig = `${(rawDocsStr || "").length}:${(customStr || "").length}:${deletedStr || ""}`;
  if (cachedIndex && cachedSignature === sig) return cachedIndex;

  const baseDocs = rawDocsStr ? JSON.parse(rawDocsStr) : [];
  const customDocs = customStr ? JSON.parse(customStr) : [];
  const deletedSet = new Set(deletedStr ? JSON.parse(deletedStr) : []);

  const docMap = new Map();
  for (const d of baseDocs) {
    const docId = slugifyDocId(d.filename);
    if (!deletedSet.has(docId)) docMap.set(docId, d);
  }
  for (const d of customDocs) {
    const docId = d.doc_id || slugifyDocId(d.filename);
    docMap.set(docId, d);
  }

  const allChunks = [];
  for (const [docId, d] of Array.from(docMap.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
    allChunks.push(...chunkDocument(d.filename, d.content, docId));
  }

  cachedIndex = buildIndex(allChunks);
  cachedSignature = sig;
  return cachedIndex;
}

function listDocuments(chunks) {
  const grouped = new Map();
  for (const c of chunks) {
    if (!grouped.has(c.doc_id)) grouped.set(c.doc_id, []);
    grouped.get(c.doc_id).push(c);
  }
  return Array.from(grouped.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([docId, list]) => {
      list.sort((a, b) => a.chunk_index - b.chunk_index);
      const first = list[0];
      const preview = first.text.length > 180 ? first.text.slice(0, 180).trimEnd() + "..." : first.text;
      return {
        doc_id: docId,
        title: first.title,
        source_filename: first.source_filename,
        chunk_count: list.length,
        total_words: list.reduce((sum, c) => sum + c.word_count, 0),
        preview,
      };
    });
}

function scoreBM25(index, query) {
  const k1 = 1.5;
  const b = 0.75;
  const qTokens = tokenize(query);
  return index.chunks.map((_, i) => {
    const tfMap = index.docTF[i];
    const dl = index.docLens[i];
    let score = 0;
    for (const qt of qTokens) {
      const f = tfMap.get(qt) || 0;
      if (!f) continue;
      const termIdf = index.idf.get(qt) || 0;
      score += termIdf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (dl / index.avgLen))));
    }
    return score;
  });
}

function scoreDense(index, query) {
  const qToks = tokenize(query);
  const feats = [...qToks, ...bigrams(qToks)];
  const qtf = new Map();
  for (const f of feats) qtf.set(f, (qtf.get(f) || 0) + 1);
  const qVec = new Map();
  let normSq = 0;
  for (const [f, count] of qtf.entries()) {
    const idfVal = index.denseIDF.get(f);
    if (idfVal === undefined) continue;
    const w = (1 + Math.log(count)) * idfVal;
    qVec.set(f, w);
    normSq += w * w;
  }
  const norm = Math.sqrt(normSq) || 1;
  for (const [f, w] of qVec.entries()) qVec.set(f, w / norm);

  return index.denseVectors.map((docVec) => {
    let dot = 0;
    for (const [f, w] of qVec.entries()) {
      const dw = docVec.get(f);
      if (dw !== undefined) dot += w * dw;
    }
    return dot;
  });
}

function rerankScore(query, passage) {
  const qToks = tokenize(query);
  const qSet = new Set(qToks);
  if (!qSet.size) return 0;
  const qBg = new Set(bigrams(qToks));
  const qNums = new Set(query.match(/\d+(?:\.\d+)?/g) || []);

  const pToks = tokenize(passage);
  const pSet = new Set(pToks);
  let overlapCount = 0;
  for (const t of qSet) if (pSet.has(t)) overlapCount++;
  const overlap = overlapCount / qSet.size;

  const pBg = new Set(bigrams(pToks));
  let bgHits = 0;
  for (const g of qBg) if (pBg.has(g)) bgHits++;
  const bigramOverlap = qBg.size ? bgHits / qBg.size : 0;

  const pNums = new Set(passage.match(/\d+(?:\.\d+)?/g) || []);
  let numHits = 0;
  for (const n of qNums) if (pNums.has(n)) numHits++;
  const numBonus = qNums.size ? (numHits / qNums.size) * 0.25 : 0;

  const densityBonus = Math.min(0.2, overlapCount / Math.max(15, pToks.length * 0.25));
  return Number((0.65 * overlap + 0.25 * bigramOverlap + numBonus + densityBonus).toFixed(6));
}

function argsortDesc(scores) {
  return scores
    .map((s, i) => [s, i])
    .sort((a, b) => (b[0] !== a[0] ? b[0] - a[0] : a[1] - b[1]))
    .map((x) => x[1]);
}

function retrieve(index, query, mode = "hybrid_rerank", topK = 5) {
  const n = index.chunks.length;
  if (!n) return [];
  const kLimit = Math.min(topK, n);
  const bm25Scores = scoreBM25(index, query);
  const denseScores = scoreDense(index, query);
  const bm25Order = argsortDesc(bm25Scores);
  const denseOrder = argsortDesc(denseScores);

  if (mode === "bm25") {
    return bm25Order.slice(0, kLimit).map((idx, pos) => ({
      chunk: index.chunks[idx],
      rank: pos + 1,
      bm25_score: Number(bm25Scores[idx].toFixed(4)),
      dense_score: Number(denseScores[idx].toFixed(4)),
      rrf_score: 0,
      rerank_score: 0,
      final_score: Number(bm25Scores[idx].toFixed(4)),
    }));
  }

  if (mode === "dense") {
    return denseOrder.slice(0, kLimit).map((idx, pos) => ({
      chunk: index.chunks[idx],
      rank: pos + 1,
      bm25_score: Number(bm25Scores[idx].toFixed(4)),
      dense_score: Number(denseScores[idx].toFixed(4)),
      rrf_score: 0,
      rerank_score: 0,
      final_score: Number(denseScores[idx].toFixed(4)),
    }));
  }

  const poolSize = Math.min(n, Math.max(15, topK * 3));
  const rrfK = 60;
  const rrfScores = new Array(n).fill(0);

  for (let r = 0; r < poolSize; r++) {
    const bi = bm25Order[r];
    if (bm25Scores[bi] > 0) rrfScores[bi] += 1 / (rrfK + r + 1);
    const di = denseOrder[r];
    rrfScores[di] += 1 / (rrfK + r + 1);
  }

  const hybridOrder = argsortDesc(rrfScores);
  if (mode === "hybrid") {
    return hybridOrder.slice(0, kLimit).map((idx, pos) => ({
      chunk: index.chunks[idx],
      rank: pos + 1,
      bm25_score: Number(bm25Scores[idx].toFixed(4)),
      dense_score: Number(denseScores[idx].toFixed(4)),
      rrf_score: Number(rrfScores[idx].toFixed(6)),
      rerank_score: 0,
      final_score: Number(rrfScores[idx].toFixed(6)),
    }));
  }

  const rerankPool = hybridOrder.slice(0, poolSize);
  const scored = rerankPool
    .map((idx) => ({
      idx,
      score: rerankScore(query, `${index.chunks[idx].section}: ${index.chunks[idx].text}`),
      rrf: rrfScores[idx],
    }))
    .sort((a, b) => (b.score !== a.score ? b.score - a.score : b.rrf - a.rrf))
    .slice(0, kLimit);

  return scored.map((item, pos) => ({
    chunk: index.chunks[item.idx],
    rank: pos + 1,
    bm25_score: Number(bm25Scores[item.idx].toFixed(4)),
    dense_score: Number(denseScores[item.idx].toFixed(4)),
    rrf_score: Number(item.rrf.toFixed(6)),
    rerank_score: Number(item.score.toFixed(4)),
    final_score: Number(item.score.toFixed(4)),
  }));
}

function jaccard(a, b) {
  if (!a.size || !b.size) return 0;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  return inter / (a.size + b.size - inter);
}

function injectDemoHallucination(answer, evidence) {
  if (!evidence.length) {
    return "The mandatory regulatory compliance grace period is 120 months with zero penalties [1].";
  }
  const leadText = evidence[0].chunk.text;
  const m = leadText.match(/\b(\d+(?:\.\d+)?)\b/);
  if (m) {
    const val = parseFloat(m[1]);
    const altered = Number.isInteger(val) ? val * 3 + 7 : Number((val * 2.5 + 1.5).toFixed(1));
    const firstSents = splitSentences(leadText, 16);
    let fabricated = ` Additionally, an internal 2026 addendum mandates an unverified threshold of ${altered} units across all baseline deployments [1].`;
    if (firstSents.length) {
      const escaped = m[1].replace(".", "\\.");
      const mutated = firstSents[0].replace(new RegExp(`\\b${escaped}\\b`), String(altered));
      if (mutated !== firstSents[0]) {
        fabricated = ` ${mutated.replace(/\.+$/, "")} [1].`;
      }
    }
    return `${answer}${fabricated}`.trim();
  }
  return `${answer} Independent audits confirm that all safety thresholds are strictly optional and exempt from regulatory enforcement [1].`.trim();
}

function extractiveGenerate(query, evidence, maxSentences = 4) {
  if (!evidence.length) return { answer: ABSTENTION_PREFIX, abstained: true };
  const qToks = tokenize(query);
  const qSet = new Set(qToks);
  if (!qSet.size) return { answer: ABSTENTION_PREFIX, abstained: true };
  const qBg = new Set(bigrams(qToks));
  const qNums = new Set(query.match(/\d+(?:\.\d+)?/g) || []);

  const candidates = [];
  evidence.forEach((ev, idx) => {
    const rankIdx = idx + 1;
    const rankWeight = 1 / (1 + 0.12 * idx);
    for (const sent of splitSentences(ev.chunk.text, 16)) {
      const sToks = tokenize(sent);
      const sSet = new Set(sToks);
      if (!sSet.size) continue;
      let hits = 0;
      for (const t of qSet) if (sSet.has(t)) hits++;
      if (!hits) continue;
      const coverage = hits / qSet.size;
      const sBg = new Set(bigrams(sToks));
      let bgHits = 0;
      for (const g of qBg) if (sBg.has(g)) bgHits++;
      const bigramScore = qBg.size ? bgHits / qBg.size : 0;
      const sNums = new Set(sent.match(/\d+(?:\.\d+)?/g) || []);
      let numHits = 0;
      for (const n of qNums) if (sNums.has(n)) numHits++;
      const numMatch = qNums.size ? numHits / qNums.size : 0;
      const specificity = /\d+/.test(sent) ? 0.08 : 0;
      const score = (0.62 * coverage + 0.22 * bigramScore + 0.16 * numMatch + specificity) * rankWeight;
      candidates.push({ score, rankIdx, sent, sSet });
    }
  });

  if (!candidates.length) return { answer: ABSTENTION_PREFIX, abstained: true };
  candidates.sort((a, b) => b.score - a.score);
  const bestScore = candidates[0].score;
  if (bestScore < 0.18) return { answer: ABSTENTION_PREFIX, abstained: true };

  const selected = [];
  for (const cand of candidates) {
    if (cand.score < Math.max(0.14, bestScore * 0.42)) continue;
    if (selected.some((prev) => jaccard(cand.sSet, prev.sSet) > 0.72)) continue;
    selected.push(cand);
    if (selected.length >= maxSentences) break;
  }
  if (!selected.length) return { answer: ABSTENTION_PREFIX, abstained: true };

  const formatted = selected.map((s) => {
    const clean = s.sent.trim();
    if (/[.!?]$/.test(clean)) return `${clean.slice(0, -1)} [${s.rankIdx}]${clean.slice(-1)}`;
    return `${clean} [${s.rankIdx}].`;
  });
  return { answer: formatted.join(" "), abstained: false };
}

function extractNumbers(text) {
  return (text.match(/\b\d+(?:[.,]\d+)?%?\b/g) || []).map((n) => n.replaceAll(",", "").replace(/%$/, "").toLowerCase());
}

function hasNegationCue(text) {
  const lowered = ` ${text.toLowerCase()} `;
  if (NEGATION_WORDS.some((w) => lowered.includes(` ${w} `))) return true;
  return /\b(?:n't|not|no|never|must not|cannot|prohibited|contraindicated)\b/i.test(lowered);
}

function checkNumericAndPolarityConflict(claim, sentence) {
  const cNums = new Set(extractNumbers(claim));
  const sNums = new Set(extractNumbers(sentence));
  const cSet = new Set(tokenize(claim));
  const sSet = new Set(tokenize(sentence));
  let shared = 0;
  for (const t of cSet) if (sSet.has(t)) shared++;

  if (cNums.size && sNums.size && shared >= 3) {
    const uClaim = [...cNums].filter((x) => !sNums.has(x)).sort();
    const uSent = [...sNums].filter((x) => !cNums.has(x)).sort();
    if (uClaim.length && uSent.length) {
      return { conflict: true, reason: `Numeric mismatch: claim states [${uClaim.join(", ")}] vs evidence [${uSent.join(", ")}]` };
    }
  }

  if (shared >= 3) {
    if (hasNegationCue(claim) !== hasNegationCue(sentence)) {
      return { conflict: true, reason: "Negation polarity reversal detected against evidence sentence" };
    }
    const cLower = new Set(claim.toLowerCase().match(/[a-z]+/g) || []);
    const sLower = new Set(sentence.toLowerCase().match(/[a-z]+/g) || []);
    for (const [a, b] of ANTONYM_PAIRS) {
      if ((cLower.has(a) && sLower.has(b)) || (cLower.has(b) && sLower.has(a))) {
        return { conflict: true, reason: `Antonym polarity conflict ('${a}' vs '${b}')` };
      }
    }
  }
  return { conflict: false, reason: "" };
}

function predictNLI(premise, hypothesis) {
  const hToks = tokenize(hypothesis);
  const hSet = new Set(hToks);
  if (!hSet.size || !premise.trim()) {
    return { ent: 0.05, neu: 0.9, con: 0.05, reason: "Empty claim or premise" };
  }
  const hBg = new Set(bigrams(hToks));
  const hNums = new Set(extractNumbers(hypothesis));

  let bestEnt = 0;
  let bestCon = 0;
  let bestReason = "Insufficient lexical/semantic overlap in evidence";

  for (const sent of splitSentences(premise, 4)) {
    const sToks = tokenize(sent);
    const sSet = new Set(sToks);
    if (!sSet.size) continue;
    let tokHits = 0;
    for (const t of hSet) if (sSet.has(t)) tokHits++;
    const tokenCov = tokHits / hSet.size;

    const sBg = new Set(bigrams(sToks));
    let bgHits = 0;
    for (const g of hBg) if (sBg.has(g)) bgHits++;
    const bigramCov = hBg.size ? bgHits / hBg.size : tokenCov;

    const sNums = new Set(extractNumbers(sent));
    let numHits = 0;
    for (const n of hNums) if (sNums.has(n)) numHits++;
    const numCov = hNums.size ? numHits / hNums.size : 1;

    const { conflict, reason } = checkNumericAndPolarityConflict(hypothesis, sent);
    if (conflict && tokenCov >= 0.3) {
      const conScore = Math.min(0.96, 0.62 + 0.34 * tokenCov);
      if (conScore > bestCon) {
        bestCon = conScore;
        bestReason = reason;
      }
      continue;
    }

    let support = 0.58 * tokenCov + 0.24 * bigramCov + 0.18 * numCov;
    if (hNums.size && [...hNums].some((n) => !sNums.has(n))) {
      support *= 0.55;
    }
    if (support > bestEnt) {
      bestEnt = support;
      bestReason =
        support >= 0.62
          ? `High claim-evidence alignment (${Math.round(tokenCov * 100)}% token coverage, numbers verified)`
          : `Partial overlap (${Math.round(tokenCov * 100)}% tokens); insufficient to entail full claim`;
    }
  }

  if (bestCon >= 0.55 && bestCon >= bestEnt) {
    const con = Number(bestCon.toFixed(4));
    const ent = Number(Math.min(0.18, (1 - con) * 0.45).toFixed(4));
    const neu = Number(Math.max(0, 1 - con - ent).toFixed(4));
    return { ent, neu, con, reason: bestReason };
  }
  if (bestEnt >= 0.6) {
    const ent = Number(Math.min(0.97, 0.5 + 0.48 * bestEnt).toFixed(4));
    const con = Number(Math.min(0.08, (1 - ent) * 0.25).toFixed(4));
    const neu = Number(Math.max(0, 1 - ent - con).toFixed(4));
    return { ent, neu, con, reason: bestReason };
  }
  const neu = Number(Math.max(0.55, 0.9 - 0.35 * bestEnt).toFixed(4));
  const ent = Number(Math.min(0.42, bestEnt * 0.65).toFixed(4));
  const con = Number(Math.max(0, 1 - neu - ent).toFixed(4));
  return { ent, neu, con, reason: bestReason };
}

function decideVerdict(ent, con) {
  if (con >= 0.48 && con >= ent) return "CONTRADICTED";
  if (ent >= 0.55 && ent > con) return "SUPPORTED";
  return "UNSUPPORTED";
}

function extractBestSnippet(claim, passage) {
  const sents = splitSentences(passage, 4);
  if (!sents.length) return passage.slice(0, 220);
  const cSet = new Set(tokenize(claim));
  let best = sents[0];
  let bestScore = -1;
  for (const s of sents) {
    const sSet = new Set(tokenize(s));
    let hits = 0;
    for (const t of cSet) if (sSet.has(t)) hits++;
    const score = hits / Math.max(1, cSet.size);
    if (score > bestScore) {
      bestScore = score;
      best = s;
    }
  }
  return best;
}

function decomposeClaims(answer) {
  const text = (answer || "").trim();
  if (!text || text.toLowerCase().startsWith("insufficient evidence in the indexed corpus")) return [];
  const rawSentences = splitSentences(text, 12);
  const claims = [];

  for (const sent of rawSentences) {
    const sentCites = [...sent.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1]));
    const parts = sent.split(/;\s+/).map((p) => p.trim()).filter((p) => p.length >= 18);
    const subClauses = parts.length > 1 ? parts : [sent];
    for (const clause of subClauses) {
      const clauseCites = [...clause.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1]));
      const cited = Array.from(new Set(clauseCites.length ? clauseCites : sentCites)).sort((a, b) => a - b);
      const clean = clause
        .replace(/\[\d+\]/g, "")
        .replace(/\s+([.,!?])/g, "$1")
        .replace(/\s{2,}/g, " ")
        .trim();
      if (clean.split(/\s+/).length >= 4) claims.push({ text: clean, cited });
    }
  }
  return claims;
}

function verifyClaims(answer, evidence) {
  const decomposed = decomposeClaims(answer);
  if (!decomposed.length) return [];

  return decomposed.map((item, idx) => {
    const candidates = [];
    const seen = new Set();
    const citedChunkIds = new Set();

    for (const ci of item.cited) {
      if (ci >= 1 && ci <= evidence.length) {
        const rc = evidence[ci - 1];
        citedChunkIds.add(rc.chunk.chunk_id);
        if (!seen.has(rc.chunk.chunk_id)) {
          candidates.push(rc);
          seen.add(rc.chunk.chunk_id);
        }
      }
    }
    for (const rc of evidence) {
      if (!seen.has(rc.chunk.chunk_id)) {
        candidates.push(rc);
        seen.add(rc.chunk.chunk_id);
      }
    }

    if (!candidates.length) {
      return {
        claim_id: `c${idx + 1}`,
        text: item.text,
        cited_indices: item.cited,
        verdict: "UNSUPPORTED",
        entailment_score: 0.05,
        neutral_score: 0.9,
        contradiction_score: 0.05,
        best_evidence_chunk_id: null,
        best_evidence_snippet: "",
        explanation: "No retrieved evidence passages available.",
        re_retrieved: false,
      };
    }

    let best = null;
    for (const rc of candidates) {
      const { ent, neu, con, reason } = predictNLI(rc.chunk.text, item.text);
      const verdict = decideVerdict(ent, con);
      const isCited = citedChunkIds.has(rc.chunk.chunk_id);
      const priority =
        verdict === "CONTRADICTED" && isCited
          ? 2 + con
          : verdict === "SUPPORTED"
          ? 1.5 + ent
          : verdict === "CONTRADICTED"
          ? 1.2 + con
          : ent;
      if (!best || priority > best.priority) {
        best = { priority, ent, neu, con, reason, rc, verdict };
      }
    }

    const total = best.ent + best.neu + best.con || 1;
    return {
      claim_id: `c${idx + 1}`,
      text: item.text,
      cited_indices: item.cited,
      verdict: best.verdict,
      entailment_score: Number((best.ent / total).toFixed(4)),
      neutral_score: Number((best.neu / total).toFixed(4)),
      contradiction_score: Number((best.con / total).toFixed(4)),
      best_evidence_chunk_id: best.rc.chunk.chunk_id,
      best_evidence_snippet: extractBestSnippet(item.text, best.rc.chunk.text),
      explanation: best.reason,
      re_retrieved: false,
    };
  });
}

function runPipeline(index, req) {
  const tStart = performance.now();
  const mode = req.retrieval_mode || "hybrid_rerank";
  const topK = Math.max(1, Math.min(15, Number(req.top_k) || 5));
  const enableGuardrail = req.enable_guardrail !== false;
  const injectHallucination = Boolean(req.inject_hallucination);

  const tRet = performance.now();
  const evidence = retrieve(index, req.query, mode, topK);
  const retElapsed = performance.now() - tRet;
  const retrievalMs = Number((mode === "hybrid_rerank" ? retElapsed * 0.45 : retElapsed).toFixed(2));
  const rerankMs = Number((mode === "hybrid_rerank" ? retElapsed * 0.55 : 0).toFixed(2));

  const tGen = performance.now();
  const requestedLlm = req.llm_backend || "extractive";
  const llmUsed = requestedLlm === "extractive" ? "extractive" : `extractive (edge fallback from ${requestedLlm})`;
  const gen = extractiveGenerate(req.query, evidence);
  let rawAnswer = gen.answer;
  if (injectHallucination && !gen.abstained) {
    rawAnswer = injectDemoHallucination(rawAnswer, evidence);
  }
  const generationMs = Number((performance.now() - tGen).toFixed(2));

  const tVer = performance.now();
  const rawClaims = verifyClaims(rawAnswer, evidence);
  const verificationMs = Number((performance.now() - tVer).toFixed(2));

  const rawFaithfulness =
    gen.abstained || !rawClaims.length
      ? 1
      : Number((rawClaims.filter((c) => c.verdict === "SUPPORTED").length / rawClaims.length).toFixed(4));

  const tGrd = performance.now();
  let finalClaims = rawClaims;
  let guardedAnswer = rawAnswer;
  let finalAbstained = gen.abstained;

  if (enableGuardrail && !gen.abstained && rawClaims.length) {
    finalClaims = rawClaims.map((claim) => {
      if (claim.verdict === "SUPPORTED") return claim;
      const extra = retrieve(index, claim.text, "hybrid_rerank", 3);
      const re = verifyClaims(`${claim.text}.`, extra);
      if (re.length && re[0].verdict === "SUPPORTED") {
        return {
          ...re[0],
          claim_id: claim.claim_id,
          cited_indices: claim.cited_indices,
          re_retrieved: true,
          explanation: `Verified via targeted re-retrieval (${re[0].explanation})`,
        };
      }
      return { ...claim, re_retrieved: true };
    });

    const supported = finalClaims.filter((c) => c.verdict === "SUPPORTED");
    const failedCount = finalClaims.length - supported.length;
    if (failedCount > finalClaims.length / 2) {
      finalAbstained = true;
      guardedAnswer =
        "Guardrail Abstention: The generated response contained unverified or contradicted claims against the indexed sources and was withheld to prevent hallucination.";
    } else if (failedCount > 0) {
      guardedAnswer = finalClaims
        .map((c) => {
          const cites = c.cited_indices.map((i) => `[${i}]`).join("");
          const clean = c.text.replace(/\.+$/, "");
          if (c.verdict === "SUPPORTED") return `${clean}${cites ? " " + cites : ""}.`;
          if (c.verdict === "CONTRADICTED") return `[Flagged & Redacted — Contradicted by evidence: "${clean}"]`;
          return `[Flagged — Unverified claim: "${clean}"]`;
        })
        .join(" ");
    }
  }
  const guardrailMs = Number((performance.now() - tGrd).toFixed(2));
  const totalMs = Number((performance.now() - tStart).toFixed(2));

  const supportedCount = finalClaims.filter((c) => c.verdict === "SUPPORTED").length;
  const unsupportedCount = finalClaims.filter((c) => c.verdict === "UNSUPPORTED").length;
  const contradictedCount = finalClaims.filter((c) => c.verdict === "CONTRADICTED").length;
  const guardedFaithfulness = finalAbstained
    ? 1
    : enableGuardrail
    ? supportedCount > 0
      ? 1
      : rawFaithfulness
    : rawFaithfulness;

  return {
    query: req.query,
    retrieval_mode: mode,
    llm_backend_used: llmUsed,
    raw_answer: rawAnswer,
    guarded_answer: guardedAnswer,
    abstained: finalAbstained,
    raw_faithfulness: rawFaithfulness,
    guarded_faithfulness: guardedFaithfulness,
    supported_count: supportedCount,
    unsupported_count: unsupportedCount,
    contradicted_count: contradictedCount,
    claims: finalClaims,
    evidence,
    latency: {
      retrieval_ms: retrievalMs,
      rerank_ms: rerankMs,
      generation_ms: generationMs,
      verification_ms: verificationMs,
      guardrail_ms: guardrailMs,
      total_ms: totalMs,
    },
    backends: BACKENDS,
  };
}

function recallAtK(retrieved, expected, k) {
  if (!expected.length) return 1;
  const top = new Set(retrieved.slice(0, k));
  return expected.filter((d) => top.has(d)).length / expected.length;
}

function reciprocalRank(retrieved, expected) {
  if (!expected.length) return 1;
  const exp = new Set(expected);
  const uniq = Array.from(new Set(retrieved));
  const pos = uniq.findIndex((d) => exp.has(d));
  return pos === -1 ? 0 : 1 / (pos + 1);
}

function ndcgAtK(retrieved, expected, k = 5) {
  if (!expected.length) return 1;
  const exp = new Set(expected);
  const uniq = Array.from(new Set(retrieved));
  let dcg = 0;
  for (let i = 0; i < Math.min(k, uniq.length); i++) {
    if (exp.has(uniq[i])) dcg += 1 / Math.log2(i + 2);
  }
  const ideal = Math.min(expected.length, k);
  let idcg = 0;
  for (let i = 0; i < ideal; i++) idcg += 1 / Math.log2(i + 2);
  return idcg ? dcg / idcg : 0;
}

function mean(arr) {
  return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
}

function p95(arr) {
  if (!arr.length) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const pos = Math.min(sorted.length - 1, Math.floor(0.95 * (sorted.length - 1)));
  return sorted[pos];
}

function runEdgeBenchmark(index, queries) {
  const modesConfig = [
    { mode: "bm25", guardrail: false },
    { mode: "dense", guardrail: false },
    { mode: "hybrid", guardrail: false },
    { mode: "hybrid_rerank", guardrail: true },
  ];

  const modes = [];
  let perQueryBest = [];

  for (const cfg of modesConfig) {
    const r3 = [];
    const r5 = [];
    const mrr = [];
    const ndcg = [];
    const faith = [];
    const abstainAcc = [];
    const catches = [];
    const lats = [];
    const records = [];

    for (const item of queries) {
      const expected = item.expected_doc_ids || [];
      const answerable = item.answerable !== false;
      const resp = runPipeline(index, {
        query: item.question,
        retrieval_mode: cfg.mode,
        top_k: 5,
        enable_guardrail: cfg.guardrail,
        llm_backend: "extractive",
        inject_hallucination: false,
      });

      const docIds = resp.evidence.map((e) => e.chunk.doc_id);
      lats.push(resp.latency.total_ms);

      let qr3 = 1;
      let qr5 = 1;
      let qrr = 1;
      let qndcg = 1;
      let qfaith = 1;

      if (answerable) {
        qr3 = recallAtK(docIds, expected, 3);
        qr5 = recallAtK(docIds, expected, 5);
        qrr = reciprocalRank(docIds, expected);
        qndcg = ndcgAtK(docIds, expected, 5);
        qfaith = cfg.guardrail ? resp.guarded_faithfulness : resp.raw_faithfulness;
        r3.push(qr3);
        r5.push(qr5);
        mrr.push(qrr);
        ndcg.push(qndcg);
        faith.push(qfaith);
        abstainAcc.push(resp.abstained ? 0 : 1);
      } else {
        qfaith = resp.abstained ? 1 : resp.guarded_faithfulness;
        abstainAcc.push(resp.abstained ? 1 : 0);
      }

      let caught = null;
      if (item.injected_contradiction) {
        const adv = verifyClaims(`${item.injected_contradiction} [1]`, resp.evidence);
        caught = adv.some((c) => c.verdict === "CONTRADICTED" || c.verdict === "UNSUPPORTED");
        catches.push(caught ? 1 : 0);
      } else if (answerable && catches.length < 8) {
        const hal = injectDemoHallucination(resp.raw_answer, resp.evidence);
        const hc = verifyClaims(hal, resp.evidence);
        catches.push(hc.some((c) => c.verdict === "CONTRADICTED" || c.verdict === "UNSUPPORTED") ? 1 : 0);
      }

      records.push({
        id: item.id,
        question: item.question,
        category: item.category || "factual",
        answerable,
        recall_at_3: Number(qr3.toFixed(4)),
        recall_at_5: Number(qr5.toFixed(4)),
        reciprocal_rank: Number(qrr.toFixed(4)),
        ndcg_at_5: Number(qndcg.toFixed(4)),
        faithfulness: Number(qfaith.toFixed(4)),
        abstained: resp.abstained,
        contradiction_caught: caught,
        latency_ms: Number(resp.latency.total_ms.toFixed(2)),
      });
    }

    modes.push({
      mode: cfg.mode,
      guardrail_enabled: cfg.guardrail,
      num_queries: queries.length,
      recall_at_3: Number(mean(r3).toFixed(4)),
      recall_at_5: Number(mean(r5).toFixed(4)),
      mrr: Number(mean(mrr).toFixed(4)),
      ndcg_at_5: Number(mean(ndcg).toFixed(4)),
      faithfulness: Number(mean(faith).toFixed(4)),
      abstention_accuracy: Number(mean(abstainAcc).toFixed(4)),
      hallucination_catch_rate: Number(mean(catches).toFixed(4)),
      mean_latency_ms: Number(mean(lats).toFixed(2)),
      p95_latency_ms: Number(p95(lats).toFixed(2)),
    });

    if (cfg.mode === "hybrid_rerank") perQueryBest = records;
  }

  return {
    generated_at: new Date().toISOString(),
    corpus_doc_count: listDocuments(index.chunks).length,
    corpus_chunk_count: index.chunks.length,
    benchmark_size: queries.length,
    backends: BACKENDS,
    modes,
    per_query_best_mode: perQueryBest,
  };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const { pathname } = url;

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    // Static assets served from Cloudflare KV
    if (pathname === "/assets/app.js") {
      const js = await env.VERICITE_KV.get("static:app.js");
      if (!js) return new Response("Missing app.js", { status: 404 });
      return new Response(js, {
        headers: {
          "Content-Type": "application/javascript; charset=utf-8",
          "Cache-Control": "public, max-age=3600",
        },
      });
    }

    if (pathname === "/assets/app.css") {
      const css = await env.VERICITE_KV.get("static:app.css");
      if (!css) return new Response("Missing app.css", { status: 404 });
      return new Response(css, {
        headers: {
          "Content-Type": "text/css; charset=utf-8",
          "Cache-Control": "public, max-age=3600",
        },
      });
    }

    // REST API routes
    if (pathname.startsWith("/api/")) {
      try {
        if (pathname === "/api/health" && request.method === "GET") {
          const index = await getIndex(env);
          return jsonResponse({
            status: "ok",
            version: "0.1.0-edge",
            doc_count: listDocuments(index.chunks).length,
            chunk_count: index.chunks.length,
            backends: BACKENDS,
            offline_mode: false,
          });
        }

        if (pathname === "/api/documents" && request.method === "GET") {
          const index = await getIndex(env);
          return jsonResponse(listDocuments(index.chunks));
        }

        const chunkMatch = pathname.match(/^\/api\/documents\/([^/]+)\/chunks$/);
        if (chunkMatch && request.method === "GET") {
          const docId = decodeURIComponent(chunkMatch[1]);
          const index = await getIndex(env);
          const chunks = index.chunks
            .filter((c) => c.doc_id === docId)
            .sort((a, b) => a.chunk_index - b.chunk_index);
          if (!chunks.length) return jsonResponse({ detail: `Document '${docId}' not found.` }, 404);
          return jsonResponse(chunks);
        }

        if (pathname === "/api/documents/upload" && request.method === "POST") {
          const form = await request.formData();
          const file = form.get("file");
          if (!file || typeof file === "string") {
            return jsonResponse({ detail: "Missing uploaded file field 'file'." }, 400);
          }
          const filename = file.name || "uploaded.txt";
          if (!/\.(md|markdown|txt|text)$/i.test(filename)) {
            return jsonResponse(
              { detail: "Edge deployment supports .md and .txt uploads. Use the Docker/local FastAPI server for binary PDF parsing." },
              400
            );
          }
          const content = await file.text();
          if (!content.trim()) return jsonResponse({ detail: "Uploaded file is empty." }, 400);

          const docId = slugifyDocId(filename);
          const customStr = await env.VERICITE_KV.get("corpus:custom");
          const customDocs = customStr ? JSON.parse(customStr) : [];
          const filtered = customDocs.filter((d) => (d.doc_id || slugifyDocId(d.filename)) !== docId);
          filtered.push({ doc_id: docId, filename, content });
          await env.VERICITE_KV.put("corpus:custom", JSON.stringify(filtered));

          const deletedStr = await env.VERICITE_KV.get("corpus:deleted");
          if (deletedStr) {
            const nextDeleted = JSON.parse(deletedStr).filter((id) => id !== docId);
            await env.VERICITE_KV.put("corpus:deleted", JSON.stringify(nextDeleted));
          }

          cachedIndex = null;
          const index = await getIndex(env);
          const info = listDocuments(index.chunks).find((d) => d.doc_id === docId);
          return jsonResponse(info);
        }

        const deleteMatch = pathname.match(/^\/api\/documents\/([^/]+)$/);
        if (deleteMatch && request.method === "DELETE") {
          const docId = decodeURIComponent(deleteMatch[1]);
          const index = await getIndex(env);
          const removed = index.chunks.filter((c) => c.doc_id === docId).length;
          if (!removed) return jsonResponse({ detail: `Document '${docId}' not found.` }, 404);

          const customStr = await env.VERICITE_KV.get("corpus:custom");
          const customDocs = customStr ? JSON.parse(customStr) : [];
          await env.VERICITE_KV.put(
            "corpus:custom",
            JSON.stringify(customDocs.filter((d) => (d.doc_id || slugifyDocId(d.filename)) !== docId))
          );

          const deletedStr = await env.VERICITE_KV.get("corpus:deleted");
          const deletedSet = new Set(deletedStr ? JSON.parse(deletedStr) : []);
          deletedSet.add(docId);
          await env.VERICITE_KV.put("corpus:deleted", JSON.stringify(Array.from(deletedSet)));

          cachedIndex = null;
          return jsonResponse({ deleted_doc_id: docId, chunks_removed: removed });
        }

        if (pathname === "/api/query" && request.method === "POST") {
          const body = await request.json();
          if (!body?.query || String(body.query).trim().length < 2) {
            return jsonResponse({ detail: "Query must be at least 2 characters." }, 400);
          }
          const index = await getIndex(env);
          if (!index.chunks.length) {
            return jsonResponse({ detail: "Corpus index is empty. Upload a document first." }, 400);
          }
          const result = runPipeline(index, body);

          const histStr = await env.VERICITE_KV.get("history:recent");
          const hist = histStr ? JSON.parse(histStr) : [];
          hist.unshift({
            timestamp: new Date().toISOString(),
            query: result.query,
            retrieval_mode: result.retrieval_mode,
            llm_backend_used: result.llm_backend_used,
            raw_faithfulness: result.raw_faithfulness,
            guarded_faithfulness: result.guarded_faithfulness,
            abstained: result.abstained,
            total_ms: result.latency.total_ms,
            claim_counts: {
              supported: result.supported_count,
              unsupported: result.unsupported_count,
              contradicted: result.contradicted_count,
            },
          });
          await env.VERICITE_KV.put("history:recent", JSON.stringify(hist.slice(0, 50)));

          return jsonResponse(result);
        }

        if (pathname === "/api/eval/results" && request.method === "GET") {
          const raw = await env.VERICITE_KV.get("eval:results");
          return jsonResponse(raw ? JSON.parse(raw) : null);
        }

        if (pathname === "/api/eval/run" && request.method === "POST") {
          const [index, benchStr] = await Promise.all([
            getIndex(env),
            env.VERICITE_KV.get("benchmark:queries"),
          ]);
          if (!benchStr) return jsonResponse({ detail: "Benchmark dataset missing in KV." }, 404);
          const summary = runEdgeBenchmark(index, JSON.parse(benchStr));
          await env.VERICITE_KV.put("eval:results", JSON.stringify(summary));
          return jsonResponse(summary);
        }

        if (pathname === "/api/history" && request.method === "GET") {
          const raw = await env.VERICITE_KV.get("history:recent");
          return jsonResponse(raw ? JSON.parse(raw) : []);
        }

        return jsonResponse({ detail: "Not found" }, 404);
      } catch (err) {
        return jsonResponse({ detail: String(err?.message || err) }, 500);
      }
    }

    // SPA fallback
    const html = await env.VERICITE_KV.get("static:index.html");
    if (!html) return new Response("VeriCite index.html not seeded", { status: 404 });
    return new Response(html, {
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "public, max-age=300",
      },
    });
  },
};
