import { rank, evidence } from "./search.js?v=5";

let encoder, reader, reranker;
const index = new Map();
const status = (message) => self.postMessage({ message });
async function load(task, name) {
  const { pipeline, env } = await import(
    "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js"
  );
  env.allowLocalModels = false;
  env.backends.onnx.wasm.numThreads = 1;
  return pipeline(task, name, {
    dtype: "q8",
    progress_callback: (e) => {
      if (e.status === "progress" && e.total > 1000000)
        status("Loading " + name + " · " + Math.round(e.progress) + "%");
    },
  });
}

async function embed(texts) {
  return (await encoder(texts, { pooling: "mean", normalize: true })).tolist();
}

async function retrieve(docs, question) {
  if (!encoder) status("Loading semantic search…");
  encoder ||= await load("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  const texts = new Set(docs.map((d) => d.text));
  for (const text of index.keys()) if (!texts.has(text)) index.delete(text);
  const missing = [...texts].filter((t) => !index.has(t));
  for (let i = 0; i < missing.length; i += 8) {
    status("Indexing passages · " + (i + 1) + " of " + missing.length);
    const batch = missing.slice(i, i + 8);
    const vectors = await embed(batch);
    batch.forEach((text, j) => index.set(text, vectors[j]));
  }
  const [query] = await embed([question]);
  const scores = docs.map((d) =>
    index.get(d.text).reduce((s, v, i) => s + v * query[i], 0),
  );
  return rank(docs, question, scores);
}

self.onmessage = async ({
  data: { docs, question, extract, deep, previous },
}) => {
  try {
    const ranked = await retrieve(
      docs,
      previous ? previous + " " + question : question,
    );

    let candidates = ranked
      .filter((r) => deep || r.lexical || r.cosine >= 0.18)
      .slice(0, deep ? 20 : 3);
    if (deep && candidates.length > 1) {
      status("Loading BGE reranker…");
      reranker ||= await load(
        "text-classification",
        "Xenova/bge-reranker-base",
      );
      for (const [i, c] of candidates.entries()) {
        status("Checking passage " + (i + 1) + " of " + candidates.length);
        const inputs = reranker.tokenizer(
          previous ? previous + " " + question : question,
          { text_pair: c.doc.text, truncation: true, max_length: 512 },
        );
        const output = await reranker.model(inputs);
        c.score = 1 / (1 + Math.exp(-output.logits.data[0]));
      }
      candidates.sort((a, b) => b.score - a.score);
      candidates = candidates.slice(0, 5);
    }
    const refs = candidates.map((r) => r.doc);
    if (!extract || !refs.length || question.length > 300)
      return self.postMessage({ refs });
    try {
      if (!reader) status("Loading question answering…");
      reader ||= await load(
        "question-answering",
        "onnx-community/tinyroberta-squad2-ONNX",
      );
      status("Checking the passages…");
      const results = [];
      for (const { doc, score } of candidates) {
        let result = await extractSpan(question, doc.text);
        // Retry the top two passages in smaller windows when surrounding
        // sentences obscure a short answer. Keep the original source citation.
        if (!result && deep && refs.indexOf(doc) < 2) {
          const sentences = doc.text.split(/(?<=[.!?])\s+/);
          for (let i = 1; sentences.length > 2 && i < Math.min(sentences.length, 7); i++) {
            const window = sentences.slice(i - 1, i + 1).join(" ");
            const span = await extractSpan(question, window);
            if (span && doc.text.includes(span.answer) &&
                span.margin > (result?.margin ?? 2)) result = span;
          }
        }
        if (
          result &&
          (await supportsRelation(question, doc.text, result.answer))
        )
          results.push({
            doc,
            answer: result.answer,
            weight: result.margin + score * 5,
          });
      }
      const best = results.sort((a, b) => b.weight - a.weight)[0];
      if (best)
        return self.postMessage({ refs: [best.doc], answer: best.answer });
      self.postMessage({ refs });
    } catch {
      self.postMessage({ refs, degraded: true });
    }
  } catch {
    self.postMessage({ failed: true });
  }
};

// RoBERTa encodes a pair as <s> question </s></s> passage </s>.
// Compare the best passage span against the SQuAD 2 no-answer token at position 0.
async function extractSpan(question, text) {
  const inputs = reader.tokenizer(question, {
    text_pair: text,
    truncation: true,
    max_length: 512,
  });
  const ids = inputs.input_ids.tolist()[0].map(Number);
  const start = ids.indexOf(reader.tokenizer.sep_token_id) + 2;
  if (start < 3 || start >= ids.length - 1) return;
  const logits = await reader.model(inputs);
  const a = logits.start_logits.data,
    b = logits.end_logits.data;
  let margin = -Infinity,
    left,
    right;
  for (let i = start; i < ids.length - 1; i++) {
    for (let j = i; j < Math.min(i + 64, ids.length - 1); j++) {
      const diff = a[i] + b[j] - a[0] - b[0];
      if (diff > margin) {
        margin = diff;
        left = i;
        right = j;
      }
    }
  }
  const answer = reader.tokenizer.decode(ids.slice(left, right + 1)).trim();

  if (margin > 2 && answer && text.includes(answer)) return { answer, margin };
}

// A shared name can dominate similarity even when the relationship differs.
async function supportsRelation(question, text, answer) {
  const [before, , after] = evidence(text, answer);
  if (!/^who\b/i.test(question)) return true;
  const names = question
    .match(/\b[A-Z][\w-]*\b/g)
    ?.filter(
      (w) =>
        !/^(Who|When|Where|What|Why|How|Which|Is|Did|Does|Was|Can|Do|The)$/.test(
          w,
        ) && text.includes(w),
    );
  if (!names?.length) return true;
  const strip = (s) =>
    names
      .reduce((v, n) => v.replaceAll(n, " "), s)
      .replace(/[^\p{L}\p{N}]+/gu, " ")
      .trim();
  const relation = strip(question)
    .replace(/^(who|when|where|what|how|which)\b/i, "")
    .trim();
  const claim = strip(before + " " + after);
  if (!relation || !claim) return true;
  const [a, b] = await embed([relation, claim]);
  const score = a.reduce((sum, x, i) => sum + x * b[i], 0);

  return score >= 0.35;
}
