import { pipeline } from "@huggingface/transformers";

const MATCH_THRESHOLD = 0.3;
const ANSWER_THRESHOLD = 0.08;
const CHUNK_SIZE = 500;
const CHUNK_OVERLAP = 80;

let embedder;
let answerer;

export function modelsReady() {
  return Boolean(embedder && answerer);
}

export async function loadModels(onProgress) {
  if (modelsReady()) return;
  onProgress?.({ label: "Downloading the search model…", ratio: 0 });
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
    dtype: "q8",
    progress_callback: (update) => report(onProgress, "Downloading the search model…", update),
  });
  onProgress?.({ label: "Downloading the answer model…", ratio: 0 });
  answerer = await pipeline(
    "question-answering",
    "Xenova/distilbert-base-uncased-distilled-squad",
    {
      dtype: "q8",
      progress_callback: (update) => report(onProgress, "Downloading the answer model…", update),
    },
  );
  onProgress?.({ label: "Ready for a PDF.", ratio: 1 });
}

export async function buildIndex(text) {
  const chunks = chunkText(text);
  if (!chunks.length) return [];
  const tensor = await embedder(chunks, { pooling: "mean", normalize: true });
  const vectors = tensor.tolist();
  return chunks.map((passage, index) => ({ passage, vector: vectors[index] }));
}

export async function ask(question, index) {
  const queryTensor = await embedder(question, { pooling: "mean", normalize: true });
  const query = queryTensor.tolist()[0];
  const ranked = index
    .map((item) => ({ ...item, score: dot(query, item.vector) }))
    .sort((a, b) => b.score - a.score);

  if (!ranked.length || ranked[0].score < MATCH_THRESHOLD) {
    return {
      matched: false,
      answer: "No match found for that question in this document. Try a more specific question.",
      source: "",
    };
  }

  const hit = ranked[0];
  const result = await answerer(question, hit.passage.slice(0, 1800));
  if (!result?.answer?.trim() || result.score < ANSWER_THRESHOLD) {
    return { matched: true, answer: hit.passage, source: hit.passage };
  }

  return {
    matched: true,
    answer: snapToPassage(result.answer, hit.passage),
    source: hit.passage,
  };
}

function report(onProgress, label, update) {
  if (!onProgress || !update) return;
  if (update.status === "progress" && update.total) {
    onProgress({ label, ratio: Math.max(0, Math.min(1, update.loaded / update.total)) });
  }
}

function chunkText(text) {
  const lines = text
    .split(/\n+/)
    .map((line) => line.replace(/[ \t]+/g, " ").trim())
    .filter(Boolean);
  const pieces = [];
  for (const line of lines) {
    if (line.length <= CHUNK_SIZE) {
      pieces.push(line);
      continue;
    }
    let start = 0;
    while (start < line.length) {
      const end = Math.min(line.length, start + CHUNK_SIZE);
      pieces.push(line.slice(start, end).trim());
      if (end === line.length) break;
      start = end - CHUNK_OVERLAP;
    }
  }
  return pieces;
}

function snapToPassage(answer, passage) {
  const word = (char) => /[a-z0-9]/i.test(char);
  const target = [...answer].filter(word).map((char) => char.toLowerCase()).join("");
  if (target.length < 2) return answer.trim();
  const indexes = [];
  for (let i = 0; i < passage.length; i += 1) {
    if (word(passage[i])) indexes.push(i);
  }
  const haystack = indexes.map((i) => passage[i].toLowerCase()).join("");
  const at = haystack.indexOf(target);
  if (at < 0) return answer.trim();
  return passage.slice(indexes[at], indexes[at + target.length - 1] + 1);
}

function dot(a, b) {
  let total = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i += 1) total += a[i] * b[i];
  return total;
}
