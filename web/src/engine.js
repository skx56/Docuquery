import { pipeline } from "@huggingface/transformers";

const CHUNK_SIZE = 500;
const CHUNK_OVERLAP = 200;
const MATCH_THRESHOLD = 1.5;

let embedder;
let generator;

export function modelsReady() {
  return Boolean(embedder && generator);
}

export async function loadModels(onProgress) {
  if (modelsReady()) return;
  onProgress?.({ label: "Downloading the search model…", ratio: 0 });
  embedder = await pipeline("feature-extraction", "Xenova/all-mpnet-base-v2", {
    dtype: "fp32",
    progress_callback: (update) => report(onProgress, "Downloading the search model…", update),
  });
  onProgress?.({ label: "Downloading the answer model…", ratio: 0 });
  // Same question-and-context step as app.py. The Python app runs t5-large;
  // this page runs T5-base because the 3 GB t5-large weights do not fit in the browser.
  generator = await pipeline("text2text-generation", "Xenova/t5-base", {
    dtype: "fp32",
    progress_callback: (update) => report(onProgress, "Downloading the answer model…", update),
  });
  onProgress?.({ label: "Ready for a PDF.", ratio: 1 });
}

export async function buildIndex(text) {
  const chunks = chunkText(text);
  if (!chunks.length) return [];
  const vectors = [];
  for (let start = 0; start < chunks.length; start += 8) {
    const batch = chunks.slice(start, start + 8);
    const tensor = await embedder(batch, { pooling: "mean", normalize: true });
    vectors.push(...tensor.tolist());
  }
  return chunks.map((passage, index) => ({ passage, vector: vectors[index] }));
}

export async function ask(question, index) {
  const queryTensor = await embedder(question, { pooling: "mean", normalize: true });
  const query = queryTensor.tolist()[0];
  const ranked = index
    .map((item) => ({ ...item, score: squaredDistance(query, item.vector) }))
    .sort((a, b) => a.score - b.score)
    .slice(0, 3);

  let context = "";
  let found = false;
  for (const hit of ranked) {
    if (hit.score <= MATCH_THRESHOLD) {
      context += `${hit.passage}\n`;
      found = true;
    }
  }
  if (!found) {
    return {
      matched: false,
      kind: "miss",
      answer: "No match found for your query in the document. Please be more specific.",
      highlight: "",
      source: "",
      related: [],
    };
  }

  context = cleanExtractedText(context);
  const inputText = `
                            question: ${question},
                            context : ${context},
                          `;
  const output = await generator(inputText, { max_new_tokens: 500, num_beams: 4 });
  const generated = Array.isArray(output) ? output[0]?.generated_text : output?.generated_text;
  return {
    matched: true,
    kind: "answer",
    answer: String(generated || "").trim(),
    highlight: "",
    source: "",
    related: [],
  };
}

export function suggestQuestions(passages) {
  const text = passages.join("\n");
  const chips = ["What is this document about?"];
  const add = (question) => {
    if (chips.length < 4 && !chips.includes(question)) chips.push(question);
  };
  if (/invoice/i.test(text)) {
    add("What is the invoice number?");
    if (/amount|total|dollars|\$/i.test(text)) add("What is the amount due?");
    if (/due/i.test(text)) add("When is payment due?");
    return chips;
  }
  if (/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i.test(text)) add("What is the email?");
  if (/(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d[\d\s()-]{8,}\d/.test(text)) add("What is the phone number?");
  if (/education/i.test(text)) add("What is the education?");
  return chips;
}

function report(onProgress, label, update) {
  if (!onProgress || !update) return;
  if (update.status === "progress" && update.total) {
    onProgress({ label, ratio: Math.max(0, Math.min(1, update.loaded / update.total)) });
  }
}

function chunkText(text) {
  const separator = "\n";
  const splits = text.split(separator).filter((part) => part !== "");
  return mergeSplits(splits, separator);
}

function mergeSplits(splits, separator) {
  const separatorLength = separator.length;
  const docs = [];
  let current = [];
  let total = 0;
  for (const piece of splits) {
    const length = piece.length;
    if (total + length + (current.length > 0 ? separatorLength : 0) > CHUNK_SIZE) {
      if (current.length > 0) {
        const doc = joinDocs(current, separator);
        if (doc) docs.push(doc);
        while (
          total > CHUNK_OVERLAP
          || (total + length + (current.length > 0 ? separatorLength : 0) > CHUNK_SIZE && total > 0)
        ) {
          total -= current[0].length + (current.length > 1 ? separatorLength : 0);
          current = current.slice(1);
        }
      }
    }
    current.push(piece);
    total += length + (current.length > 1 ? separatorLength : 0);
  }
  const doc = joinDocs(current, separator);
  if (doc) docs.push(doc);
  return docs;
}

function joinDocs(parts, separator) {
  const text = parts.join(separator).trim();
  return text || null;
}

function cleanExtractedText(text) {
  return text
    .replace(/[_=]+/g, "")
    .replace(/\s+/g, " ")
    .replace(/\n+/g, " ")
    .replace(/TIN: \d+/g, "")
    .replace(/Signature: \s+/g, "")
    .replace(/Date: \s+/g, "Date: ")
    .trim();
}

function squaredDistance(left, right) {
  let total = 0;
  const length = Math.min(left.length, right.length);
  for (let index = 0; index < length; index += 1) {
    const delta = left[index] - right[index];
    total += delta * delta;
  }
  return total;
}
