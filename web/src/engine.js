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
  const kind = questionKind(question);
  if (kind === "overview") return askOverview(question, index);
  if (kind === "email" || kind === "phone") return askFact(question, index, kind);
  if (kind === "education") {
    const educated = await askMatchingLines(question, index, /educat|b\.?\s?tech|m\.?\s?tech|degree|institute|university|college|school|cgpa|gpa/i);
    if (educated) return educated;
  }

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
  if (!found) return miss();

  const answer = await generateFrom(question, context);
  if (!answer) return miss();
  return foundAnswer(answer);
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

const EMAIL = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i;

function questionKind(question) {
  const text = question.trim().replace(/[?.!]+$/g, "").toLowerCase();
  if (/^(what is this( document| pdf| file)?( about)?|what is it about|what's this( about)?|whats this( about)?|summary|summarize|summarise|overview|tell me about (this|it)( document| file| pdf)?)$/.test(text)) {
    return "overview";
  }
  if (/e-?mail/.test(text)) return "email";
  if (/\b(phone|mobile|cell|contact no|contact number)\b/.test(text)) return "phone";
  if (/educat|degree|college|university|cgpa|gpa/.test(text)) return "education";
  return "general";
}

async function askMatchingLines(question, index, pattern) {
  const lines = [];
  for (const item of index) {
    for (const raw of item.passage.split("\n")) {
      const line = raw.trim();
      if (line.length < 8 || !pattern.test(line) || lines.includes(line)) continue;
      lines.push(line);
      if (lines.length >= 4) break;
    }
    if (lines.length >= 4) break;
  }
  if (!lines.length) return null;
  const generated = await generateFrom(question, lines.join("\n"));
  const answer = generated && !lines.every((line) => line.includes(generated) && generated.length < 12)
    ? generated
    : lines.slice(0, 3).join("\n");
  return foundAnswer(answer);
}

async function askFact(question, index, kind) {
  const hits = [];
  for (const item of index) {
    const fact = kind === "email" ? item.passage.match(EMAIL)?.[0] : phoneIn(item.passage);
    if (!fact) continue;
    hits.push({ ...item, fact, line: lineContaining(item.passage, fact) });
  }
  if (!hits.length) return miss();
  const query = (await embedder(question, { pooling: "mean", normalize: true })).tolist()[0];
  hits.sort((a, b) => squaredDistance(query, a.vector) - squaredDistance(query, b.vector));
  const chosen = hits[0];
  const generated = await generateFrom(question, chosen.line);
  const answer = containsFact(kind, generated) ? generated : chosen.line;
  return foundAnswer(answer);
}

async function askOverview(question, index) {
  const lines = [];
  for (const item of index) {
    for (const raw of item.passage.split("\n")) {
      const line = raw.trim();
      if (line.length < 24 || lines.some((kept) => kept.slice(0, 48) === line.slice(0, 48))) continue;
      lines.push(line);
      if (lines.length >= 6) break;
    }
    if (lines.length >= 6) break;
  }
  if (!lines.length) return miss();
  const generated = await generateFrom(question, lines.join("\n"));
  const copied = lines.some((line) => generated && line.includes(generated) && generated.length < 100);
  const answer = !generated || copied ? lines.slice(0, 4).join("\n") : generated;
  return {
    matched: true,
    kind: "brief",
    answer,
    highlight: "",
    source: "",
    related: [],
  };
}

async function generateFrom(question, context) {
  const inputText = `
                            question: ${question},
                            context : ${cleanExtractedText(context)},
                          `;
  const output = await generator(inputText, { max_new_tokens: 80, num_beams: 4 });
  const generated = Array.isArray(output) ? output[0]?.generated_text : output?.generated_text;
  return String(generated || "").trim();
}

function phoneIn(text) {
  const matches = text.match(/(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d[\d\s()-]{8,}\d/g) || [];
  return matches.map((item) => item.trim()).find((item) => item.replace(/\D/g, "").length >= 10) || "";
}

function containsFact(kind, answer) {
  if (!answer) return false;
  if (kind === "email") return EMAIL.test(answer);
  return Boolean(phoneIn(answer));
}

function lineContaining(passage, needle) {
  return passage.split("\n").map((line) => line.trim()).find((line) => line.includes(needle)) || needle;
}

function foundAnswer(answer) {
  return { matched: true, kind: "answer", answer, highlight: "", source: "", related: [] };
}

function miss() {
  return {
    matched: false,
    kind: "miss",
    answer: "No match found for your query in the document. Please be more specific.",
    highlight: "",
    source: "",
    related: [],
  };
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
