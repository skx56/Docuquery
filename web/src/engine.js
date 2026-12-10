import { pipeline } from "@huggingface/transformers";

const MATCH_THRESHOLD = 0.2;
const ANSWER_THRESHOLD = 0.08;
const CHUNK_SIZE = 220;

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

export function overviewText(passages) {
  const lines = passages.flatMap((passage) => passage.split("\n")).map((line) => line.trim());
  const picked = [];
  let total = 0;
  for (const line of lines) {
    if (line.length < 24 || picked.includes(line)) continue;
    picked.push(line);
    total += line.length;
    if (picked.length >= 5 || total > 480) break;
  }
  if (picked.length) return picked.join("\n");
  return passages.slice(0, 2).join("\n");
}

export async function ask(question, index) {
  const kind = questionKind(question);
  if (kind === "overview") {
    return brief(overviewText(index.map((item) => item.passage)));
  }

  const typed = typedAnswer(kind, index);
  if (typed) return typed;

  const queryTensor = await embedder(question, { pooling: "mean", normalize: true });
  const query = queryTensor.tolist()[0];
  const ranked = index
    .map((item) => ({
      ...item,
      score: dot(query, item.vector) + keywordBoost(question, item.passage),
    }))
    .sort((a, b) => b.score - a.score);

  if (!ranked.length || ranked[0].score < MATCH_THRESHOLD) {
    return miss("");
  }

  let choice = null;
  for (const hit of ranked.slice(0, 3)) {
    if (hit.score < MATCH_THRESHOLD) break;
    const result = await answerer(question, hit.passage.slice(0, 1800));
    const raw = result?.answer?.trim() && result.score >= ANSWER_THRESHOLD
      ? extendSpan(snapToPassage(result.answer, hit.passage), hit.passage)
      : "";
    const line = bestLine(hit.passage, question, raw);
    const useful = raw && line.includes(raw) && raw.length >= 3 && !isBareHeading(raw, line);
    const candidate = {
      score: hit.score + (useful ? 0.05 : 0),
      line,
      highlight: useful ? raw : "",
    };
    if (!choice || candidate.score > choice.score) choice = candidate;
  }

  return {
    matched: true,
    kind: "answer",
    answer: choice.line,
    highlight: choice.highlight && choice.highlight !== choice.line ? choice.highlight : "",
    source: choice.line,
    related: [],
  };
}

export function suggestQuestions(passages) {
  const text = passages.join("\n");
  const chips = ["What is this document about?"];
  const add = (question) => {
    if (chips.length < 4 && !chips.includes(question)) chips.push(question);
  };
  const invoice = /invoice/i.test(text);
  if (invoice) {
    add("What is the invoice number?");
    if (/amount|total|dollars|\$/i.test(text)) add("What is the amount due?");
    if (/due/i.test(text)) add("When is payment due?");
    return chips;
  }
  if (EMAIL.test(text)) add("What is the email?");
  if (findPhone(text)) add("What is the phone number?");
  if (findAddress(text)) add("What is the address?");
  if (/education/i.test(text)) add("What is the education?");
  if (/\b(skills|technical skills|technology)\b/i.test(text)) add("What are the skills?");
  return chips;
}

const EMAIL = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i;

function questionKind(question) {
  const text = question.trim().replace(/[?.!]+$/g, "").toLowerCase();
  if (
    /^(what is this( document| pdf| file)?( about)?|what is it about|what's this( about)?|whats this( about)?|summary|summarize|summarise|overview|what does this (document|pdf|file) say|tell me about (this|it)( document| file| pdf)?)$/.test(
      text,
    )
  ) {
    return "overview";
  }
  if (/e-?mail/.test(text)) return "email";
  if (/\b(phone|mobile|cell|contact no|contact number)\b/.test(text)) return "phone";
  if (/\baddress\b/.test(text) || /\bwhere\b/.test(text) && /\b(live|located|based)\b/.test(text)) return "address";
  return "general";
}

function typedAnswer(kind, index) {
  if (kind === "email") {
    const hit = index.find((item) => EMAIL.test(item.passage));
    if (!hit) return miss("");
    const email = hit.passage.match(EMAIL)[0];
    return found(lineContaining(hit.passage, email), email);
  }
  if (kind === "phone") {
    const hit = index.find((item) => findPhone(item.passage));
    if (!hit) return miss("");
    const phone = findPhone(hit.passage);
    return found(lineContaining(hit.passage, phone), phone);
  }
  if (kind === "address") {
    const hit = index.find((item) => findAddress(item.passage));
    if (!hit) return miss("");
    const line = hit.passage.split("\n").find((item) => findAddress(item)) || hit.passage;
    return found(line.trim(), "");
  }
  return null;
}

function findPhone(text) {
  const matches = text.match(/(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d[\d\s()-]{8,}\d/g) || [];
  return matches.map((item) => item.trim()).find((item) => item.replace(/\D/g, "").length >= 10) || "";
}

function findAddress(text) {
  return /\baddress\s*[:\-]/i.test(text)
    || /\b(street|road|nagar|avenue|lane|pincode|pin code)\b/i.test(text)
    || /\b\d{6}\b/.test(text);
}

function lineContaining(passage, needle) {
  return passage.split("\n").map((line) => line.trim()).find((line) => line.includes(needle)) || needle;
}

function bestLine(passage, question, span) {
  const lines = passage.split("\n").map((line) => line.trim()).filter((line) => line.length > 18 || /\d/.test(line));
  const pool = lines.length ? lines : passage.split("\n").map((line) => line.trim()).filter(Boolean);
  const asked = question.toLowerCase();
  if (/skill/.test(asked)) {
    const skillLine = pool.find((line) => /python|sql|excel|tableau|java|power bi|tensorflow|pandas/i.test(line));
    if (skillLine) return skillLine;
  }
  if (/educat|degree|cgpa|gpa/.test(asked)) {
    const degree = pool.find((line) => /b\.?\s?tech|m\.?\s?tech|bachelor|master|institute|university|college|school/i.test(line));
    if (degree) return degree;
  }
  if (span) {
    const container = pool.find((line) => line.toLowerCase().includes(span.toLowerCase()));
    if (container && !isBareHeading(span, container)) return container;
  }
  const words = question.toLowerCase().split(/\W+/).filter((word) => word.length > 3 && !STOP.has(word));
  const ranked = pool
    .map((line) => ({ line, hits: words.filter((word) => line.toLowerCase().includes(word)).length }))
    .sort((a, b) => b.hits - a.hits || b.line.length - a.line.length);
  if (ranked[0]?.hits) return ranked[0].line;
  return pool.slice().sort((a, b) => b.length - a.length)[0] || passage;
}

function keywordBoost(question, passage) {
  const asked = question.toLowerCase();
  const text = passage.toLowerCase();
  let boost = 0;
  if (/skill/.test(asked) && /python|sql|excel|tableau|technolog|skill|java|power bi/.test(text)) boost += 0.28;
  if (/educat|degree|college|university|cgpa|gpa/.test(asked) && /b\.?\s?tech|degree|university|college|institute|school|cgpa|gpa/.test(text)) boost += 0.28;
  if (/project/.test(asked) && /project|built|develop/.test(text)) boost += 0.22;
  if (/experience|work|intern/.test(asked) && /intern|experience|company|worked/.test(text)) boost += 0.22;
  return boost;
}

function isBareHeading(span, line) {
  return span.length < 16 && line.trim() === span && !/\d/.test(span);
}

const STOP = new Set(["what", "this", "that", "with", "from", "about", "have", "your", "document", "does", "tell"]);

function found(answer, highlight) {
  return {
    matched: true,
    kind: "answer",
    answer,
    highlight: highlight && highlight !== answer ? highlight : "",
    source: answer,
    related: [],
  };
}

function brief(answer) {
  return { matched: true, kind: "brief", answer, highlight: "", source: "", related: [] };
}

function miss(closest) {
  return {
    matched: false,
    kind: "miss",
    answer: closest
      ? "That does not show up as a clear fact in this file. The nearest line is below."
      : "That does not show up in this file.",
    highlight: "",
    source: closest,
    related: [],
  };
}

function report(onProgress, label, update) {
  if (!onProgress || !update) return;
  if (update.status === "progress" && update.total) {
    onProgress({ label, ratio: Math.max(0, Math.min(1, update.loaded / update.total)) });
  }
}

function chunkText(text) {
  const lines = [];
  for (const line of text.split(/\n+/)) {
    const clean = line.replace(/[ \t]+/g, " ").trim();
    if (!clean || lines[lines.length - 1] === clean) continue;
    lines.push(clean);
  }
  const windows = [];
  let current = [];
  let length = 0;
  for (const line of lines) {
    if (length + line.length + 1 > CHUNK_SIZE && current.length) {
      windows.push(current.join("\n"));
      const keep = current[current.length - 1];
      current = keep.length < 90 ? [keep] : [];
      length = current.reduce((sum, item) => sum + item.length + 1, 0);
    }
    current.push(line);
    length += line.length + 1;
  }
  if (current.length) windows.push(current.join("\n"));
  return windows;
}

function extendSpan(span, passage) {
  if (!span?.includes("@")) return span;
  const at = passage.indexOf(span);
  if (at < 0) return span;
  let end = at + span.length;
  while (end < passage.length && /[A-Za-z0-9.@_-]/.test(passage[end])) end += 1;
  return passage.slice(at, end).replace(/[.,;:]+$/g, "");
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
