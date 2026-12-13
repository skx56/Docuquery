import { pipeline } from "@huggingface/transformers";

const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
const EMAIL = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i;
const STOP = new Set("a an the of for to and or in on at by from with this that these those is are was were be been what which who whom whose when where why how about document file pdf please tell me".split(" "));

let embedder;
let writer;

export function modelsReady() {
  return Boolean(embedder && writer);
}

export async function loadModels(onProgress) {
  if (modelsReady()) return;
  onProgress?.({ label: "Downloading the search model…", ratio: 0 });
  embedder = await pipeline("feature-extraction", "Xenova/bge-base-en-v1.5", {
    dtype: "q8",
    progress_callback: (update) => report(onProgress, "Downloading the search model…", update),
  });
  onProgress?.({ label: "Downloading the answer model…", ratio: 0 });
  writer = await pipeline("text-generation", "onnx-community/Qwen2.5-0.5B-Instruct", {
    dtype: "q4f16",
    progress_callback: (update) => report(onProgress, "Downloading the answer model…", update),
  });
  onProgress?.({ label: "Ready for a document.", ratio: 1 });
}

export async function buildIndex(text) {
  const passages = chunkDocument(text);
  if (!passages.length) return [];
  const vectors = [];
  for (let start = 0; start < passages.length; start += 8) {
    const batch = passages.slice(start, start + 8);
    const tensor = await embedder(batch, { pooling: "mean", normalize: true });
    vectors.push(...tensor.tolist());
  }
  const index = passages.map((passage, number) => ({ passage, vector: vectors[number] }));
  index.stats = bm25Stats(passages);
  return index;
}

export async function ask(question, index) {
  const passages = index.map((item) => item.passage);
  if (isOverview(question)) {
    const lines = distinctiveLines(passages);
    const written = await writeAnswer("What is this document, and what are its main facts?", lines);
    const answer = usable(written) && !looksBroken(written) && grounded(written, lines)
      ? written
      : narrative(lines).slice(0, 4).join("\n");
    return {
      matched: true,
      kind: "brief",
      answer,
      highlight: "",
      source: lines[0] || "",
      related: lines.slice(1, 3),
    };
  }

  const queryTensor = await embedder(`${QUERY_PREFIX}${question}`, { pooling: "mean", normalize: true });
  const query = queryTensor.tolist()[0];
  const lexical = index.map((item) => bm25(contentTokens(question), item.passage, index.stats));
  const maxLexical = Math.max(...lexical, 1e-6);
  const ranked = index
    .map((item, number) => ({
      ...item,
      dense: cosine(query, item.vector),
      lexical: lexical[number] / maxLexical,
    }))
    .map((item) => ({ ...item, score: item.dense * 0.46 + item.lexical * 0.54 }))
    .sort((a, b) => b.score - a.score);

  const focused = focusLines(question, passages);
  const best = ranked[0];
  if (!focused.length && best && best.dense < 0.34 && best.lexical < 0.18) {
    return miss();
  }

  const context = [];
  const add = (text) => {
    const clean = text.trim();
    if (!clean || context.some((item) => item.includes(clean) || clean.includes(item))) return;
    context.push(clean);
  };
  for (const line of focused.slice(0, 6)) add(line);
  for (const hit of ranked.slice(0, 5)) {
    if (context.length >= 6) break;
    add(hit.passage);
  }
  const packed = pack(context, 1700);
  if (!packed.length) return miss();

  let answer = await writeAnswer(question, packed);
  const fact = factIn(question, focused.length ? focused : packed);
  const unsupported = !usable(answer) || looksBroken(answer) || !grounded(answer, packed);
  const missedFact = fact && !answer.toLowerCase().includes(fact.toLowerCase());
  const missedList = focused.length > 1 && !covers(answer, focused);
  if (unsupported || missedFact || missedList) {
    if (fact) answer = sentenceFor(question, fact);
    else if (focused.length) answer = narrative(focused).filter((line) => line.length > 12).slice(0, 4).join("\n");
    else answer = "";
  }
  if (!usable(answer) || looksBroken(answer)) return miss();
  return {
    matched: true,
    kind: "answer",
    answer,
    highlight: fact && answer.includes(fact) ? fact : "",
    source: packed[0],
    related: packed.slice(1, 3),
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
    if (/amount|total|\$|dollar/i.test(text)) add("What is the amount due?");
    if (/due/i.test(text)) add("When is payment due?");
    return chips;
  }
  if (EMAIL.test(text)) add("What is the email?");
  if (phoneIn(text)) add("What is the phone number?");
  if (/educat|institute|university|college|school/i.test(text)) add("What is the education?");
  if (/intern|experience|project/i.test(text)) add("What is the experience?");
  return chips.slice(0, 4);
}

function report(onProgress, label, update) {
  if (!onProgress || !update) return;
  if (update.status === "progress" && update.total) {
    onProgress({ label, ratio: Math.max(0, Math.min(1, update.loaded / update.total)) });
  }
}

async function writeAnswer(question, passages) {
  const context = passages.map((passage, number) => `(${number + 1}) ${passage}`).join("\n");
  const messages = [
    {
      role: "system",
      content: "You answer questions about one document. Use only the numbered passages. Reply in one or two sentences and copy names, numbers, dates, and addresses exactly. If the passages do not contain the answer, reply with exactly: That is not in this document.",
    },
    { role: "user", content: `Passages:\n${context}\n\nQuestion: ${question}` },
  ];
  const output = await writer(messages, { max_new_tokens: 140, do_sample: false });
  const generated = output?.[0]?.generated_text;
  const content = Array.isArray(generated) ? generated.at(-1)?.content : generated;
  return String(content || "").trim();
}

function looksBroken(answer) {
  const letters = answer.match(/[A-Za-z]/g)?.length || 0;
  const odd = answer.match(/[^\n\r\t\x20-\x7E]/g)?.length || 0;
  return letters < 8 || odd > Math.max(2, letters * 0.08);
}

const META = new Set("provided passage passages document answer following according states says mentioned listed given above below number email address phone question asked based only using these this that with from have been also into over such refers process means through various other relevant information details includes include".split(" "));

function grounded(answer, passages) {
  const blob = passages.join("\n").toLowerCase();
  const words = tokens(answer).filter((word) => word.length > 3 && !STOP.has(word) && !META.has(word));
  if (!words.length) return false;
  const hits = words.filter((word) => blob.includes(word));
  return hits.length / words.length >= 0.6;
}

function covers(answer, lines) {
  const text = answer.toLowerCase();
  const covered = lines.filter((line) => {
    const keys = tokens(line).filter((word) => word.length > 4 && !STOP.has(word));
    const unique = keys.filter((word) => lines.filter((other) => other.toLowerCase().includes(word)).length === 1);
    const probe = unique.length ? unique : keys;
    return probe.some((word) => text.includes(word));
  });
  return covered.length === lines.length;
}

function narrative(lines) {
  const contact = /email|phone|@|\b\d{10,}\b/i;
  return [...lines.filter((line) => !contact.test(line)), ...lines.filter((line) => contact.test(line))];
}

function usable(answer) {
  if (!answer) return false;
  return !/not in this document|not in the document|not in this passage|do not contain|does not contain|cannot find|no information/i.test(answer);
}

function isOverview(question) {
  const text = question.trim().replace(/[?.!]+$/g, "").toLowerCase();
  return /^(what is this( document| pdf| file| image)?( about)?|what is it about|what's this( about)?|whats this( about)?|summary|summarize|summarise|overview|tell me about (this|it)( document| file| pdf| image)?)$/.test(text);
}

function focusLines(question, passages) {
  const asked = question.toLowerCase();
  const lines = passages.flatMap((passage) => passage.split("\n")).map((line) => line.trim()).filter(Boolean);
  let pattern = null;
  if (/e-?mail/.test(asked)) pattern = EMAIL;
  else if (/\b(phone|mobile|cell)\b/.test(asked)) pattern = /(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d[\d\s()-]{8,}\d/;
  else if (/invoice (number|no|#)/.test(asked)) pattern = /invoice|inv[-\s]?\d+/i;
  else if (/amount|how much|total|cost|price/.test(asked)) pattern = /amount|total|\$|dollar|usd|rs\.?|inr|price|cost/i;
  else if (/when|date/.test(asked)) pattern = /january|february|march|april|may|june|july|august|september|october|november|december|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?/i;
  else if (/address|where.*(live|located|based)/.test(asked)) pattern = /address|street|road|avenue|lane|nagar|city/i;
  else if (/educat|degree|college|university|school|cgpa|gpa/.test(asked)) pattern = /educat|b\.?\s?tech|m\.?\s?tech|degree|institute|university|college|school|cgpa|gpa/i;
  else if (/intern|experience|work/.test(asked)) pattern = /intern|experience|worked|employed|project/i;
  else if (/skill|technolog/.test(asked)) pattern = /skill|python|sql|java|excel|technolog/i;
  if (!pattern) return [];
  const found = [];
  for (const line of lines) {
    if (!pattern.test(line) || found.includes(line)) continue;
    found.push(line);
    if (found.length >= 8) break;
  }
  return found;
}

function factIn(question, lines) {
  const blob = lines.join("\n");
  const asked = question.toLowerCase();
  if (/e-?mail/.test(asked)) return blob.match(EMAIL)?.[0] || "";
  if (/\b(phone|mobile|cell)\b/.test(asked)) return phoneIn(blob);
  if (/invoice (number|no|#)/.test(asked)) return blob.match(/\bINV[-\s]?\d+\b/i)?.[0] || "";
  return "";
}

function sentenceFor(question, fact) {
  const asked = question.toLowerCase();
  if (/e-?mail/.test(asked)) return `The email address is ${fact}.`;
  if (/\b(phone|mobile|cell)\b/.test(asked)) return `The phone number is ${fact}.`;
  if (/invoice/.test(asked)) return `The invoice number is ${fact}.`;
  return fact;
}

function phoneIn(text) {
  const matches = text.match(/(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d[\d\s()-]{8,}\d/g) || [];
  return matches.map((item) => item.trim()).find((item) => item.replace(/\D/g, "").length >= 10) || "";
}

function distinctiveLines(passages) {
  const lines = [];
  for (const passage of passages) {
    for (const raw of passage.split("\n")) {
      const line = raw.trim();
      if (line.length < 18) continue;
      if (lines.some((kept) => kept.slice(0, 42).toLowerCase() === line.slice(0, 42).toLowerCase())) continue;
      lines.push(line);
    }
  }
  if (lines.length <= 8) return lines;
  const picked = [];
  for (let step = 0; step < 8; step += 1) {
    picked.push(lines[Math.round((step * (lines.length - 1)) / 7)]);
  }
  return picked;
}

function pack(parts, budget) {
  const kept = [];
  let total = 0;
  for (const part of parts) {
    if (total > budget && kept.length) break;
    kept.push(part);
    total += part.length;
  }
  return kept;
}

function miss() {
  return {
    matched: false,
    kind: "miss",
    answer: "That is not in this document.",
    highlight: "",
    source: "",
    related: [],
  };
}

function chunkDocument(text) {
  const lines = [];
  for (const raw of text.split(/\n+/)) {
    const line = raw.replace(/[ \t]+/g, " ").trim();
    if (!line || lines.at(-1) === line) continue;
    lines.push(line);
  }
  const windows = [];
  let current = [];
  let length = 0;
  const push = () => {
    const joined = current.join("\n").trim();
    if (joined && !windows.includes(joined)) windows.push(joined);
  };
  for (const line of lines) {
    if (length + line.length + 1 > 380 && current.length) {
      push();
      const keep = current.at(-1);
      current = keep && keep.length < 120 ? [keep] : [];
      length = current.reduce((sum, item) => sum + item.length + 1, 0);
    }
    current.push(line);
    length += line.length + 1;
    if (EMAIL.test(line) || phoneIn(line)) {
      if (!windows.includes(line)) windows.push(line);
    }
  }
  if (current.length) push();
  return windows;
}

function bm25Stats(passages) {
  const df = new Map();
  let total = 0;
  for (const passage of passages) {
    const seen = new Set(tokens(passage));
    total += tokens(passage).length;
    for (const token of seen) df.set(token, (df.get(token) || 0) + 1);
  }
  return { df, count: passages.length, average: total / Math.max(1, passages.length) };
}

function bm25(queryTokens, passage, stats) {
  const counts = new Map();
  const words = tokens(passage);
  for (const token of words) counts.set(token, (counts.get(token) || 0) + 1);
  let score = 0;
  const k1 = 1.4;
  const b = 0.75;
  for (const token of new Set(queryTokens)) {
    const freq = counts.get(token) || 0;
    if (!freq) continue;
    const docs = stats.df.get(token) || 0;
    const idf = Math.log(1 + (stats.count - docs + 0.5) / (docs + 0.5));
    score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (words.length / stats.average))));
  }
  return score;
}

function contentTokens(text) {
  return tokens(text).filter((token) => !STOP.has(token) || /\d/.test(token));
}

function tokens(text) {
  return (text.toLowerCase().match(/[a-z0-9]+(?:[.@_+-][a-z0-9]+)*/g) || []).filter((token) => token.length > 1);
}

function cosine(left, right) {
  let total = 0;
  const length = Math.min(left.length, right.length);
  for (let index = 0; index < length; index += 1) total += left[index] * right[index];
  return total;
}
