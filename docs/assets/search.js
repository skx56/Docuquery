const ignored = new Set(
  "a an and the what s who is when do does why where which how can i me you for your my we our are it have get of with on in per at that for from to about much many this there tell please explain document source file policy guide handbook".split(
    " ",
  ),
);
const aliases = {
  vacation: "pto",
  holiday: "pto",
  leave: "leave",
  lodging: "hotel",
  hotels: "hotel",
  accommodation: "hotel",
  maximum: "limit",
  cap: "limit",
  budget: "allowance",
  stipend: "allowance",
  cost: "price",
  refunds: "refund",
  returnable: "return",
  coverage: "cover",
  wfh: "remote",
  training: "learning",
  food: "meal",
  days: "day",
  spend: "limit",
};
function terms(text) {
  return [...text.toLowerCase().matchAll(/[\p{L}\p{N}_]+/gu)]
    .map((x) => x[0])
    .filter((t) => !ignored.has(t))
    .map((t) =>
      Object.hasOwn(aliases, t) ? aliases[t] : t.replace(/(?<=.{3})s$/, ""),
    );
}
function chunks(page) {
  const result = [];
  let title = "",
    buffer = "";
  function flush() {
    if (buffer.trim()) result.push({ ...page, text: buffer.trim(), title });
    buffer = "";
  }
  for (const line of page.text.split(/\n/)) {
    if (!line.trim()) {
      flush();
      continue;
    }
    if (/^#+\s/.test(line)) {
      flush();
      title = line.replace(/^#+\s+/, "");
      continue;
    }
    for (const part of line.split(/(?<=[.!?])(?=\s)/)) {
      if (buffer.length + part.length > 460) flush();
      for (let i = 0; i < part.length; i += 480) {
        if (i) flush();
        buffer += part.slice(i, i + 480);
      }
    }
    buffer += "\n";
  }
  flush();
  return result;
}
export function search(pages, question) {
  const query = new Set(terms(question));
  const docs = pages
    .flatMap(chunks)
    .map((doc) => ({ ...doc, tokens: terms(doc.title + " " + doc.text) }));
  if (!docs.length) return [];
  const average =
    docs.reduce((s, d) => s + d.tokens.length, 0) / docs.length || 1;
  for (const doc of docs) {
    doc.score = 0;
    doc.hits = 0;
  }
  for (const word of query) {
    const df = docs.filter((d) => d.tokens.includes(word)).length;
    const idf = Math.log(1 + (docs.length - df + 0.5) / (df + 0.5));
    for (const d of docs) {
      const n = d.tokens.filter((t) => t === word).length;
      if (n) {
        d.score +=
          ((terms(d.title).includes(word) ? 1.8 : 1) * idf * n * 2.2) /
          (n + 1.2 * (0.25 + (0.75 * d.tokens.length) / average));
        d.hits++;
      }
    }
  }
  const ranked = docs
    .filter((d) => d.hits > 0)
    .sort((a, b) => b.score - a.score);
  if (!ranked.length || ranked[0].hits < Math.min(2, Math.ceil(query.size / 3)))
    return [];
  return ranked
    .filter((d) => d.score >= ranked[0].score * 0.55)
    .slice(0, 3)
    .map(({ source, page, text }) => ({ source, page, text }));
}
