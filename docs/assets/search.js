const ignored = new Set(
  "a an and the what s who is when do does why where which how can i me you for your my we our are it have get of with on in per at that from to about much many this there tell please explain document source file was were would could should its has be did".split(
    " ",
  ),
);
function terms(text) {
  return (text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [])
    .filter((t) => !ignored.has(t))
    .map((t) => t.replace(/(?<=.{3}[^s])s$/, ""));
}

// Keep page boundaries for citations. Group short PDF lines into passages.
function chunks({ source, page, text }) {
  const parts = [];
  let buffer = "";
  function flush() {
    if (buffer) parts.push({ source, page, text: buffer });
    buffer = "";
  }
  for (const line of text.split(/\n+/)) {
    if (/^#+\s/.test(line) && buffer.length >= 180) flush();
    for (let sentence of line.trim().split(/(?<=[.!?])\s+/)) {
      if (!sentence) continue;
      if (buffer.length + sentence.length > 500) flush();
      while (sentence.length > 500) {
        const space = sentence.lastIndexOf(" ", 500);
        const end = space > 250 ? space : 500;
        buffer = sentence.slice(0, end);
        flush();
        sentence = sentence.slice(end).trimStart();
      }
      buffer +=
        (buffer ? (line.trim().startsWith(sentence) ? "\n" : " ") : "") +
        sentence;
    }
  }
  flush();
  return parts;
}

export function passages(pages) {
  return pages.flatMap(chunks);
}

export function overview(question) {
  return /\b(summari[sz]e|summary|overview|gist|key (points|takeaways)|main (idea|points)|highlights|tl;dr)\b|what(?:'s| is) (?:this|the|my) (?:\w+ )?about\b/i.test(
    question,
  );
}

export function highlights(docs) {
  // Cover different files first, then sample across the document.
  const first = new Map();
  for (const doc of docs)
    if (!first.has(doc.source)) first.set(doc.source, doc);
  const picks = new Set(first.values());
  for (let i = 0; i < 5 && docs.length; i++)
    picks.add(docs[Math.round((i * (docs.length - 1)) / 4)]);
  return [...picks].slice(0, 5);
}

export function rank(docs, question, similarity = []) {
  const query = new Set(terms(question));
  const tokens = docs.map((d) => terms(d.text));
  const average = tokens.reduce((s, t) => s + t.length, 0) / docs.length || 1;
  const scores = docs.map(() => 0);
  for (const word of query) {
    const counts = tokens.map((ts) => ts.filter((t) => t === word).length);
    const df = counts.filter(Boolean).length;
    const idf = Math.log(1 + (docs.length - df + 0.5) / (df + 0.5));
    counts.forEach((n, i) => {
      scores[i] +=
        (idf * n * 2.2) /
        (n + 1.2 * (0.25 + (0.75 * tokens[i].length) / average));
    });
  }
  const best = Math.max(0, ...scores);
  return docs
    .map((doc, i) => {
      const cosine = similarity[i] || 0;
      const lexical = best ? scores[i] / best : 0;
      return { doc, cosine, lexical, score: cosine + 0.28 * lexical };
    })
    .sort((a, b) => b.score - a.score);
}

export function search(pages, question) {
  const docs = passages(pages);
  if (overview(question)) return highlights(docs);
  return rank(docs, question)
    .filter((r) => r.lexical > 0)
    .slice(0, 3)
    .map((r) => r.doc);
}

// Show the assertion the document actually makes alongside the predicted span.
export function evidence(text, answer) {
  const sentence =
    text.split(/(?<=[.!?])\s+|\n+/).find((s) => s.includes(answer)) || text;
  const index = sentence.indexOf(answer);
  return [
    sentence.slice(0, index),
    answer,
    sentence.slice(index + answer.length),
  ];
}
