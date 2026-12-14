import "./style.css";
import { ask, buildIndex, loadModels, modelsReady, suggestQuestions } from "./engine.js";
import { assertDocument, extractImage, extractPdf } from "./pdf.js";

const fileInput = document.querySelector("#file");
const drop = document.querySelector("#drop");
const sampleButton = document.querySelector("#sample");
const clearButton = document.querySelector("#clear");
const fileCard = document.querySelector("#file-card");
const fileName = document.querySelector("#file-name");
const fileDetail = document.querySelector("#file-detail");
const readyPill = document.querySelector("#ready-pill");
const statusDot = document.querySelector("#status-dot");
const status = document.querySelector("#status");
const bar = document.querySelector("#bar");
const linesLabel = document.querySelector("#lines-label");
const linesList = document.querySelector("#lines");
const prompts = document.querySelector("#prompts");
const transcript = document.querySelector("#transcript");
const form = document.querySelector("#ask");
const questionInput = document.querySelector("#question");
const submitButton = document.querySelector("#submit");

const messages = [];
let index = [];
let busy = false;
let ready = false;
let suggestions = [];

setStatus("Preparing the reading models…");
renderTranscript();
syncComposer();
loadModels((update) => {
  setStatus(update.label);
  setBar(update.ratio);
})
  .then(() => {
    ready = true;
    setStatus("Ready for a PDF or an image.");
    setBar(1);
    syncComposer();
  })
  .catch(() => {
    setStatus("The reading models could not be downloaded. Check the connection and reload the page.", true);
    setBar(0);
  });

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) ingest(file);
  fileInput.value = "";
});

drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("hot");
});
drop.addEventListener("dragleave", () => drop.classList.remove("hot"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("hot");
  const file = event.dataTransfer?.files?.[0];
  if (file) ingest(file);
});

sampleButton.addEventListener("click", async () => {
  if (busy || !ready) return;
  try {
    setBusy(true);
    setStatus("Fetching the sample invoice…");
    const response = await fetch(`${import.meta.env.BASE_URL}sample-invoice.pdf`);
    if (!response.ok) throw new Error("The sample invoice is unavailable.");
    const blob = await response.blob();
    await ingest(new File([blob], "sample-invoice.pdf", { type: "application/pdf" }));
  } catch (error) {
    setStatus(error.message || "The sample invoice could not be opened.", true);
    setBusy(false);
    syncComposer();
  }
});

clearButton.addEventListener("click", () => {
  index = [];
  messages.length = 0;
  suggestions = [];
  showFile("", "");
  showLines([]);
  renderPrompts();
  clearButton.hidden = true;
  setStatus(ready ? "Ready for a PDF or an image." : "Preparing the reading models…");
  renderTranscript();
  syncComposer();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy || !index.length) return;
  questionInput.value = "";
  messages.push({ role: "user", text: question });
  setBusy(true);
  setStatus("Searching the document…");
  renderTranscript();
  try {
    const result = await ask(question, index);
    messages.push({
      role: "bot",
      kind: result.kind,
      text: result.answer,
      highlight: result.highlight,
      source: result.source,
      sourceLabel: "From the document",
      related: result.related,
    });
    setStatus("Ready for another question.");
  } catch {
    messages.push({
      role: "bot",
      text: "That question could not be answered. Try again in a moment.",
      source: "",
    });
    setStatus("The question failed.", true);
  } finally {
    setBusy(false);
    renderTranscript();
    syncComposer();
    questionInput.focus();
  }
});

async function ingest(file) {
  let kind = "";
  try {
    kind = assertDocument(file);
  } catch (error) {
    setStatus(error.message, true);
    return;
  }
  if (!modelsReady()) {
    setStatus("The reading models are still downloading.", true);
    return;
  }

  setBusy(true);
  messages.length = 0;
  index = [];
  renderTranscript();
  clearButton.hidden = true;
  showFile(file.name, "Reading…");
  try {
    const extracted = kind === "image"
      ? await extractImage(file, (label) => setStatus(label))
      : await extractPdf(new Uint8Array(await file.arrayBuffer()), (label) => setStatus(label));
    document.querySelector(".file-glyph").textContent = kind === "image" ? "IMG" : "PDF";
    if (!extracted.text.trim()) {
      throw new Error("No text could be read from that PDF.");
    }
    setStatus("Indexing the document…");
    index = await buildIndex(extracted.text);
    const pageLabel = kind === "image"
      ? "1 image"
      : extracted.pageCount === 1
        ? "1 page"
        : `${extracted.pageCount} pages`;
    const passageLabel = index.length === 1 ? "1 passage" : `${index.length} passages`;
    const extra = [
      extracted.ocrPages ? `${extracted.ocrPages} scanned` : "",
      extracted.skipped ? `${extracted.skipped} left unread` : "",
    ].filter(Boolean);
    showFile(file.name, [pageLabel, passageLabel, extra.join(", ")].filter(Boolean).join(" · "));
    showLines(index.map((item) => item.passage));
    suggestions = suggestQuestions(index.map((item) => item.passage));
    renderPrompts();
    clearButton.hidden = false;
    setStatus("PDF is processed.");
    renderTranscript();
    questionInput.focus();
  } catch (error) {
    index = [];
    suggestions = [];
    showFile("", "");
    showLines([]);
    renderPrompts();
    clearButton.hidden = true;
    setStatus(error.message || "That PDF could not be read.", true);
  } finally {
    setBusy(false);
    syncComposer();
  }
}

function renderTranscript() {
  transcript.replaceChildren();
  if (!messages.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    const heading = document.createElement("h2");
    heading.textContent = busy
      ? "Reading every line."
      : index.length
        ? "The page is open."
        : "Drop a page. Ask it anything.";
    const copy = document.createElement("p");
    copy.className = "lede";
    copy.textContent = index.length
      ? "Ask something specific. The answer is written from the lines that match."
      : "A PDF or a photo. Nothing leaves this browser.";
    empty.append(heading, copy);
    if (!index.length && !busy) {
      const steps = document.createElement("ol");
      steps.className = "steps";
      for (const [title, detail] of [
        ["Open", "A PDF or a photo of a page."],
        ["Ask", "A question about what the file says."],
        ["Read", "An answer written from the matching passage."],
      ]) {
        const item = document.createElement("li");
        const name = document.createElement("strong");
        name.textContent = title;
        const note = document.createElement("span");
        note.textContent = detail;
        item.append(name, note);
        steps.append(item);
      }
      empty.append(steps);
    }
    transcript.append(empty);
    return;
  }

  for (const message of messages) {
    const row = document.createElement("div");
    row.className = `bubble ${message.role} ${message.kind || ""}`;
    const body = document.createElement("div");
    body.className = "body";
    if (message.kind === "brief") {
      const cite = document.createElement("p");
      cite.className = "cite";
      cite.textContent = "Opening lines";
      body.append(cite);
    }
    const text = document.createElement("p");
    text.className = message.role === "bot" ? "answer" : "";
    fillHighlighted(text, message.text, message.highlight);
    body.append(text);
    if (message.source) {
      const cite = document.createElement("p");
      cite.className = "cite";
      cite.textContent = message.sourceLabel || "Closest line";
      const source = document.createElement("p");
      source.className = "source";
      source.textContent = message.source;
      body.append(cite, source);
    }
    if (message.related?.length) {
      const related = document.createElement("div");
      related.className = "related";
      const cite = document.createElement("p");
      cite.className = "cite";
      cite.textContent = "Also nearby";
      related.append(cite);
      for (const line of message.related) {
        const item = document.createElement("p");
        item.textContent = line;
        related.append(item);
      }
      body.append(related);
    }
    row.append(body);
    transcript.append(row);
  }
  if (busy && messages.at(-1)?.role === "user") {
    const pending = document.createElement("div");
    pending.className = "bubble bot";
    const thinking = document.createElement("div");
    thinking.className = "thinking";
    thinking.setAttribute("role", "status");
    thinking.setAttribute("aria-label", "Searching the document");
    for (let mark = 0; mark < 3; mark += 1) thinking.append(document.createElement("i"));
    pending.append(thinking);
    transcript.append(pending);
  }
  transcript.scrollTop = transcript.scrollHeight;
}

function showFile(name, detail) {
  fileName.textContent = name;
  fileDetail.textContent = detail;
  fileCard.hidden = !name;
}

function showLines(passages) {
  linesList.replaceChildren();
  for (const passage of passages) {
    const item = document.createElement("li");
    item.textContent = passage;
    linesList.append(item);
  }
  const visible = passages.length > 0;
  linesList.hidden = !visible;
  linesLabel.hidden = !visible;
}

function renderPrompts() {
  prompts.replaceChildren();
  for (const suggestion of suggestions) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = suggestion;
    chip.addEventListener("click", () => {
      if (busy || !index.length) return;
      questionInput.value = suggestion;
      form.requestSubmit();
    });
    prompts.append(chip);
  }
}

function fillHighlighted(node, text, highlight) {
  node.replaceChildren();
  if (!highlight || !text?.includes(highlight)) {
    node.textContent = text || "";
    return;
  }
  const at = text.indexOf(highlight);
  node.append(document.createTextNode(text.slice(0, at)));
  const mark = document.createElement("mark");
  mark.textContent = highlight;
  node.append(mark, document.createTextNode(text.slice(at + highlight.length)));
}

function setBusy(value) {
  busy = value;
  document.body.classList.toggle("reading", value);
  syncComposer();
}

function syncComposer() {
  const enabled = ready && !busy && index.length > 0;
  document.body.classList.toggle("armed", enabled);
  questionInput.disabled = !enabled;
  submitButton.disabled = !enabled;
  questionInput.placeholder = enabled ? "Ask a question about this document" : "Open a PDF or image to ask a question";
  sampleButton.disabled = busy || !ready;
  fileInput.disabled = busy || !ready;
  readyPill.hidden = !(ready && index.length && !busy);
  paintDot();
}

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle("bad", isError);
  paintDot();
}

function paintDot() {
  statusDot.className = "dot";
  if (status.classList.contains("bad")) statusDot.classList.add("bad");
  else if (busy || !ready) statusDot.classList.add("wait");
  else statusDot.classList.add("ready");
}

function setBar(ratio) {
  const value = Number.isFinite(ratio) ? ratio : 0;
  const track = document.querySelector("#bar-track");
  if (value <= 0 || value >= 1) {
    track.hidden = true;
    return;
  }
  track.hidden = false;
  bar.style.width = `${Math.round(value * 100)}%`;
}
