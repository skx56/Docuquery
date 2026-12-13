import * as pdfjs from "pdfjs-dist";
import workerSrc from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { createWorker } from "tesseract.js";

pdfjs.GlobalWorkerOptions.workerSrc = workerSrc;

const MAX_BYTES = 15 * 1024 * 1024;
const MAX_PAGES = 25;
const MAX_OCR_PAGES = 12;

const IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);

export function documentKind(file) {
  const name = (file.name || "").toLowerCase();
  if (file.type === "application/pdf" || name.endsWith(".pdf")) return "pdf";
  if (IMAGE_TYPES.has(file.type) || /\.(png|jpe?g|webp|gif)$/.test(name)) return "image";
  return "";
}

export function assertDocument(file) {
  const kind = documentKind(file);
  if (!kind) throw new Error("Choose a PDF or an image.");
  if (file.size > MAX_BYTES) throw new Error("That file is over 15 MB.");
  return kind;
}

export async function extractPdf(data, onProgress) {
  const pdf = await pdfjs.getDocument({ data }).promise;
  const pageCount = Math.min(pdf.numPages, MAX_PAGES);
  const pages = [];
  let ocrPages = 0;
  let worker = null;

  try {
    for (let number = 1; number <= pageCount; number += 1) {
      onProgress?.(`Reading page ${number} of ${pageCount}`);
      const page = await pdf.getPage(number);
      const text = tidy(await pageText(page));
      if (text.length >= 80) {
        pages.push(text);
        continue;
      }
      if (ocrPages >= MAX_OCR_PAGES) {
        if (text) pages.push(text);
        continue;
      }
      onProgress?.(`Reading a scanned page (${number} of ${pageCount})`);
      worker = worker || (await createWorker("eng"));
      const canvas = await renderPage(page);
      const result = await worker.recognize(canvas);
      ocrPages += 1;
      const scanned = tidy(result.data.text || "");
      const chosen = scanned.length > text.length ? scanned : text;
      if (chosen) pages.push(chosen);
    }
  } finally {
    if (worker) await worker.terminate();
  }

  return {
    text: pages.join("\n\n"),
    pageCount,
    ocrPages,
    skipped: pdf.numPages - pageCount,
  };
}

export async function extractImage(file, onProgress) {
  onProgress?.("Reading the image…");
  const worker = await createWorker("eng");
  try {
    const result = await worker.recognize(file);
    return {
      text: tidy(result.data.text || ""),
      pageCount: 1,
      ocrPages: 1,
      skipped: 0,
    };
  } finally {
    await worker.terminate();
  }
}

async function pageText(page) {
  const content = await page.getTextContent();
  const glyphs = [];
  for (const item of content.items) {
    if (!("str" in item) || !item.str) continue;
    glyphs.push({
      x: item.transform[4],
      y: item.transform[5],
      w: item.width || item.str.length * 4,
      h: item.height || 8,
      text: item.str,
    });
  }
  if (!glyphs.length) return "";
  const columns = splitColumns(glyphs);
  return columns.map((column) => linesFrom(column)).filter(Boolean).join("\n\n");
}

function splitColumns(glyphs) {
  const minX = Math.min(...glyphs.map((glyph) => glyph.x));
  const maxX = Math.max(...glyphs.map((glyph) => glyph.x + glyph.w));
  const mid = (minX + maxX) / 2;
  const left = glyphs.filter((glyph) => glyph.x + glyph.w / 2 < mid);
  const right = glyphs.filter((glyph) => glyph.x + glyph.w / 2 >= mid);
  if (left.length < 4 || right.length < 4) return [glyphs];
  const leftEdge = Math.max(...left.map((glyph) => glyph.x + glyph.w));
  const rightEdge = Math.min(...right.map((glyph) => glyph.x));
  if (rightEdge - leftEdge < 28) return [glyphs];
  return [left, right];
}

function linesFrom(glyphs) {
  const rows = [];
  const ordered = glyphs.slice().sort((a, b) => b.y - a.y || a.x - b.x);
  for (const glyph of ordered) {
    const row = rows.find((candidate) => Math.abs(candidate.y - glyph.y) <= Math.max(2, glyph.h * 0.6));
    if (row) {
      row.items.push(glyph);
      row.y = (row.y * (row.items.length - 1) + glyph.y) / row.items.length;
    } else {
      rows.push({ y: glyph.y, items: [glyph] });
    }
  }
  return rows
    .map((row) => {
      const pieces = row.items.slice().sort((a, b) => a.x - b.x);
      let line = "";
      let cursor = null;
      for (const piece of pieces) {
        const gap = cursor == null ? 0 : piece.x - cursor;
        if (line && gap > 1.5 && !line.endsWith(" ") && !piece.text.startsWith(" ")) line += gap > 18 ? "  " : " ";
        line += piece.text;
        cursor = piece.x + piece.w;
      }
      return line.replace(/[ \t]{2,}/g, " ").trim();
    })
    .filter(Boolean)
    .join("\n");
}

function tidy(text) {
  return text
    .replace(/\u0000/g, "")
    .replace(/ﬁ/g, "fi")
    .replace(/ﬂ/g, "fl")
    .replace(/([A-Za-z])-\n([a-z])/g, "$1$2")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

async function renderPage(page) {
  const viewport = page.getViewport({ scale: 2 });
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(viewport.width);
  canvas.height = Math.ceil(viewport.height);
  const canvasContext = canvas.getContext("2d");
  await page.render({ canvasContext, viewport }).promise;
  return canvas;
}
