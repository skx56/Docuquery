import test from "node:test";
import assert from "node:assert/strict";
import { search, passages, rank, evidence } from "../docs/assets/search.js";

const plan = {
  source: "trip.md",
  page: 4,
  text: "# Itinerary\nBoard the ferry at sunset.",
};
const ticket = {
  source: "receipt.pdf",
  page: 2,
  text: "Payment tracking code ABC-134",
};
const pages = [plan, ticket];

test("preserve title, page and filename for custom files", () => {
  assert.deepEqual(search(pages, "What is the itinerary?"), [plan]);
  assert.deepEqual(search(pages, "tracking code"), [ticket]);
});
test("one specific matching term is enough for a long question", () => {
  assert.deepEqual(
    search(
      pages,
      "Could someone help locate my ferry departure details please?",
    ),
    [plan],
  );
});
test("no match when source is absent or unrelated", () => {
  assert.deepEqual(search([plan], "tracking code"), []);
  assert.deepEqual(search(pages, "Who is the CEO?"), []);
});
test("semantic evidence can rank without shared keywords", () => {
  assert.equal(rank(pages, "When should we sail?", [0.6, 0.1])[0].doc, plan);
});
test("overview covers multiple files without matching the word summary", () => {
  assert.deepEqual(search(pages, "Summarize this document"), pages);
});
test("long unbroken text retains trailing content and page number", () => {
  const doc = { ...ticket, text: "X".repeat(1200) + " lastword" };
  assert.equal(passages([doc]).length, 3);
  assert.equal(search([doc], "lastword")[0].page, 2);
});

test("preserve the original claim around the predicted answer", () => {
  assert.deepEqual(
    evidence("Welcome. Sana leads the team. Work starts tomorrow.", "Sana"),
    ["", "Sana", " leads the team."],
  );
});
