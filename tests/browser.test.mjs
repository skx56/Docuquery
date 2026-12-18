import test from "node:test";
import assert from "node:assert/strict";
import { search } from "../docs/assets/search.js";
import { samples } from "../docs/assets/samples.js";
for (const [i, phrase] of ["24 days", "$220", "$600"].entries()) {
  test(samples[i].question, () => {
    const docs = search(samples, samples[i].question);
    assert.ok(docs[0].text.includes(phrase));
    assert.equal(docs[0].source, samples[i].source);
  });
}
test("missing source and unrelated question", () => {
  assert.deepEqual(
    search(
      samples.filter((_, i) => i !== 1),
      samples[1].question,
    ),
    [],
  );
  assert.deepEqual(search(samples, "Who is the CEO?"), []);
});
test("preserve page and filename for custom input", () => {
  const doc = {
    source: "ticket.txt",
    page: 4,
    text: "Payment tracking code ABC-134",
  };
  assert.deepEqual(search([doc], "tracking code"), [doc]);
});
