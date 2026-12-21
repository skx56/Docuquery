"""Small labeled retrieval smoke test. Run with python -m tools.benchmark."""

from time import perf_counter

import numpy as np

from app.config import encoder
from app.rerank import score_pairs

CASES = [
    (
        "Engraved items are excluded from the returns policy.",
        "Can I send back a personalized purchase?",
    ),
    (
        "Unopened orders can be returned within 30 days.",
        "How long do I have to send back a sealed package?",
    ),
    (
        "Payment reversals take five business days.",
        "When will the refund reach my account?",
    ),
    ("A replacement charger costs 17 euros.", "How much for another power adapter?"),
    (
        "E_CONN_REFUSED indicates a rejected connection. Check the firewall.",
        "Fix E_CONN_REFUSED",
    ),
    (
        "E_LINK_42 means the network cable is loose.",
        "Which error indicates a disconnected wire?",
    ),
    ("Priya leads the Nova team.", "Who manages Nova?"),
    ("The Nova launch is set for April 8.", "When will Nova ship?"),
    ("The gallery opens in Helsinki on July 19.", "Which city hosts the exhibition?"),
    ("Admission to the gallery is 35 euros.", "What do museum tickets cost?"),
    (
        "Travel receipts are compulsory above 25 dollars.",
        "When do I need proof of expenditure on trips?",
    ),
    (
        "Employees may work from home on Fridays.",
        "Which day can staff skip coming into the office?",
    ),
    (
        "The parental leave allowance is twelve weeks.",
        "How long can new parents stay home?",
    ),
    ("Power failures trigger the backup generator.", "What happens during a blackout?"),
    (
        "The primary database is replicated every ten minutes.",
        "How frequently are records copied to the secondary server?",
    ),
    ("The Orion engineering team reports to Ben.", "Who oversees the Orion engineers?"),
    ("Orion was founded by Sita in 2018.", "Who established Orion?"),
    (
        "A charging cable is included with the phone.",
        "Does the handset come with a cord?",
    ),
    ("Sign in with a one-time code sent by email.", "How do I authenticate?"),
    (
        "Reset forgotten passwords using the recovery page.",
        "I lost my password, where should I go?",
    ),
]


def report(name, ranks, start):
    print(
        name,
        "Recall@5",
        np.mean(np.array(ranks) <= 5),
        "MRR",
        round(float(np.mean(1 / np.array(ranks))), 3),
        "seconds",
        round(perf_counter() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    docs, queries = zip(*CASES)
    for name in ["all-minilm:latest", "qwen3-embedding:0.6b"]:
        model = encoder(name)
        start = perf_counter()
        matrix = np.array(model.embed_documents(list(docs)))
        scores = np.array([model.embed_query(q) for q in queries]) @ matrix.T
        order = np.argsort(-scores, axis=1)
        report(
            (name, matrix.shape[1]),
            [list(row).index(i) + 1 for i, row in enumerate(order)],
            start,
        )
    start = perf_counter()
    ranks = []
    for i, row in enumerate(order):
        logits = score_pairs(queries[i], [docs[j] for j in row])
        ranks.append(list(row[np.argsort(-np.array(logits))]).index(i) + 1)
    report("Qwen + BGE", ranks, start)
