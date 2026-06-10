"""Empirical tuning of chunk size, overlap and top-k.

Retrieval quality is what caps a RAG system's answers: if the right passage
isn't retrieved, no prompt can save the generation step. This script isolates
and measures *retrieval only* (no LLM, no API keys) so the chunking and
retrieval parameters can be chosen from data rather than by feel.

Metrics, over a hand-labeled question -> gold-substring set on the sample
report:
  - recall@k : fraction of questions whose gold fact appears in the top-k chunks
  - MRR      : mean reciprocal rank of the first chunk containing the gold fact
               (sensitive to ordering and chunk boundaries)

Run:
    python scripts/eval_retrieval.py
Results (on the committed sample PDF) are written up in docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/eval_retrieval.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragchat.config import Config
from ragchat.embeddings import build_embeddings
from ragchat.ingest import build_vectorstore, load_pdf, split_documents

PDF = Path(__file__).resolve().parents[1] / "sample_docs" / "acme_annual_report_2024.pdf"
# Russian document for the embedding-model comparison (scripts/make_sample_pdf_ru.py).
PDF_RU = PDF.with_name("ml_projects_review_ru.pdf")

# (question, gold substring that must appear in a retrieved chunk)
QA_SET: list[tuple[str, str]] = [
    ("What was total revenue in 2024?", "84.6 million"),
    ("What was revenue in 2023?", "68.8 million"),
    ("Who is the chief executive officer?", "Jane Doe"),
    ("Who is the chief technology officer?", "Miguel Santos"),
    ("Who is the chief financial officer?", "Priya Nair"),
    ("How many people were employed at the end of 2024?", "512"),
    ("What is the AR-7 battery life?", "11 hours"),
    ("What is the maximum payload of the AR-7?", "45 kilograms"),
    ("What share of revenue came from Germany?", "46 percent"),
    ("How much was spent on research and development?", "14.1 million"),
    ("When was the company founded?", "2011"),
    ("How much recurring revenue did AcmeOS generate?", "22 million"),
    ("What is the carbon neutral target year?", "2028"),
    ("What is the net revenue retention for AcmeOS?", "118 percent"),
    ("What revenue is expected in 2025?", "100 and 108 million"),
    ("Who chairs the supervisory board?", "Anke Vogel"),
]

# Russian questions over the Russian document.
QA_SET_RU: list[tuple[str, str]] = [
    ("Сколько ML-проектов завершила команда и какие?", "три ML-проекта"),
    ("Какой ROC-AUC у модели оттока?", "0,84"),
    ("Какая модель лучше всего прогнозировала продажи?", "MAPE 11"),
    ("Кто руководил проектом прогнозирования продаж?", "Ольга Смирнова"),
    ("Как устроен чат-бот по документам?", "FAISS"),
    ("Какие признаки важнее всего для оттока?", "тип контракта"),
    ("Как откалибровать вероятности?", "изотоническую"),
    ("Какая доля клиентов уходит?", "27 процентов"),
    ("Как проверяют качество прогноза временного ряда?", "скользящим окном"),
    ("Сколько стоили проекты?", "3,2 миллиона"),
]

# German questions over the English report (cross-lingual).
QA_SET_DE: list[tuple[str, str]] = [
    ("Wie hoch war der Gesamtumsatz 2024?", "84.6 million"),
    ("Wer ist der Geschäftsführer (CEO)?", "Jane Doe"),
    ("Wie viele Mitarbeiter gab es Ende 2024?", "512"),
    ("Wie lange hält der Akku des AR-7?", "11 hours"),
    ("Welcher Anteil des Umsatzes kam aus Deutschland?", "46 percent"),
    ("Wann wurde das Unternehmen gegründet?", "2011"),
]

EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
]


def _rank_of_hit(retriever, question: str, gold: str) -> int | None:
    """1-indexed rank of the first retrieved chunk containing ``gold``."""
    docs = retriever.invoke(question)
    for i, d in enumerate(docs, start=1):
        if gold.lower() in d.page_content.lower():
            return i
    return None


def evaluate(
    embeddings,
    chunk_size: int,
    chunk_overlap: int,
    k: int,
    pdf: Path = PDF,
    qa_set: list[tuple[str, str]] = QA_SET,
) -> tuple[float, float, int]:
    """Return (recall@k, MRR, n_chunks) for one configuration."""
    pages = load_pdf(pdf)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    store = build_vectorstore(chunks, embeddings)
    retriever = store.as_retriever(search_kwargs={"k": k})

    hits = 0
    rr_sum = 0.0
    for question, gold in qa_set:
        rank = _rank_of_hit(retriever, question, gold)
        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank
    n = len(qa_set)
    return hits / n, rr_sum / n, len(chunks)


def _table(header: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(header) + " |"
    sep = "| " + " | ".join("---" for _ in header) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join([line, sep, body])


def main() -> None:
    # HuggingFace embeddings, loaded once and reused across all configs.
    embeddings = build_embeddings(Config(embedding_backend="huggingface"))

    print(f"Corpus: {PDF.name} | {len(QA_SET)} labeled questions\n")

    # Experiment 1 - chunk size (overlap = 15% of size, k = 4)
    print("### Experiment 1 - chunk size (overlap 15%, k=4)\n")
    rows = []
    for cs in (300, 500, 800, 1000, 1500):
        recall, mrr, n = evaluate(embeddings, cs, int(cs * 0.15), k=4)
        rows.append([str(cs), str(n), f"{recall:.2f}", f"{mrr:.2f}"])
    print(_table(["chunk_size", "n_chunks", "recall@4", "MRR"], rows), "\n")

    # Experiment 2 - overlap (chunk size = 1000, k = 4)
    print("### Experiment 2 - overlap (chunk_size=1000, k=4)\n")
    rows = []
    for ov in (0, 50, 150, 300):
        recall, mrr, n = evaluate(embeddings, 1000, ov, k=4)
        rows.append([str(ov), str(n), f"{recall:.2f}", f"{mrr:.2f}"])
    print(_table(["overlap", "n_chunks", "recall@4", "MRR"], rows), "\n")

    # Experiment 3 - top-k (chunk size = 1000, overlap = 150)
    print("### Experiment 3 - top-k (chunk_size=1000, overlap=150)\n")
    rows = []
    for k in (1, 2, 4, 6, 8):
        recall, mrr, n = evaluate(embeddings, 1000, 150, k=k)
        rows.append([str(k), f"{recall:.2f}", f"{mrr:.2f}"])
    print(_table(["k", "recall@k", "MRR"], rows), "\n")

    # Experiment 4 - embedding model, across languages (defaults: 1000/150/4)
    print("### Experiment 4 - embedding model (chunk_size=1000, overlap=150, k=4)\n")
    rows = []
    for model in EMBEDDING_MODELS:
        emb = build_embeddings(Config(embedding_backend="huggingface", hf_embedding_model=model))
        row = [model.split("/")[-1]]
        for pdf, qa_set in ((PDF, QA_SET), (PDF_RU, QA_SET_RU), (PDF, QA_SET_DE)):
            recall, mrr, _ = evaluate(emb, 1000, 150, 4, pdf, qa_set)
            row.append(f"{recall:.2f} / {mrr:.2f}")
        rows.append(row)
    header = ["model", "EN -> EN", "RU -> RU", "DE -> EN"]
    print(_table(header, rows))
    print("(recall@4 / MRR; question language -> document language)\n")


if __name__ == "__main__":
    main()
