import argparse
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import pipeline


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_sentences(text):
    text = str(text or "").replace("\n", " ")
    pieces = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in pieces if len(p.strip()) > 5]


def best_sentence(step, sentences, embedder):
    step = str(step or "").strip()
    if not step or not sentences:
        return ""

    step_vec = embedder.encode([step], normalize_embeddings=True)
    sent_vecs = embedder.encode(sentences, normalize_embeddings=True)
    scores = np.matmul(step_vec, sent_vecs.T)[0]
    return sentences[int(np.argmax(scores))]


def classify_support(nli_pipe, premise, hypothesis):
    if not premise.strip() or not hypothesis.strip():
        return "unsupported"

    result = nli_pipe(
        {"text": premise, "text_pair": hypothesis},
        truncation=True,
    )

    # Some transformers versions return a dict, others return a list of dicts.
    if isinstance(result, list):
        result = result[0]

    label = result["label"].lower()

    if "entail" in label:
        return "supported"

    return "unsupported"


def evaluate_row(row, embedder, nli_pipe):
    if row.get("condition") == "no_context":
        row["step_labels"] = []
        row["step_evidence"] = []
        row["num_supported_steps"] = None
        row["num_unsupported_steps"] = None
        return row

    sentences = split_sentences(row.get("context", ""))
    steps = row.get("steps", [])

    labels = []
    evidence = []

    for step in steps:
        sent = best_sentence(step, sentences, embedder)
        label = classify_support(nli_pipe, sent, step)
        labels.append(label)
        evidence.append(sent)

    row["step_labels"] = labels
    row["step_evidence"] = evidence
    row["num_supported_steps"] = sum(x == "supported" for x in labels)
    row["num_unsupported_steps"] = sum(x == "unsupported" for x in labels)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--nli_model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--device", type=int, default=0, help="Use -1 for CPU.")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    embedder = SentenceTransformer(args.embedder)
    nli_pipe = pipeline(
        "text-classification",
        model=args.nli_model,
        tokenizer=args.nli_model,
        device=args.device,
    )

    evaluated = []
    for row in tqdm(rows, desc="support"):
        evaluated.append(evaluate_row(row, embedder, nli_pipe))

    write_jsonl(evaluated, args.out)


if __name__ == "__main__":
    main()
