"""Measure document retrieval against a JSONL set of labeled questions."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def read_dataset(path: Path) -> list[dict]:
    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = json.loads(line)
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Line {line_number}: question must be a non-empty string.")
        expected = item.get("expected_document_ids")
        if not isinstance(expected, list) or not expected:
            raise ValueError(
                f"Line {line_number}: expected_document_ids must contain one or more document IDs."
            )
        examples.append(item)
    if not examples:
        raise ValueError("The dataset contains no labeled examples.")
    return examples


def search(api_url: str, question: str, top_k: int) -> list[dict]:
    query = urlencode({"q": question, "top_k": top_k})
    request = Request(f"{api_url.rstrip('/')}/search?{query}", headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))["results"]
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach API: {exc.reason}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Labeled questions in JSONL format")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    examples = read_dataset(args.dataset)
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    details = []
    for example in examples:
        results = search(args.api_url, example["question"], args.top_k)
        expected = set(example["expected_document_ids"])
        ranked_ids = [str(result["document_id"]) for result in results]
        found = expected.intersection(ranked_ids)
        recalls.append(len(found) / len(expected))
        reciprocal_ranks.append(
            next((1 / (rank + 1) for rank, doc_id in enumerate(ranked_ids) if doc_id in expected), 0.0)
        )
        details.append(
            {
                "question": example["question"],
                "expected_document_ids": sorted(expected),
                "retrieved_document_ids": ranked_ids,
                f"recall@{args.top_k}": recalls[-1],
            }
        )

    print(
        json.dumps(
            {
                "examples": len(examples),
                f"mean_recall@{args.top_k}": round(sum(recalls) / len(recalls), 4),
                "mean_reciprocal_rank": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
                "results": details,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

