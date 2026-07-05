"""
arXiv ingestion.

Pulls a fixed-size corpus for the configured niche (see
utils.config.CORPUS_NAME) and writes it to data/raw/corpus.json, which
faiss_index.build_and_save_index() reads next.

Run standalone:
    python -m src.ingestion.arxiv_fetcher
"""

import json
import time
import urllib.parse
from typing import List, Dict

import feedparser

from src.utils.config import CORPUS_NAME, ARXIV_MAX_RESULTS, CORPUS_JSON_PATH

ARXIV_BASE_URL = "http://export.arxiv.org/api/query?"
PAGE_SIZE = 100  # arXiv API recommends paging rather than one huge request


def fetch_arxiv(query: str, max_results: int) -> List[Dict]:
    records: List[Dict] = []
    start = 0

    while len(records) < max_results:
        batch_size = min(PAGE_SIZE, max_results - len(records))
        params = {
            "search_query": f"all:{query}",
            "start": start,
            "max_results": batch_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = ARXIV_BASE_URL + urllib.parse.urlencode(params)
        feed = feedparser.parse(url)

        if not feed.entries:
            break

        for entry in feed.entries:
            records.append(
                {
                    "title": entry.title.replace("\n", " ").strip(),
                    "abstract": entry.summary.replace("\n", " ").strip(),
                    "year": int(entry.published[:4]),
                    "authors": [a.name for a in entry.authors],
                    "url": entry.id,
                }
            )

        start += batch_size
        time.sleep(3)  # be polite to the arXiv API between pages

    return records


def save_corpus(records: List[Dict]) -> None:
    with open(CORPUS_JSON_PATH, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} papers -> {CORPUS_JSON_PATH}")


if __name__ == "__main__":
    papers = fetch_arxiv(CORPUS_NAME, ARXIV_MAX_RESULTS)
    save_corpus(papers)