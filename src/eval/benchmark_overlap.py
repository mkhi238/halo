"""Find generated descriptions that copy or nearly copy a benchmark or held-out description."""

import re
import unicodedata
from collections import Counter, defaultdict

import duckdb

from src.eval.sources import load_sources

NGRAM_SIZE = 5
MIN_JACCARD = 0.8


def _description_words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _ngrams(words: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {words[i : i + NGRAM_SIZE] for i in range(len(words) - NGRAM_SIZE + 1)}


class DescriptionIndex:
    """Index normalized exact text and high-overlap word n-grams."""

    def __init__(self) -> None:
        self.exact: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.sizes: list[tuple[str, int]] = []
        self.postings: dict[tuple[str, ...], list[int]] = defaultdict(list)

    def add(self, text: str, source: str) -> None:
        words = _description_words(text)
        if not words:
            raise ValueError(f"empty description in {source}")
        self.exact[words].add(source)
        grams = _ngrams(words)
        row_id = len(self.sizes)
        self.sizes.append((source, len(grams)))
        for gram in grams:
            self.postings[gram].append(row_id)

    def find(self, text: str) -> set[str]:
        words = _description_words(text)
        matches = set(self.exact.get(words, ()))
        grams = _ngrams(words)
        shared = Counter(row_id for gram in grams for row_id in self.postings.get(gram, ()))
        for row_id, intersection in shared.items():
            source, size = self.sizes[row_id]
            if intersection / (len(grams) + size - intersection) >= MIN_JACCARD:
                matches.add(source)
        return matches


def benchmark_index(con: duckdb.DuckDBPyConnection) -> tuple[DescriptionIndex, dict[str, int]]:
    expected = {name: source["rows"] for name, source in load_sources("eval").items()}
    tables = sorted(
        table
        for (table,) in con.execute("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'eval'").fetchall()
    )
    missing = expected.keys() - set(tables)
    if not expected or missing:
        raise ValueError(f"benchmark audit requires all pinned eval tables; missing {sorted(missing)}")

    counts = {}
    index = DescriptionIndex()
    for table in tables:
        identifier = '"' + table.replace('"', '""') + '"'
        descriptions = con.execute(f"SELECT description FROM eval.{identifier}").fetchall()
        size = len(descriptions)
        if not size or (table in expected and size != expected[table]):
            raise ValueError(f"benchmark audit found {size} rows in eval.{table}, expected {expected.get(table)}")
        counts[table] = size
        for (description,) in descriptions:
            index.add(description, table)
    return index, counts
