"""Find generated descriptions that copy or nearly copy a benchmark or held-out description."""

import re
import unicodedata
from collections import Counter, defaultdict

import duckdb

from src.eval.sources import load_sources

NGRAM_SIZE = 5
MIN_JACCARD = 0.8


def description_words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def ngrams(words: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {words[i : i + NGRAM_SIZE] for i in range(len(words) - NGRAM_SIZE + 1)}


class DescriptionIndex:
    """Index normalized exact text and high-overlap word n-grams."""

    def __init__(self) -> None:
        self.exact: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.sizes: list[tuple[str, int]] = []
        self.postings: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self.word_sets: list[tuple[str, frozenset[str]]] = []

    def add(self, text: str, source: str) -> None:
        words = description_words(text)
        if not words:
            raise ValueError(f"empty description in {source}")
        self.exact[words].add(source)
        grams = ngrams(words)
        row_id = len(self.sizes)
        self.sizes.append((source, len(grams)))
        self.word_sets.append((source, frozenset(words)))
        for gram in grams:
            self.postings[gram].append(row_id)

    def find_word_overlap(self, text: str, min_jaccard: float = 0.45) -> set[str]:
        """Sources whose unique-word Jaccard similarity with `text` meets or exceeds `min_jaccard`."""
        words = frozenset(description_words(text))
        if not words:
            return set()
        matches: set[str] = set()
        for source, other in self.word_sets:
            inter = len(words & other)
            if inter and inter / (len(words) + len(other) - inter) >= min_jaccard:
                matches.add(source)
        return matches

    def find(self, text: str) -> set[str]:
        words = description_words(text)
        matches = set(self.exact.get(words, ()))
        grams = ngrams(words)
        shared = Counter(row_id for gram in grams for row_id in self.postings.get(gram, ()))
        for row_id, intersection in shared.items():
            source, size = self.sizes[row_id]
            if intersection / (len(grams) + size - intersection) >= MIN_JACCARD:
                matches.add(source)
        return matches

    def largest_containment(self, text: str) -> tuple[float, str | None]:
        """The largest share of one indexed row's n-grams found in `text`, and that row's source."""
        hits = Counter(row_id for gram in ngrams(description_words(text)) for row_id in self.postings.get(gram, ()))
        shares = ((n / self.sizes[row_id][1], self.sizes[row_id][0]) for row_id, n in hits.items())
        return max(shares, default=(0.0, None))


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
