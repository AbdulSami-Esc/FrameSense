
from pathlib import Path

import pytest

from framesense.auditor import ConsistencyAuditor
from framesense.ingest import DataIngestor
from framesense.scoring import ClipScorer
from framesense.text_prep import TextPreprocessor

ROOT = Path(__file__).resolve().parents[1]
ARTICLES = ROOT / "data" / "articles"
IMAGES = ROOT / "data" / "samples"
NEEDED = ["Flood.jpg", "Biryani.jpg", "Cricket.jpg", "D1.jpg", "D2.jpg", "D3.jpg"]

CASES = [
    ("flood_test.txt", "Flood.jpg"),
    ("cricket_test.txt", "Cricket.jpg"),
    ("biryani_test.txt", "Biryani.jpg"),
    ("earthquake_test.txt", "D1.jpg"),
    ("baseball_test.txt", "D2.jpg"),
]


# loads CLIP once and shares it between all the tests
@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    if not all((IMAGES / name).exists() for name in NEEDED):
        pytest.skip("sample images are missing from data/samples")
    scorer = ClipScorer()
    pre = TextPreprocessor(scorer.processor.tokenizer)
    auditor = ConsistencyAuditor(scorer, cache_dir=tmp_path_factory.mktemp("cache"))
    return pre, auditor


def run_article(tools, filename):
    path = ARTICLES / filename
    if not path.exists():
        pytest.skip(f"{filename} is missing")
    pre, auditor = tools
    data = DataIngestor().load(path, IMAGES)
    query = pre.prepare(data.article, "headline_lead")[0]
    return query, auditor.rank(query, data.images)


@pytest.mark.parametrize("filename, expected", CASES)
def test_expected_image_ranks_first(tools, filename, expected):
    query, result = run_article(tools, filename)
    scores = ", ".join(f"{r.filename}={r.score:.3f}" for r in result.ranked)
    assert result.ranked[0].filename == expected, scores


# documents a limitation: a detail at the end of an article never reaches CLIP
def test_buried_detail_is_not_sent_to_clip(tools):
    query, _ = run_article(tools, "buried_detail_test.txt")
    assert "floodwater" not in query.lower()