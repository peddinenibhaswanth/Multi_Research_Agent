"""Selection tests — dedupe, domain diversity, determinism."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.search import normalize_url, select_urls


def make_result(url, rank=0, query="q"):
    return {"title": "t", "url": url, "snippet": "s", "query": query, "rank": rank}


def test_normalize_strips_tracking_params():
    a = normalize_url("https://Example.com/Page?utm_source=x&id=42#frag")
    b = normalize_url("https://example.com/Page?id=42")
    assert a == b


def test_dedupe_same_page_different_tracking():
    results = [
        make_result("https://a.com/x?utm_campaign=1", rank=0),
        make_result("https://a.com/x", rank=1),
    ]
    selected = select_urls(results, max_urls=5)
    assert len(selected) == 1


def test_domain_diversity_round_robin():
    # 3 pages from one dominant domain + 1 each from two others
    results = [
        make_result("https://big.com/1", rank=0),
        make_result("https://big.com/2", rank=1),
        make_result("https://big.com/3", rank=2),
        make_result("https://small-a.com/p", rank=3),
        make_result("https://small-b.com/p", rank=4),
    ]
    selected = select_urls(results, max_urls=3)
    domains = {u.split("/")[2] for u in selected}
    # round-robin must not pick all three big.com pages
    assert len(domains) == 3


def test_selection_deterministic():
    results = [
        make_result("https://c.com/1", rank=0),
        make_result("https://a.com/1", rank=1),
        make_result("https://b.com/1", rank=2),
    ]
    assert select_urls(results, 3) == select_urls(results, 3)


def test_max_urls_respected():
    results = [make_result(f"https://d{i}.com/p", rank=i) for i in range(10)]
    assert len(select_urls(results, max_urls=4)) == 4
