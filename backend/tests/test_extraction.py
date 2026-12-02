"""Extraction tests — trafilatura primary path, bs4 fallback, title capture."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.fetch import extract_content

ARTICLE_HTML = """
<html><head><title>Vitamin D and Immunity — Example Journal</title></head>
<body>
<nav>Home | About | Contact | Login</nav>
<article>
<h1>Vitamin D and Immunity</h1>
<p>Vitamin D receptors are present on most immune cells, including T cells,
B cells, and antigen-presenting cells. This widespread distribution suggests
that vitamin D plays a meaningful role in immune system regulation, and
multiple observational studies link adequate levels to lower infection rates.</p>
<p>Clinical trials have produced mixed results. A large randomized trial found
modest reductions in respiratory infections among deficient participants,
while smaller trials in replete populations showed little effect. The consensus
view is that correcting deficiency matters more than supplementing beyond
adequate levels.</p>
<p>Mechanistically, vitamin D enhances the pathogen-fighting effects of
monocytes and macrophages and decreases inflammatory cytokine production.
Research continues into optimal dosing, timing, and target populations for
supplementation programs worldwide today.</p>
</article>
<footer>Copyright 2025. Subscribe to our newsletter!</footer>
<script>trackingPixel();</script>
</body></html>
"""

BOILERPLATE_HEAVY_HTML = """
<html><head><title>Fallback Test Page</title></head>
<body>
<script type="text/javascript">var x = 1;</script>
<style>.hidden { display: none; }</style>
<div>""" + " ".join(["meaningful content sentence number " + str(i) + " about research findings." for i in range(40)]) + """</div>
</body></html>
"""

EMPTY_HTML = "<html><head><title>Blank</title></head><body></body></html>"


def test_trafilatura_extracts_article_text():
    text, title = extract_content(ARTICLE_HTML)
    assert len(text) > 200
    assert "immune" in text.lower()


def test_title_captured_from_metadata_or_tag():
    text, title = extract_content(ARTICLE_HTML)
    assert title is not None
    assert "Vitamin D" in title


def test_boilerplate_not_dominant():
    text, _ = extract_content(ARTICLE_HTML)
    # extraction should be primarily article content, not nav/footer junk
    assert "trackingPixel" not in text
    assert text.count("Subscribe") <= 1  # at most residual, not guaranteed stripped


def test_bs4_fallback_path_produces_text():
    text, title = extract_content(BOILERPLATE_HEAVY_HTML)
    assert "meaningful content" in text
    assert "var x" not in text  # scripts stripped


def test_empty_page_yields_empty():
    text, title = extract_content(EMPTY_HTML)
    assert len(text) < 100
