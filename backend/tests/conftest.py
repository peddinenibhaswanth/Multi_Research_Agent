import os

# Client construction in llm.py happens at module import time; construction
# itself makes no network calls, so dummy values are sufficient for unit tests.
os.environ.setdefault("GOOGLE_API_KEY", "test-construction-only")
os.environ.setdefault("GROQ_API_KEY", "test-construction-only")
