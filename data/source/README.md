# Source data

Copied unchanged from [faq-hallucination-eval](https://github.com/junaaaak/faq-hallucination-eval) at commit `0a3f5ab`:

- `fact_sheet.md`: the source of truth for every fact about the fictional Northbridge Institute of Technology.
- `questions.jsonl`: 120 graded questions (60 answerable with `required_facts`, 60 unanswerable).

The clean corpus in `data/docs/` expands each fact sheet section into handbook pages. Every fact sheet bullet
appears there word for word, and the text around the bullets adds no numbers, months or weekdays, so it can't
create a second answer to a question or answer one of the unanswerable ones (checked in `tests/test_corpus.py`).
