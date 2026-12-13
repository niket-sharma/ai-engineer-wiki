# Contributing to AI Engineer Wiki

Thank you for helping improve the revision guide, concept pages, and interview agent!

## Quick Guidelines

1. **Never modify existing files in `raw/`.** You may add new raw source files there, and compile them into `wiki/`.
2. **Edit the right source for the revision guide:**
   - Do not hand-edit generated files in `wiki/guide/` or imported files in `wiki/qa/`.
   - Update `raw/guide/ai-engineering-interview-revision-guide.md` (if updating the guide) and re-run `make import-guide && make import-qa`.
3. **Concept-page frontmatter schema** (validated by `scripts/validate_wiki.py`):

   ```yaml
   ---
   title: "Concept Name"
   aliases: ["Alias 1"]
   tags: [topic, subtopic]
   related: ["[[other-page]]"]
   sources: ["raw/..."]
   relevance: high   # high | medium | low
   last_updated: YYYY-MM-DD
   status: current   # current | outdated | stub
   ---
   ```

4. **Concept-page house style** (in section order):
   `TL;DR · Intuition · Technical Detail · Variants & Extensions · Tradeoffs · Practical Applications · Connections · Sources`.
5. **Cross-references:** Use `[[slug]]` or `[[slug#anchor]]`. Only link to existing pages.
6. **Log non-trivial wiki edits:** Append an entry to `wiki/log.md`.

## Before Opening a PR

Run the full offline verification suite:

```bash
make lint && make test && make validate && make audit
```
