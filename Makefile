.PHONY: install chat ui audit fetch lint test docs serve-docs clean \
        interview assess maintain validate update-index import-guide \
        import-qa crosslink

interview:
	cd agent && python cli.py interview --topic $(TOPIC)

assess:
	cd agent && python cli.py assess

maintain:
	cd agent && python cli.py maintain --no-pr

validate:
	python3 scripts/validate_wiki.py

update-index:
	python3 scripts/update_index_stats.py

import-guide:
	python3 scripts/import_guide.py raw/guide/ai-engineering-interview-revision-guide.md
	@if [ -f scripts/crosslink.py ] && [ -f scripts/crosslink_map.yaml ]; then \
		python3 scripts/crosslink.py; \
	fi

import-qa:
	python3 scripts/import_question_bank.py raw/guide/ai-engineering-interview-revision-guide.md

crosslink:
	python3 scripts/crosslink.py

install:
	cd agent && pip install -r requirements.txt

chat:
	cd agent && python cli.py

ui:
	cd agent && streamlit run app.py

fetch:
	cd agent && python fetch_sources.py

audit:
	cd agent && python -c "from wiki_tool import audit_wiki; print(audit_wiki())"

lint:
	ruff check agent/ scripts/ tests/
	python3 -m compileall -q agent/ scripts/

test:
	pytest tests/ -v

docs:
	python3 scripts/wikilinks_to_md.py --dry-run

serve-docs:
	python3 scripts/wikilinks_to_md.py --no-backup
	mkdocs serve

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -name "*.md.bak" -delete
