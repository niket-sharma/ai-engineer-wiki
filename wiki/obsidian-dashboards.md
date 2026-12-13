# Obsidian Dataview Dashboards

> **Note:** These dashboards render only inside [Obsidian](https://obsidian.md/) with the **Dataview** plugin enabled. This page is excluded from the MkDocs web build.

## Stubs to fill

```dataview
TABLE relevance, last_updated
FROM "wiki/concepts"
WHERE status = "stub"
SORT relevance DESC
```

## High-priority pages not updated recently

```dataview
TABLE last_updated
FROM "wiki"
WHERE relevance = "high" AND last_updated < date(today) - dur(30 days)
SORT last_updated ASC
```
