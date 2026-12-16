# Nominations: {{category_title}}

Question: {{category_question}}

Nominee type: {{nominee_type}}
{{category_guidance}}

Propose up to {{max_per_model}} candidates for this category.

For each candidate give:
- `name`: the common name, as a newspaper would write it
- `summary`: one or two neutral sentences on what the candidate did or what happened in {{year}}
- `date`: the main date in {{year}} (YYYY-MM-DD, or YYYY-MM if the day is unclear), or null
- `sources`: one to three public URLs that confirm it (news reports, official pages). Use the web search results; do not guess URLs.

Only include candidates whose main relevance falls between {{period_start}} and {{period_end}}. Prefer candidates with broad, verifiable impact over niche ones. Order them from strongest to weakest.

If you decline this category, return an empty `candidates` list, set `declined` to true and explain why in `decline_reason`.
