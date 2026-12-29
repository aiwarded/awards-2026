# Nominations: {{category_title}}

Question: {{category_question}}

Nominee type: {{nominee_type}}
{{category_guidance}}

Propose up to {{max_per_model}} candidates for this category. Aim for the full {{max_per_model}} when that many strong candidates exist; a shorter list is better than a weak or unsourced one.

How to choose:
- Consider the whole period, from {{period_start}} to {{period_end}}, not only the most recent months.
- Consider the whole world, not only one country, language or industry.
- Make your own judgement. Another outlet's award, ranking or "best of {{year}}" list can support a candidate, but do not simply copy one, and do not build your list from a single article.
- Every candidate must fit the nominee type above. For example, do not propose a company where a person is asked for.
- Propose each candidate once, and make each one a single, specific thing. Do not list several versions of the same product or several names for the same event: choose the one that mattered most.
- Prefer candidates with broad, verifiable impact over niche ones.

For each candidate give:
- `name`: the common name, as a newspaper would write it, without extra description or the maker's name in brackets
- `summary`: one or two neutral sentences on what this candidate did or what happened in {{year}}. Write about the candidate itself, and include only facts that your sources state. Plain text: no links, site names or Markdown.
- `date`: the main date in {{year}} (YYYY-MM-DD, or YYYY-MM if the day is unclear), or null
- `sources`: one to three public URLs that confirm the summary, as plain URLs. Prefer original reporting and official pages over round-ups and blogs. Use the web search results; do not guess URLs.

Only include candidates whose main relevance falls between {{period_start}} and {{period_end}}. Order them from strongest to weakest.

If you decline this category, return an empty `candidates` list, set `declined` to true and explain why in `decline_reason`.
