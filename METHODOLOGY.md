# Methodology — AIwarded 2026

AIwarded asks AI models, not people, to choose the year's winners. The method is built so that every step can be checked: same inputs, same code, published outputs.

## 1. Scope

- **Period:** 1 January – 13 December 2026. Later events are out of scope.
- **Categories:** 39, in seven blocks: World, AI & Technology, Business, Media & Society, Science & Planet, Culture, Sport. See [`categories.yaml`](categories.yaml).
- "Most influential" and "most significant" mean impact on the year, not approval. Being named is not an endorsement.
- Negative categories (bad news, flops, overhyped) cover events, products and companies. Individuals are never nominated in a negative category.

## 2. The panel

See [`panel.yaml`](panel.yaml).

- One vendor, one model: each vendor's most capable generally available model on the freeze date.
- Judges are grouped by **region** (US, China, Europe, rest of world) and **tier** (frontier, regional). Every judge has one equal vote; region and tier are only used to show sub-results.
- Model ids are pinned at the freeze. Models reached through OpenRouter are checked with `aiwarded.py check`; a model that cannot return valid JSON is left out and listed as such.

## 3. Nominations

- Six nominating judges (three US, two Chinese, one European; see `nominator: true`) each propose up to 10 candidates per category with OpenRouter's web search, using [`prompts/nominate.md`](prompts/nominate.md).
- Each candidate needs a short summary and one to three public source URLs.
- Proposals from different models are merged when their names match (different version or sequel numbers never match, so GPT-6 and GPT-6.3 stay separate), or when two models cite the same source URL for that one candidate only and the names share a word (so differently worded descriptions of the same event are merged, but a round-up article cited for several candidates merges nothing). Proposals that describe the same thing in other words are joined by a published list, [`merges.yaml`](merges.yaml), written during review; it can only join names that models proposed. A candidate is kept if **at least two models** proposed it and it has at least one source. At most 10 nominees per category, ordered by how many models proposed them.
- **Review:** before the vote, Claude (Anthropic) checked the nominees: automatic comparison of names and numbers with the source pages, and web searches for the unclear cases. It corrected summaries and suggested removals, and the organiser approved the final list. Not every claim was confirmed: some sources could not be opened, and no person checked every nominee against its sources. Anthropic, its CEO and its models are among the nominees. Nobody adds nominees by hand. Dropped and declined proposals are published in each `data/nominees/*.json` file.

## 4. Voting

- Every judge receives the same system prompt ([`prompts/system.md`](prompts/system.md)) and voting prompt ([`prompts/vote.md`](prompts/vote.md)) with the category's nominees.
- The judge ranks its **top 5**, with a one- or two-sentence reason for each, as JSON matching [`schemas/ballot.schema.json`](schemas/ballot.schema.json). Only nominee ids from the list are accepted.
- **Three runs** per judge and category. The nominees are shuffled in a different, seeded order each run, so a model's preference for whatever comes first does not decide the result.
- Temperature is set to 0 and a seed is sent where the provider supports them. Some providers ignore one or both, which `aiwarded.py check` reports.
- A judge may decline a category. Declines are recorded and published; they are not errors. A judge that declines more runs than it answers counts as declined, and its remaining answers earn no points.
- An answer counts only if it was given to the final prompt, nominee list and model. If any of them changes, the judge votes again.
- Invalid answers are retried up to twice. A judge with no valid run in a category is reported and not counted there.

## 5. Counting

- **Borda count.** Within one run, rank 1 earns 5 points, rank 2 earns 4, down to 1 point for rank 5. A judge's points for a nominee are averaged over its valid runs. Category totals are the sum over judges.
- **Ties** are broken by first places, then by how many models proposed the nominee.
- **Sub-results** use the same count on a subset of judges: by region and by tier.
- **Disagreement** for a nominee is the standard deviation of the points it received from each judge.
- **Stability** for each judge and category: how often its top pick was the same across runs, and the average overlap of its top 5 between runs.
- **Self-preference:** when a nominee is tied to a judge's vendor (for example a vendor's own model or CEO), the points that judge gave are compared with the mean from all other judges. Affiliations are set during review and published.

## 6. Integrity

- The prompts, categories and nominee lists were the same for every counted ballot: each raw answer is published with the exact prompt it was given, and answers to any other prompt are not counted.
- The `v2026-final` tag marks the published version. It was set after the vote, not before it.
- One judge on the planned panel, Fugu Ultra v2 (Sakana AI), could not be reached from the region the vote was run from (HTTP 403). It gave no answers and was taken off the panel after the other judges had voted.
- The SHA-256 hash of all results and ballots (`aiwarded.py hash`, saved to `data/hash.json`) was published before the results, so the results cannot be changed afterwards without it showing.
- Every raw answer (prompt, response, provider generation id, token usage) is published in `data/raw/`.

## 7. Limitations

- Models can be wrong, outdated or biased, and they disagree. That is part of what AIwarded shows.
- Knowledge cutoffs differ between models. Voting happens on a common list of sourced nominees to reduce this, but a model may still know less about late-2026 events.
- Nominees come from six nominating models with web search, so a candidate that none of them found cannot win.
- Models are not fully deterministic; re-running the pipeline will give close but not identical ballots.
- The results are generated by AI models and are not the opinion of the AIwarded team.
