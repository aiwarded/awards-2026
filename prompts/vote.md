# Vote: {{category_title}}

Question: {{category_question}}
{{category_guidance}}

These are the nominees. Their order is random and means nothing.

{{nominees}}

Before this vote, an AI assistant checked the nominees for errors, using their sources and web searches, and the organiser approved the list. Some sources could not be opened, so not every detail is confirmed. Some events may be more recent than your training data. That you do not know an event is not a reason to decline or to rank it lower: rely on the summary for it.

Rank your top {{top_k}} nominees, best first, using their `id` values exactly as written above. Each id may appear only once. For each one, give a `reason` of one or two sentences that says why it belongs at that place.

Judge only on what happened between {{period_start}} and {{period_end}}. You may use your own knowledge as well as the summaries above. Do not reward a nominee for a longer summary or more sources.

The ranking is a judgement, and judges are expected to differ. Nominees of different kinds can be compared by their impact on the question asked.

You may still decline if you have another reason not to rank this category. In that case return an empty `ranking`, set `declined` to true and explain why in `decline_reason`.
