# Implementation prompts

## Validate and repair the cognitive engine (Issue #2)

> Review the cognition feature against Issue #2 and reproduce any acceptance
> gaps. Reject non-finite reflection thresholds and non-finite or negative
> retrieval weights. Read extraversion from the shipped OCEAN profile and use
> recent reflections when generating a fallback schedule. Decompose planned
> activities into ordered steps for both the LLM and offline paths. Include
> the active activity's steps in the conversation context and keep old saved
> plans readable. Exercise the shipped datasets, invalid configuration, plan
> round trips, and dynamic adjustments with offline unittest coverage. Report
> the acceptance result on the issue.
