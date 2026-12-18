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

## Validate and repair simulation persistence (Issue #3)

> Review the cognition integration against Issue #3. Restore cognition and
> its saved configuration on CLI resume, including when the user omits
> `--cognition`. Give explicit cognition options precedence over saved
> settings and keep legacy state files usable with cognition off or opt-in.
> Keep atomic replacement of `state.json` and clean up its temporary file on
> write or replacement failure. Verify resume with the real CLI and simulate a
> replacement failure in both modes. Keep the existing state file readable
> and verify that a subsequent write succeeds. The event log and state file
> remain independently written. Report the acceptance result on the issue.
