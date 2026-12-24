# ADR 0002 — The operations research subpackage is named `ops`, not `or`

- Status: accepted
- Date: 2026-12-24

## Context

The natural name for the operations research layer is `or`, and the first draft used
`causal_or.or`. Python reserves `or` as a keyword, so `from causal_or.or.lp import
solve_lp` is a syntax error; only `import causal_or.or` followed by attribute access
would work, and even that is fragile with tooling, static analysis and IDE autocomplete.

## Decision

Name the subpackage `causal_or.ops`. All documentation and docstrings refer to it as the
"operations research (ops) layer". No alias named `or` is provided because it cannot be
imported with normal dotted syntax.

## Consequences

- Clean imports everywhere: `from causal_or.ops import solve_lp`.
- A one-line note in the package docstring and release notes explains the naming so new
  contributors do not "fix" it.
- Users searching for an `or` subpackage will find `ops` in the README and CLI help.
