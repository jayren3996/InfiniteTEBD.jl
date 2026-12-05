# Truncation note

In one line: the gate-evolution controller picks the smallest bond dimension
whose discarded weight falls below `truncerr`, then clamps the result to
`[mindim, maxdim]`.

## Gate-evolution semantics

`applygate!` and both `evolve!` methods share the same truncation interface:

- `maxdim` — hard cap on the kept bond dimension.
- `mindim` — minimum kept bond dimension.
- `truncerr` — target discarded weight per updated bond.
- `svd_min` — absolute floor on retained singular values.
- `return_stats` — return per-bond and per-gate diagnostics alongside the
  mutated state.

Given the post-gate singular values `s`, the controller proceeds as follows.

1. normalize `p = abs2.(s) / sum(abs2.(s))`,
2. define `w_disc(χ) = sum(p[χ+1:end])`,
3. choose the smallest `χ` with `w_disc(χ) <= truncerr`,
4. clamp `χ` to `[mindim, maxdim]`.

When `truncerr` cannot be reached within `maxdim`, the update keeps `maxdim`
and flags the bond as saturated in the returned statistics.

## Typical settings

A conservative default for moderate Trotter steps is
`truncerr=1e-10, maxdim=64`. Tighten `truncerr` (for example `1e-12`) when
running long imaginary-time cooling or when an observable depends on
small singular values; loosen it (toward `1e-8`) when the simulation is
saturating `maxdim` and you accept a controlled loss of accuracy in exchange
for a smaller bond dimension. `mindim` mainly matters during the early steps
of a quench, where it prevents the bond from collapsing before correlations
build up. Leave `svd_min` near machine epsilon unless the singular spectrum
has a clear numerical noise floor that should be cut.

Passing `return_stats=true` gives back per-bond `discarded_weight` and
`chi_keep`, the per-gate `max_discarded_weight` and `num_saturated`, and the
run-level aggregates `mean_discarded_weight` and `max_kept_dim`. These are
the right quantities to log when verifying that a chosen `(truncerr, maxdim)`
pair is actually doing what you expect: persistent saturation means `maxdim`
is too small for the requested accuracy, while a `max_discarded_weight`
several orders of magnitude below `truncerr` means you can shrink `maxdim`
without harm.

## `truncerr` versus `cutoff`

Gate-evolution truncation and canonicalization use distinct thresholds, and
this is the most common source of confusion. `truncerr` is the discarded
weight target during `applygate!` and `evolve!`.
The `cutoff` keyword used by `canonical!` and the ScarFinder projection
helpers is an absolute floor on retained singular values during
canonicalization and fixed-dimension compression. Setting one does not affect
the other; both are typically active during a full evolution.

## Migrating older scripts

The Rényi-rank strategy (`chi_policy=:adaptive`) and its `q` and `alpha`
evolution keywords were removed. Use `truncerr` with `mindim` and `maxdim`
to choose the rank from the discarded weight. Existing calls with
`chi_policy=:fixed` keep working.
