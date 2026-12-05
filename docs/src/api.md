# API Reference

Browse the generated signatures and keyword defaults by topic.

- [States and measurements](api-states.md) covers iMPS construction,
  canonical form, transfer operators, observables, and ITensor conversion.
- [Gates and evolution](api-evolution.md) covers local and long-range gates,
  Trotter schedules, and time evolution.
- [Layer MPOs and ScarFinder](api-mpo-scarfinder.md) covers periodic MPO
  construction, truncation, constraints, and trajectory searches.

| Task | Main entry points |
|:--|:--|
| Construct or inspect an iMPS | [`iMPS`](@ref), [`product_iMPS`](@ref), [`rand_iMPS`](@ref), [`schmidt_values`](@ref), [`translate`](@ref) |
| Restore Schmidt form or compress | [`canonical!`](@ref), [`restore_canonical!`](@ref), [`truncate!`](@ref) |
| Apply gates and evolve | [`applygate!`](@ref), [`evolve!`](@ref), [`trotter_gates`](@ref), [`trotter_stages`](@ref) |
| Apply separated or controlled gates | [`EndpointGate`](@ref), [`apply_endpoint_gate!`](@ref), [`ControlledGate`](@ref) |
| Build and apply a periodic MPO | [`layer_mpo`](@ref), [`trotter_mpos`](@ref), [`apply!`](@ref) |
| Measure the state | [`expect`](@ref), [`reduced_density`](@ref), [`measurement_environments`](@ref), [`ent_S`](@ref), [`energy_density`](@ref) |
| Compare states and apply transfer maps | [`inner_product`](@ref), [`log_per_site_fidelity`](@ref), [`mixed_logoverlap`](@ref), [`apply_chain_transfer`](@ref) |
| Work with symmetry sectors | `graded_space`, `spin_half_ops` and constructor examples in the [symmetry guide](symmetries.md) |
| Search for a scar trajectory | [`project!`](@ref), [`energy_fix!`](@ref), [`scarfinder_step!`](@ref), [`scarfinder!`](@ref) |
