```@raw html
<div style="text-align: center; margin-bottom: 1.5rem;">
  <img src="assets/logo.svg" alt="InfiniteTEBD.jl" width="160"/>
</div>
```

# InfiniteTEBD.jl

InfiniteTEBD.jl implements time-evolving block decimation (TEBD) for
one-dimensional quantum lattice systems in the thermodynamic limit.
An infinite matrix-product state (iMPS) stores one periodic unit cell
of tensors and bond Schmidt spectra. The cell can resolve a physical
period such as a staggered field, and bulk observables are computed
directly from the periodic state.

[Getting started](getting-started.md) takes you from installation to
a two-site gate with analytically known Schmidt values and observables.
This manual tracks the development branch. Julia General also provides
registered releases.

## Choose a path

| Task | Guide |
|:--|:--|
| Build a state and interpret its bond spectra | [States and canonical form](imps.md) |
| Apply gates or choose a Trotter schedule | [Time evolution](time-evolution.md) |
| Choose truncation settings and interpret local diagnostics | [Truncation](truncation-note.md) |
| Compute a bulk observable, density matrix or overlap | [Observables](observables.md) |
| Keep a conserved charge explicit | [Symmetric infinite MPS](symmetries.md) |
| Search for a low-entanglement trajectory | [ScarFinder](scarfinder.md) |
| Look up signatures, defaults or return values | [API reference](api.md) |

## Choosing an evolution representation

| What acts on the state | Representation |
|:--|:--|
| A contiguous gate spanning at most one cell length | Pass the matrix to [`applygate!`](@ref), or build a schedule with [`trotter_gates`](@ref). |
| Two separated sites within one cell | Prepare the operator once with [`EndpointGate`](@ref), or route it explicitly through adjacent SWAPs with [`apply_endpoint_gate!`](@ref). |
| A commuting layer repeated with a period shorter than its gates | Use [Layer MPOs](layer-mpo.md). For example, three-site PXP terms can act on a two-site iMPS cell. |

The endpoint and layer-MPO workflows use dense iMPS tensors. The optional
TensorKit extension supports symmetry-resolved states and local evolution.
