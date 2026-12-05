<div align="center">

<img src="docs/src/assets/logo.svg" alt="InfiniteTEBD.jl logo" width="170"/>

# InfiniteTEBD.jl

**Time-evolving block decimation for translationally invariant 1D quantum systems.**

Infinite matrix-product states in the thermodynamic limit, with a built-in ScarFinder search.

[![Docs](https://img.shields.io/badge/docs-latest-9558B2.svg)](https://jayren3996.github.io/InfiniteTEBD.jl/dev/) [![CI](https://github.com/jayren3996/InfiniteTEBD.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/jayren3996/InfiniteTEBD.jl/actions/workflows/CI.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Julia](https://img.shields.io/badge/Julia-1.10%2B-389826.svg)](https://julialang.org)

</div>

InfiniteTEBD.jl evolves infinite matrix-product states (iMPS) specified by a periodic
unit cell. Use it for real- and imaginary-time TEBD and to measure bulk expectation
values, energy densities, entanglement and overlaps in the thermodynamic limit.
The dense backend also supports commuting layer MPOs and ScarFinder searches
with a bond-dimension constraint. Load TensorKit for symmetry-resolved evolution.

## Installation

InfiniteTEBD is registered in Julia's General registry and requires Julia 1.10 or newer.

```julia
pkg> add InfiniteTEBD
```

For the development API described in the [online manual][manual], install
`https://github.com/jayren3996/InfiniteTEBD.jl` with `pkg> add`, or
`pkg> dev /path/to/InfiniteTEBD.jl` from a checkout.

## Quick start

Create a two-site product cell and apply an entangling gate to each cell.
The resulting state is a periodic chain of dimers, with Schmidt values
`[√3/2, 1/2]` inside each dimer and `[1]` between dimers.

```julia
using InfiniteTEBD, LinearAlgebra

X = [0 1; 1 0]
Z = [1 0; 0 -1]
psi = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
G = exp(-im * (π / 6) * kron(X, X))
applygate!(psi, G, 1, 2; maxdim=4)

expect(psi, Z, 1, 1)           # ≈ 0.5
expect(psi, kron(Z, Z), 1, 2)  # ≈ 1.0
```

## Documentation

| I want to … | Read |
|:--|:--|
| Install, make a state and understand the tensor convention | [Getting started][start] and [States and canonical form][states] |
| Choose a gate representation, including a SWAP route | [Time evolution][evolution] |
| Apply commuting layers on a short unit cell | [Layer MPOs][mpo] |
| Check the discarded weight and convergence of a run | [Truncation][truncation] and [Observables][observables] |
| Enforce a symmetry with TensorKit | [Symmetric infinite MPS][symmetries] |
| Find low-entanglement trajectories in PXP or another model | [ScarFinder][scar] |
| Look up signatures and return values | [API reference][api] |

[manual]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/
[start]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/getting-started/
[states]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/imps/
[evolution]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/time-evolution/
[mpo]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/layer-mpo/
[truncation]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/truncation-note/
[observables]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/observables/
[symmetries]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/symmetries/
[scar]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/scarfinder/
[api]: https://jayren3996.github.io/InfiniteTEBD.jl/dev/api/

## Examples

Runnable Jupyter notebooks live in [`examples/`](examples):

- [`CanonicalForm.ipynb`](examples/CanonicalForm.ipynb) — the storage convention and `canonical!` in practice.
- [`AKLT_GS.ipynb`](examples/AKLT_GS.ipynb) — imaginary-time relaxation into the AKLT ground state.
- [`PXP.ipynb`](examples/PXP.ipynb) — real-time evolution in the constrained PXP model.
- [`PXP_ScarFinder.ipynb`](examples/PXP_ScarFinder.ipynb) — the full ScarFinder workflow on PXP.

## Running tests

For local gate and PXP changes, run the fast group from the repository root.

```bash
ITEBD_TEST_GROUP=fast julia -O1 --project=. test/runtests.jl
```

This exercises gate updates, truncation controls and the PXP workflow, including
its bitwise comparison against an explicit loop. The test summary gives elapsed
time per file. To run only specific tests, pass their filenames.

```bash
julia --project=. test/runtests.jl test_gate_api.jl test_evolve_api.jl
```

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the default suite,
including TensorKit and integration tests. Set `ITEBD_TEST_GROUP` to
`dense`, `canonical`, `symmetric` or `mpo` to focus the run.
Use `Pkg.test()` for TensorKit tests to load the test dependencies.
The optional `bench` group runs benchmark smoke tests and experimental QR checks.
For a quicker local run of the compilation-heavy canonical tests, use
`ITEBD_TEST_GROUP=canonical julia -O1 --project=. test/runtests.jl`.
CI uses Julia's default optimization level and runs the test groups in parallel.
The Documentation workflow owns the full docs build.

## 📝 Citation

If the ScarFinder routines are useful in your published work, please cite:

```bibtex
@article{Ren2025ScarFinder,
  title   = {ScarFinder: A Detector of Optimal Scar Trajectories in
             Quantum Many-Body Dynamics},
  author  = {Ren, Jie and Hallam, Andrew and Ying, Lei and Papi\'c, Zlatko},
  journal = {PRX Quantum},
  volume  = {6},
  pages   = {040332},
  year    = {2025},
  doi     = {10.1103/PRXQuantum.6.040332},
}
```

## 🙏 Acknowledgements

InfiniteTEBD.jl builds on [`TensorOperations.jl`](https://github.com/Jutho/TensorOperations.jl) for contractions and
[`KrylovKit.jl`](https://github.com/Jutho/KrylovKit.jl) for the dominant transfer-matrix
eigenvalue. Loading [`ITensorMPS.jl`](https://github.com/ITensor/ITensorMPS.jl)
enables `InfiniteTEBD.imps2mps`, which exports a finite window as an `MPS`.

## 📄 License

[MIT](LICENSE) © 2026 Jie Ren and contributors.
