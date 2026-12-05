# Getting started

## Installation

InfiniteTEBD requires Julia 1.10 or newer. Install the latest registered
release in Julia's package REPL.

```julia-repl
pkg> add InfiniteTEBD
```

This manual describes the development API, which may include functionality
added since the latest release. To follow the development branch or a local
checkout, use one of the following commands.

```julia-repl
pkg> add https://github.com/jayren3996/InfiniteTEBD.jl
pkg> dev /path/to/InfiniteTEBD.jl
```

Install and load TensorKit alongside InfiniteTEBD if you want the optional
graded backend. See [Symmetric infinite MPS](symmetries.md) for compatibility
and examples.

!!! note "Coming from iTEBD?"
    The original [iTEBD.jl repository](https://github.com/jayren3996/iTEBD.jl)
    re-exports InfiniteTEBD for older scripts. Use `using InfiniteTEBD` in
    new code.

## Your first iMPS

Start with a two-site cell in the product state $|00\rangle$ and apply
$\exp(-i\pi X\otimes X/6)$ to sites 1 and 2. The resulting state repeats the
dimer $\sqrt{3}|00\rangle/2 - i|11\rangle/2$. Its two Schmidt values
inside each dimer are $\sqrt{3}/2$ and $1/2$. Between dimers the bond still
has rank one. This gives a simple check of both the gate and the bond
indexing.

```@example
using InfiniteTEBD, LinearAlgebra

X = [0 1; 1 0]
Z = [1 0; 0 -1]
psi = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
G = exp(-im * (π / 6) * kron(X, X))
applygate!(psi, G, 1, 2; maxdim=4)

(;
    inside = schmidt_values(psi, 1),
    between = schmidt_values(psi, 2),
    z1 = expect(psi, Z, 1, 1),
    z1z2 = expect(psi, kron(Z, Z), 1, 2),
)
```

The expected measurements are $\langle Z_1\rangle=1/2$ and
$\langle Z_1 Z_2\rangle=1$. Use complex tensors for real-time gates.
`product_iMPS` takes one local state vector per site and normalizes each
vector. To start a relaxation from random tensors, use
`rand_iMPS(ComplexF64, n, d, χ)`, where `n` is the period, `d`
the local dimension and `χ` the initial bond dimension.

## Reading site and bond indices

Site and bond labels start at 1. Bond `i` joins site `i` to site `i+1`
along the chain. The last bond of the cell joins the last site to the
first site of the next copy.

For a contiguous two-site gate `kron(A, B)`, use `(1, 2)` to act with
`A` at site 1 and `B` at site 2. On a two-site cell, use `(2, 1)`
for `A` at site 2 and `B` at site 1 of the following cell. Layer MPOs
also accept explicit chain supports spanning more than one cell.

## Examples in the repository

The [examples directory](https://github.com/jayren3996/InfiniteTEBD.jl/tree/master/examples)
contains notebooks for canonical form, AKLT imaginary-time relaxation,
PXP evolution and ScarFinder. Open the notebooks from the `examples/`
directory so their `Pkg.activate("..")` loads the checkout.

For a next step in the manual, see [Time evolution](time-evolution.md)
for repeated gate schedules, or [States and canonical form](imps.md)
for what the state stores after a truncation.
