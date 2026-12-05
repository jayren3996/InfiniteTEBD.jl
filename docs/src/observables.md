# Observables

Transfer-based overlaps can use the stored tensors in any gauge. Fast local
measurements use the stored Schmidt spectra and need a normalized
[canonical state](imps.md), or a measurement snapshot where supported.

| Function | Quantity |
|:--|:--|
| [`inner_product`](@ref) | Raw self or mixed spectral radius per unit cell |
| [`log_per_site_fidelity`](@ref) | Log normalized overlap amplitude per site for dense states |
| [`expect`](@ref), [`energy_density`](@ref) | Local expectation values and bulk energy per site |
| [`reduced_density`](@ref) | Normalized density matrix on a short contiguous window |
| [`ent_S`](@ref) | Bipartite entanglement entropy across a bond |

## Overlaps

`inner_product(ψ)` returns the self-transfer spectral radius per unit cell
(a squared-norm convention). `inner_product(ψ1, ψ2)` returns the mixed
transfer radius for two states of equal cell length. These are raw quantities
and can change when the tensors are rescaled.

Writing $B_i^{(1)}$ and $B_i^{(2)}$ for the stored site tensors, the
unit-cell transfer matrix is

```math
E_{\mathrm{cell}}(\psi_1, \psi_2)
= E_1(B_1^{(1)}, B_1^{(2)})
  E_2(B_2^{(1)}, B_2^{(2)}) \cdots
  E_n(B_n^{(1)}, B_n^{(2)}),
```

where each local factor contracts the physical leg and keeps the virtual legs
open:

```math
E_i{}_{(\beta_{i-1}, \alpha_{i-1}), (\beta_i, \alpha_i)}
= \sum_s
\overline{B_i^{(1)}(\alpha_{i-1}, s, \alpha_i)}
B_i^{(2)}(\beta_{i-1}, s, \beta_i).
```

The reported value is the magnitude of the dominant eigenvalue of this product:

```math
\mathrm{inner\_product}(\psi_1, \psi_2)
= \left| \lambda_{\max}\!\bigl(E_{\mathrm{cell}}(\psi_1, \psi_2)\bigr) \right|.
```

For normalized states that differ only by a phase, the mixed radius is one.
Orthogonal infinite-chain states can still have a nonzero overlap amplitude per
cell. For example, different product states whose onsite overlap is
`1/√2` have a mixed radius of `1/2` over two sites.

```@example
using InfiniteTEBD

psi1 = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
psi2 = product_iMPS(ComplexF64, [[1, 1], [1, 1]])
(; self=inner_product(psi1), mixed=inner_product(psi1, psi2))
```

### Normalized per-site overlaps

For dense inputs, [`log_per_site_fidelity`](@ref) divides out the two
self-transfer radii. With native cell lengths $n_a$ and $n_b$, and mixed
transfer radius $\rho_{ab}$ over their common cell of length $L$,

```math
\ell = \frac{\log \rho_{ab}}{L}
     - \frac{1}{2}\left(\frac{\log \rho_{aa}}{n_a}
                       + \frac{\log \rho_{bb}}{n_b}\right).
```

The per-site amplitude is `exp(ℓ)` and the squared fidelity is `exp(2ℓ)`.
Pass `period` explicitly as a common multiple for cells of unequal lengths.
Cached `self_overlaps` refer to each state's own cell. For normalized
inputs with the same cell length, [`per_site_fidelity`](@ref) directly
gives the amplitude. For a raw logarithmic overlap and its derivatives,
use [`mixed_logoverlap`](@ref).

## Matrix-free transfer maps

Use [`apply_chain_transfer`](@ref) to apply the transfer map of one dense
iMPS, or the mixed map of two dense states with equal unit-cell lengths and
matching physical dimensions. `apply_chain_transfer(ψ₁, ψ₂, ρ)` uses the
complex conjugate of the stored tensors of `ψ₁` and the stored tensors of
`ψ₂`. The rows of `ρ` belong to the wraparound bond of `ψ₂` and the columns
belong to that of `ψ₁`. The bond dimensions may differ.

The right sweep (`dir=:r`) acts as `E_cell * vec(ρ)`. The left sweep
(`dir=:l`) acts as `transpose(E_cell) * vec(ρ)`. Its result pairs with the
right sweep through the bilinear pairing `sum(L .* R)`.
Both directions contract one site at a time without building `E_cell`.
For a single site, [`apply_transfer`](@ref) takes the two local tensors and
an environment matrix directly.

The self transfer is `apply_chain_transfer(ψ, ρ)`. For example, its right
fixed point is the identity when the state is right-canonical and normalized:

```@example
using InfiniteTEBD, LinearAlgebra, Random

ψ = rand_iMPS(Xoshiro(314), ComplexF64, 2, 2, 3)
χ = length(schmidt_values(ψ, ψ.n))
seed = Matrix{ComplexF64}(I, χ, χ)
transfer = ρ -> apply_chain_transfer(ψ, ρ)
transfer(seed) ≈ seed
```

Pass `transfer` and a seed matrix to an iterative eigensolver to compute
eigenvectors or subleading eigenvalues in addition to the dominant eigenvalue
magnitude returned by `inner_product`.

## Local expectation values

`expect(ψ, O, i, j)` returns the real part of the expectation of `O` on the
forward interval from `i` to `j`, using the normalized Schmidt-canonical
state. The interval may wrap, and it fits within one cell. For a dense
operator its matrix dimension is the product of the local dimensions over
the interval. In `kron(A, B)`, the leftmost factor acts at the start.

```@example
using InfiniteTEBD, LinearAlgebra

psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
Z = [1 0; 0 -1]
(; z1=expect(psi, Z, 1, 1), z2=expect(psi, Z, 2, 2),
   z1z2=expect(psi, kron(Z, Z), 1, 2))
```

For a complex expectation value on a dense state, compute
`tr(reduced_density(ψ, start, nsites) * O)`.

### Several observables on the same endpoints

Use `expect(ψ, ops, i, j)` with a vector of [`EndpointGate`](@ref) operators to
measure the same two endpoints in a Schmidt-canonical dense iMPS. The results
follow the order of the vector. A shared right factor matrix is propagated
through the intervening sites once per batch. For enough distinct right
factors, the dense BLAS path propagates the basis of right-end operators once.

```@example
using InfiniteTEBD

ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1], [1, 0], [0, 1]])
X = [0.0 1.0; 1.0 0.0]
Z = [1.0 0.0; 0.0 -1.0]
ops = [EndpointGate([X], [Z]), EndpointGate([Z], [Z])]
expect(ψ, ops, 1, 4)
```

## Reduced density matrices

[`reduced_density`](@ref) measures the requested interval in the
Schmidt-canonical state `ψ`. It preserves complex coherences and uses the same
physical basis as a `kron` product of onsite operators. Indices wrap through
the cell, even when the window extends over more than one cell.

For a dense state in an arbitrary gauge, call [`measurement_environments`](@ref)
once and reuse the snapshot across positions and window sizes. This requires
a unique dominant transfer sector. The snapshot owns its tensors and
environments. Prepare a new snapshot to measure the state after evolution.

```@example
using InfiniteTEBD
using LinearAlgebra

ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
env = measurement_environments(ψ)
ρ = reduced_density(env, 2, 3)
tr(ρ)
```

For local dimensions `d₁, …, dₖ`, the dense matrix has
`(d₁ ⋯ dₖ)^2` entries. This is a readout for short windows.

## Entanglement entropy

`ent_S(ψ, i)` returns the bipartite von Neumann entropy in nats across bond `i`,
computed directly from the stored Schmidt spectrum `ψ.λ[i]`. The bond index is
wrapped periodically, so any integer is valid. The state should be
canonicalized before measurement, otherwise `ψ.λ[i]` is not the Schmidt
spectrum of a cut.

```@example
using InfiniteTEBD, Random

psi = rand_iMPS(Xoshiro(1234), ComplexF64, 2, 2, 4)
ent_S(psi, 1)
```

For a product state the entropy is zero across every bond:

```@example
using InfiniteTEBD

psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
ent_S(psi, 1)
```

## Energy density

`energy_density(ψ, h; span)` returns the unit-cell averaged expectation value
of a local Hamiltonian density `h`. The package shifts `h` across every
starting site `i = 1, ..., n` of the unit cell and averages the
[`expect`](@ref) values:

```math
\frac{1}{n}\sum_{i=1}^{n}\langle h_{i,\, i+\mathrm{span}-1}\rangle.
```

When the keyword `span` is omitted, it is inferred from `size(h)` and the local
dimension of `ψ` through [`operator_span`](@ref); `size(h, 1)` must be `d^span`
for some integer `span`.

A two-site Heisenberg-like density on a two-site unit cell:

```@example
using InfiniteTEBD
using LinearAlgebra

Sx = [0 1; 1 0] / 2
Sy = [0 -im; im 0] / 2
Sz = [1 0; 0 -1] / 2
h = real(kron(Sx, Sx) + kron(Sy, Sy)) + kron(Sz, Sz)

psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
energy_density(psi, h)            # span inferred as 2 from size(h) = (4, 4)
```

The same call with an explicit `span` argument:

```@example
using InfiniteTEBD
using LinearAlgebra

Sx = [0 1; 1 0] / 2
Sy = [0 -im; im 0] / 2
Sz = [1 0; 0 -1] / 2
h = real(kron(Sx, Sx) + kron(Sy, Sy)) + kron(Sz, Sz)

psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
energy_density(psi, h; span=2)
```

`span` must be a positive integer not exceeding the unit-cell length.

## Energy bracket

`energy_span(n, d, h; dτ, Nτ, maxdim)` runs short imaginary-time iTEBD sweeps
with `exp(-dτ h)` and `exp(+dτ h)` starting from random unit cells, then
returns

```julia
Emin, Emax, (psi_min, psi_max) = energy_span(n, d, h)
```

`Emin` and `Emax` are the energy densities of the relaxed low- and high-energy
trial states, and the accompanying states are useful for warm starts. The
bracket is a heuristic estimate of the range reachable by iTEBD at the chosen
`maxdim`, not a rigorous variational bound.

```julia
using InfiniteTEBD
using LinearAlgebra

Sx = [0 1; 1 0] / 2
Sy = [0 -im; im 0] / 2
Sz = [1 0; 0 -1] / 2
h = real(kron(Sx, Sx) + kron(Sy, Sy)) + kron(Sz, Sz)

Emin, Emax, _ = energy_span(2, 2, h; dτ=0.05, Nτ=200, maxdim=16)
```

The returned `(Emin, Emax)` is a sensible range from which to pick a `target`
energy density when calling `scarfinder!`; see [ScarFinder](scarfinder.md) for
the energy-fixing protocol that consumes it.
