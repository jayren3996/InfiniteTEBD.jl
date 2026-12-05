# Layer MPOs

Gate-by-gate evolution with [`evolve!`](@ref) needs a unit cell at least as
long as the gates: a three-site term needs three sites. When the physics has a
shorter period (for instance two sites for a staggered chain), the longer cell
is a repeated smaller cell, and truncating it bond by bond, as the SVD after each gate
does, singles out some bonds. That can seed a spurious doubling of the cell, which an iterated
projection such as ScarFinder then amplifies.

Layer MPOs remove the need for the longer cell. This guide uses the dense
backend. For a gate coupling just one pair of sites in a cell, see
[Gates on two separated endpoints](@ref) for the operator-Schmidt and SWAP routes.

## The construction

Split the Hamiltonian into layers whose terms commute wherever they overlap.
For the PXP chain with a staggered potential,

```math
H = \sum_j P_{j-1} X_j P_{j+1} + \sum_{j \in A} (\mu + \delta) n_j + \sum_{j \in B} (\mu - \delta) n_j ,
```

split the terms by the parity of their centre. Terms centred on A sites overlap
only on B sites, where they act diagonally, so they commute; the same holds
for B. A second-order step is then ``U_A(dt/2)\, U_B(dt)\, U_A(dt/2)``.

Each layer ``U_A`` is a product of commuting local gates, and
[`layer_mpo`](@ref) writes it as an infinite MPO by splitting every gate
across its internal bonds, then multiplying pieces that share a site. With
one gate crossing each bond, the MPO bond dimension is the retained operator
Schmidt rank of that gate. The decomposition represents the layer up to the
construction cutoff and floating-point error. The PXP layers below have
bond dimension 2.

## Supports longer than the cell

A layer is a list of `(G, i, j)` as for [`trotter_gates`](@ref), with one
extension: `(i, j)` with `i ≤ j` are chain sites `i, i+1, …, j`, which may be
more than the cell holds. Site `k` lives on cell site `mod1(k, n)`, and every
term is repeated with period `n`. For a three-site term centred on `c`, write
`(c - 1, c + 1)`; any shift by a multiple of `n` names the same term. In a
two-site cell:

| term | support | cell sites |
|------|---------|------------|
| centred on A = site 1 | `(2, 4)` (or `(0, 2)`) | 2, 1, 2 |
| centred on B = site 2 | `(1, 3)` | 1, 2, 1 |

The legacy wraparound form `j < i` still means `j + n`.

The precondition is checked: [`check_commuting`](@ref) compares every pair of
overlapping gates, including a gate and its own translates, and
[`layer_mpo`](@ref) throws an `ArgumentError` if a bond is crossed by two
gates. Layers whose overlapping gates do not commute are out of scope.

```@example pxp_layer
using InfiniteTEBD, LinearAlgebra

X = [0 1; 1 0]
P = [1 0; 0 0]
occ = [0 0; 0 1]
I2 = Matrix(1.0I, 2, 2)
h(c) = kron(P, X, P) + c * kron(I2, occ, I2)
layers = [[(h(1.2), 2, 4)], [(h(0.6), 1, 3)]]
dt = 0.05
U = trotter_mpos(layers, dt; n=2)
bonddims.(U)
```

`gate_map` modifies every exponentiated gate before it is split, e.g.
`gate_map = G -> P3 * G` folds the three-site blockade projector into each gate.

## Applying MPOs

[`apply!`](@ref) follows Orús and Vidal
([PRB 78, 155117](https://arxiv.org/abs/0711.3960), Sec. III): contract the
MPO into the stored tensors `B = Γλ` (bond dimensions multiply), restore the
canonical form, and truncate every bond at once to its own largest Schmidt
values (`maxdim`, `truncerr`, `cutoff`). It works for non-unitary MPOs:
imaginary-time layers, projectors.

`apply!` uses the single-layer QR/LQ algorithm of Vanderstraeten, Haegeman
and Verstraete ([SciPost Phys. Lect. Notes 7](https://arxiv.org/abs/1810.07006),
Sec. 2.3). The sweeps iterate to stationary gauge factors and use an SVD of
the resulting bond centers to obtain Schmidt values. Working with the
factors themselves avoids obtaining small Schmidt values from squared
transfer environments. Rank-revealing sweeps can remove null directions
on the enlarged bonds before orthonormalization.

Use `orth_tol` on `apply!`, MPO `evolve!` or `truncate!` to set the
tolerance on the change in the normalized seam factor between sweeps.
The default targets `1e-13` and accepts a final residual up to `1e-10` if the
generic sweep stalls or reaches its iteration cap. An explicit value, such
as `orth_tol=1e-11`, is enforced on both sweeps. If either sweep misses it,
the generic update raises `CanonicalFormError` with the measured residual
and the requested tolerance.

Inside [`evolve!`](@ref), intermediate MPO applications can defer restoring
the canonical gauge and cell normalization to later stages. The final state
is canonical and is normalized by default.

[`evolve!`](@ref)`(ψ, mpos, steps)` applies the step sequence repeatedly and
merges the last MPO of one step with the first of the next
(`U_A(dt/2) U_A(dt/2) = U_A(dt)`) through [`mpo_multiply`](@ref) and
[`compress_mpo`](@ref), when the merged MPO is no larger.

## Fast path for PXP-type layers

A PXP gate is controlled by its two neighbours: it acts on the center only
through blocks `M_ab` labelled by the outer occupations `a, b`
(`G = Σ_ab |a⟩⟨a| ⊗ M_ab ⊗ |b⟩⟨b|`). With `P3` folded in, `M_00` is the 2×2
gate `exp(−i dt (X + c n))` and every other block keeps only the empty center.
[`layer_mpo`](@ref) recognizes such layers (one three-site gate on a two-site
cell, local dimension 2, diagonal in the outer sites) and stores the blocks in
the MPO. [`apply!`](@ref) then factorizes each occupation block of the control
tensor, so the control site becomes a block identity, builds the center tensor
from the blocks `M_ab`, and runs the same QR/LQ canonicalization with the
control-site factorizations split by sector, starting from the input Schmidt
data. The result is the same state as the generic update, truncated by the same
code (agreement to ~1e-13 in Schmidt values and ~1e-15 in fidelity in the
tests); for the PXP ScarFinder benchmark it is several times faster.

The fast path is used for dense complex two-site cells with `renormalize=true`,
including inputs that leak out of the blockade and intermediate states that
were not regauged. It falls back to the generic update otherwise, if its
iteration does not converge, or on any numerical failure; `stats.path`
(`apply!`) and `num_structured` (`evolve!`) report which update ran. Pass `structured=false` to force
the generic update.

## Truncation and ScarFinder

[`truncate!`](@ref) first obtains the Schmidt spectra and then selects up to
`χ` values per bond. All cuts are chosen from the same canonical state.
With a well-separated retained spectrum, equivalent bonds of a repeated
cell are truncated alike up to roundoff.

For site-dependent Hamiltonians, `energy_density(ψ, terms)` takes a list of
`(h, i, j)` and returns the energy per site, and [`energy_fix!`](@ref) moves
the energy to a target with imaginary-time layer MPOs built from the same terms.
It returns `(converged, residual, steps)` instead of only warning.

[`scarfinder_step!`](@ref) with a vector of MPOs evolves `nstep` steps,
truncates with `truncate!`, fixes the energy if `target` is given, and returns
`(loss, energy_error, converged)` with `loss = -log F`, `F` the per-site
overlap amplitude between the states before and after the truncation.
Continuing the above example, start from a legal period-two product state and
hold the energy near its initial value during the projection.

```@example pxp_layer
P3 = Diagonal([a * b == 0 && b * c == 0 ? 1.0 : 0.0
               for a in 0:1 for b in 0:1 for c in 0:1])
U = trotter_mpos(layers, dt; n=2, gate_map=G -> P3 * G)
psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
terms = reduce(vcat, layers)
target = energy_density(psi, terms)
r = scarfinder_step!(psi, U, 2; nstep=4, maxdim=16, terms, target)
(; r.loss, r.energy_error, r.converged, cell_length=psi.n)
```

### Blockade leakage

`constraint_leakage(ψ, Blockade())` computes the negative log of the normalized
legal overlap amplitude per site, equal to half the negative log of the legal
weight per site. Its positive transfer uses two environments labelled
by the previous site's occupation. The sum of non-negative terms retains the
relative accuracy of small weights, and the result is invariant under tiling
and rescaling. `iMPO(Blockade(), n)` constructs the projector for an `n`-site
cell. Use `constraint_leakage(ψ, P)` with a general projector MPO.

### Several iterations

`scarfinder!(ψ, mpos, χ, N; refine=false, kwargs...)` runs exactly `N` calls of
`scarfinder_step!(ψ, mpos, χ; kwargs...)` with the same options.
Pass `history=NamedTuple[]` to keep the result of each iteration. With
`refine=true` it then scans additional evolve-and-project iterations for the
minimum of the largest bond entropy. See [ScarFinder](scarfinder.md) for
refinement and recording options.

## Annihilation and the fast path

`apply!` throws `MPOAnnihilationError` if the transfer vanishes or if a local
contraction cancels to within its roundoff scale. A small norm over a long
cell can arise by multiplying many finite amplitudes. A small cell norm
triggers local checks, including comparison with the entrywise absolute
contraction at each site. The local check treats cancellation within a
small multiple of the floating-point summation error as numerical zero.
For a controlled layer it can also check the original local gate alongside
the reconstructed blocks, when both describe the same control geometry.
For ambiguous signed transfers, it can propagate their virtual support in
exact arithmetic after removing exact repetitions and dead bond coordinates.
If the support cannot be resolved within the budget, the
update raises `CanonicalFormError` before writing any tensors to the state.
Constructing `iMPO(Blockade(), n)` directly gives exact zeros for forbidden
transitions.

The controlled-layer structure is read from the stored MPO tensors, so it
follows a coarse construction `cutoff`. Very weak outputs use the generic path
because normalization can amplify small errors in the structural reduction.
Editing a tensor in place through `W[i]`
disables the fast path for that MPO, and for its copies and merged products;
the generic update is then used.

## Limitations

- Overlapping gates in one layer must commute, and each bond may be crossed by
  one gate only (so a gate spans at most `n + 1` sites); otherwise the layer
  must be split.
- The local dimension is uniform within a layer.
- `apply!`, `truncate!` and the MPO `evolve!` are implemented for the dense
  backend.
- The QR sweeps converge at the rate of the transfer-matrix gap; states with
  long correlation lengths need more sweeps (the Arnoldi fallback then helps).
- Cost depends on the MPO bond dimension and the canonicalization sweeps.
  Benchmark the period and truncation schedule required by the calculation.
