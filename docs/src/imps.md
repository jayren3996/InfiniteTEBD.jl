# States and canonical form

The stored site tensors absorb the Schmidt weights on their right. This
convention determines how to read the fields of an iMPS and when to restore
the gauge before measuring it.

## What an `iMPS` stores

An `iMPS` holds one periodic unit cell of an infinite matrix-product state.

- `ψ.Γ` — one tensor per site. Dense tensors have leg order `(left, physical, right)`.
- `ψ.λ` — one spectrum per bond. `ψ.λ[i]` belongs to the bond between site `i` and site `i+1`, with periodic wraparound.
- `ψ.n` — the unit-cell length.

In a Schmidt-canonical state the spectra are real and non-negative.
Dense states store them as vectors. The TensorKit backend uses graded
`TensorMap` tensors and `DiagonalTensorMap` spectra. Use
[`schmidt_values`](@ref) to read the spectrum on either backend.

## The absorbed-Schmidt convention

After canonicalization the tensor stored at `ψ.Γ[i]` is

```math
B_i = \Gamma_i \, \lambda_i,
```

where `Γ_i` is the bare Vidal tensor and `λ_i` is the spectrum stored at
`ψ.λ[i]`. Let `B_i^s` be the virtual matrix for one physical index, and put
$D_i=\operatorname{diag}(\lambda_i^2)$. The normalized canonical tensors obey

```math
\sum_s B_i^s (B_i^s)^\dagger = I,
\qquad
\sum_s (B_i^s)^\dagger D_{i-1} B_i^s = D_i.
```

These identities explain why a local canonical contraction starts from the
incoming squared Schmidt weights and closes on the right with the identity.

## Recovering the bare Vidal tensor

Index the state to recover the Vidal pair.

```julia
Γ_i, λ_i = ψ[i]
```

This divides the absorbed Schmidt values back out of `ψ.Γ[i]` on the fly and returns a fresh copy of both `Γ_i` and `λ_i` (mutating them does not affect the state). Two related but distinct objects therefore coexist:

- `ψ.Γ[i]` — stored right-canonical `B_i`,
- `ψ[i][1]` — bare Vidal `Γ_i`.

## What `canonical!` does

```julia
canonical!(ψ; maxdim=MAXDIM, cutoff=SVDTOL, renormalize=true)
```

On dense cells the decomposition starts at the wraparound bond and sweeps
through the cell, subject to the requested truncation. A streaming path
avoids fusing large physical blocks or sites with different dimensions.
If a cutoff crosses a degenerate spectrum, the retained basis can depend
on the decomposition.

For a multi-site cell with `renormalize=false`, the split leaves the
overall scale of the retained state in the tensors. A cutoff or rank cap
can reduce that scale. With no truncation the per-cell norm is preserved.
The one-site path includes its historical final normalization. The
streaming path checks the transfer spectrum on small virtual bonds and
uses a diagonal-sector diagnostic on larger bonds. TensorKit has its
own canonicalization implementation.

[`restore_canonical!`](@ref) restores the gauge of an injective iMPS
at fixed bond dimensions and normalizes it per cell. The default Gram
method supports dense and TensorKit states. It sweeps left and right
transfer environments site by site and requires numerical support on
every stored bond.

For an ill-conditioned basis, call `restore_canonical!(ψ; method=:qr)`.
This iterates local LQ and QR factorizations until the virtual carry closes
across the seam. It obtains Schmidt values from SVDs on the virtual-bond
centers. Both methods avoid grouping physical legs. The QR method requires
full support at the stored bond dimensions. Use `tol` and `maxiter` to
control the seam solve. Mixed-transfer Arnoldi can propose a seam carry
when the sweeps are slow. Set `accelerate=false` for plain sweeps.
A failed solve leaves the original state intact.

For dense states, `restore_canonical!(ψ; method=:auto)` tries Gram on a
candidate state. It checks both the right-isometry and left Schmidt
residuals before accepting that candidate, then retries with QR from the
original state if that check or the Gram numerical solve fails. A small
seam is also checked for multiple peripheral transfer eigenvalues. The
default is `method=:gram`.

To compress every bond to `χ`, use [`truncate!`](@ref).

!!! warning "Injective setting"
    The standard canonicalization assumes an isolated dominant transfer
    fixed point. For diagnostic checks use `noninjective=:warn` (the default)
    or `:error`. The ability to detect degeneracy depends on the backend and
    seam size. Dense `symmetry_break=:auto` may select a sector of a simple
    block-diagonal or GHZ-like state, which can change its local observables.

## Choosing the keywords

For a healthy injective state the defaults are fine and you can ignore the keywords. Reach for them when:

- `maxdim` — the maximum retained bond dimension. Choose it for the state and the accuracy required by the calculation.
- `cutoff` — an absolute floor on Schmidt values. Lower it to retain smaller modes, or raise it to discard modes below a chosen scale.
- `renormalize` — keep `true` for normal use. After non-trivial truncation the retained spectrum is rescaled to unit norm, which is what almost every downstream routine expects.

!!! warning "Truncation changes the state"
    An aggressive `cutoff` or small `maxdim` produces a genuinely truncated
    state. The bare Vidal tensor reconstructed by `ψ[i]` afterwards is the Vidal
    tensor *of that truncated state*, not of the original.

## Constructors

```julia
iMPS(Γs; renormalize=true)
iMPS(T, Γs; renormalize=true)
```

Both constructors interpret `Γs` as raw local tensors (any shape, any normalization). They populate the Schmidt vectors with all-ones placeholders and then, by default, call [`canonical!`](@ref) so the result obeys the storage convention immediately. Pass `renormalize=false` only when you intend to set up the canonical structure yourself; higher-level routines expect the canonical convention to hold.

[`rand_iMPS`](@ref) and [`product_iMPS`](@ref) are convenience constructors that always return a canonicalized state.

## Overlap without recanonicalizing

[`per_site_fidelity`](@ref) gives the overlap amplitude for two already
normalized states. For dense raw tensors or states after gate evolution, use
[`log_per_site_fidelity`](@ref) to divide out both self-transfer radii. This
uses the stored tensors directly, so the Schmidt vectors need not be in
canonical form.

```julia
reference_norm = inner_product(reference; strict=true)
logf = log_per_site_fidelity(reference, state; self_overlaps=(reference_norm, nothing))
loss = -logf                       # negative log amplitude per site
squared_fidelity = exp(2 * logf)   # squared fidelity per site
```

When comparing cells of lengths two and six, add `period=6`. Align the sites
first with [`translate`](@ref) if a physical translation is intended.

## Example: random state, both views of site 1

```@example states
using InfiniteTEBD, Random

psi = rand_iMPS(Xoshiro(1234), ComplexF64, 1, 2, 4)

stored_B = psi.Γ[1]
Gamma1, lambda1 = psi[1]

(;
    stored_size  = size(stored_B),
    vidal_size   = size(Gamma1),
    lambda       = lambda1,
    reconstructed = isapprox(reshape(Gamma1, :, length(lambda1)) .* lambda1',
                              reshape(stored_B, :, length(lambda1));
                              atol=1e-12),
)
```

`stored_B` is what lives in the struct; `Gamma1` is what you would write down in a paper. The last entry checks the convention explicitly: multiplying `Gamma1` by `lambda1` on the right reproduces `stored_B`.

## Example: product state has Schmidt rank 1

A Néel-like `Z_2` product state on a two-site unit cell has a single non-zero Schmidt value on every bond:

```@example states
using InfiniteTEBD

up   = ComplexF64[1, 0]
down = ComplexF64[0, 1]
neel = product_iMPS([up, down])

(;
    bond_dims = length.(neel.λ),
    lambdas   = neel.λ,
)
```

Both `λ` vectors have length 1 and entry 1.0: product states factorize across every cut, so their Schmidt spectrum is trivial. The same `λ` would survive any subsequent gate application followed by [`canonical!`](@ref), as long as the gate preserves the product structure.

## References

For the iTEBD algorithm and Schmidt canonical form, the standard references are:

- G. Vidal, [Classical Simulation of Infinite-Size Quantum Lattice Systems in
  One Spatial Dimension](https://link.aps.org/doi/10.1103/PhysRevLett.98.070201),
  Physical Review Letters 98, 070201 (2007).
- R. Orús and G. Vidal, [Infinite Time-Evolving Block Decimation Algorithm
  Beyond Unitary Evolution](https://link.aps.org/doi/10.1103/PhysRevB.78.155117),
  Physical Review B 78, 155117 (2008).
- U. Schollwöck, [The Density-Matrix Renormalization Group in the Age of Matrix
  Product States](https://doi.org/10.1016/j.aop.2010.09.012), Annals of Physics
  326, 96-192 (2011).

Full signatures for the constructors and canonicalization routines are on the [API Reference](api.md) page.

## Symmetric variant

If your model conserves `Sz`, particle number, parity, or any Abelian
combination of those, the same `iMPS` API works on top of an optional
[TensorKit.jl](https://github.com/Jutho/TensorKit.jl)-backed symmetric
infrastructure. See [Symmetric infinite MPS](symmetries.md) for a
walkthrough that explains charges, flux, and arrow conventions from zero.
