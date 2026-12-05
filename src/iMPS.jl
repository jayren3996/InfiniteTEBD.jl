#---------------------------------------------------------------------------------------------------
# iMPS 
#---------------------------------------------------------------------------------------------------
export iMPS
"""
    iMPS

Infinite matrix-product state with a finite unit cell.

Type parameters:
- `ΓT`: storage type of each local tensor (e.g. `Array{ComplexF64, 3}` for the
  dense backend; `TensorMap` for the symmetric backend supplied by an extension).
- `λT`: storage type of each Schmidt spectrum (e.g. `Vector{Float64}` for the
  dense backend; `DiagonalTensorMap` for the symmetric backend).

For the dense default, see the type alias [`DenseIMPS`](@ref).

Fields:
- `Γ::Vector{ΓT}`
  Stored local tensors for one periodic unit cell. In this package these are
  the right-canonical tensors `B_i = Γ_i λ_i`, not the bare Vidal tensors
  usually denoted `Γ_i` in the iTEBD literature.
- `λ::Vector{λT}`
  Schmidt spectra across the bonds of the unit cell. `λ[i]` is the Schmidt
  spectrum on the bond to the right of site `i`, with periodic wraparound.
- `n::Int`
  Number of sites in the periodic unit cell.

Convention:
- `ψ.Γ[i]` stores the right-canonical tensor `B_i`.
- `ψ[i]` returns the bare Vidal tensor `Γ_i` together with `λ[i]`.

After canonicalization, the entanglement structure of the state is stored
explicitly in `λ`, while the local tensors in `Γ` are right-canonical.

Notes:
- The package is written for the injective setting used by standard iTEBD
  workflows.
- Many internal contractions operate directly on the stored tensors `B_i`
  rather than reconstructing bare Vidal tensors first.
"""
struct iMPS{ΓT, λT}
    Γ::Vector{ΓT}
    λ::Vector{λT}
    n::Int

    function iMPS(
        Γ::Vector{ΓT},
        λ::Vector{λT},
        n::Integer,
    ) where {ΓT, λT}
        n > 0 || throw(ArgumentError(
            "iMPS unit-cell length n must be positive (got $n)"))
        length(Γ) == n || throw(ArgumentError(
            "iMPS: length(Γ) = $(length(Γ)) but n = $n"))
        length(λ) == n || throw(ArgumentError(
            "iMPS: length(λ) = $(length(λ)) but n = $n"))
        _validate_iMPS_bonds(Γ, λ, n)
        return new{ΓT, λT}(Γ, λ, Int(n))
    end
end

# Dense bond check — extracted from the previous inner constructor body.
function _validate_iMPS_bonds(
    Γ::Vector{<:AbstractArray{<:Number, 3}},
    λ::Vector{<:AbstractVector{<:Real}},
    n::Integer,
)
    for i in 1:n
        Dr_i = size(Γ[i], 3)
        Dl_next = size(Γ[mod1(i + 1, n)], 1)
        length(λ[i]) == Dr_i || throw(DimensionMismatch(
            "iMPS bond $i: length(λ[$i]) = $(length(λ[i])) " *
            "but size(Γ[$i], 3) = $Dr_i"))
        Dr_i == Dl_next || throw(DimensionMismatch(
            "iMPS bond $i: size(Γ[$i], 3) = $Dr_i but " *
            "size(Γ[$(mod1(i + 1, n))], 1) = $Dl_next " *
            "(bond dims must match at the wraparound seam)"))
        all(isfinite, λ[i]) || throw(ArgumentError(
            "iMPS λ[$i] contains non-finite values"))
        any(<(zero(eltype(λ[i]))), λ[i]) && throw(ArgumentError(
            "iMPS λ[$i] contains negative values"))
    end
    return nothing
end

# Fallback: no validation. Two intended consumers:
#   1. The TensorKit extension (`ext/InfiniteTEBDTensorKitExt.jl`, added in Chunk 4)
#      specialises this on `Vector{<:AbstractTensorMap}` + `Vector{<:DiagonalTensorMap}`
#      and performs sector-aware bond-space checks.
#   2. Any non-dense, non-TensorKit user-supplied tensor type opts out of bond
#      validation entirely. Such callers are responsible for their own invariants.
#
# Dense `Array{<:Number,3}` callers must match the specialised method above; if
# they hit this fallback, the array type is structurally wrong (e.g. rank ≠ 3)
# and downstream contraction code will fail at the first use — this is caller
# error, surfaced loudly at the contraction site rather than silently here.
_validate_iMPS_bonds(Γ, λ, n) = nothing

"""
    DenseIMPS{T,S}

Alias for the dense-array backend of [`iMPS`](@ref). `T` is the tensor element
type (typically `ComplexF64`); `S` is the Schmidt-value element type
(typically `Float64`).
"""
const DenseIMPS{T<:Number,S<:Real} = iMPS{Array{T,3}, Vector{S}}

# Stage operations that replace tensor and spectrum entries. A caller that
# writes into an existing tensor must copy that tensor before the write.
_stage_imps(ψ::iMPS) = iMPS(copy(ψ.Γ), copy(ψ.λ), ψ.n)

function _commit_imps!(dst::iMPS, src::iMPS)
    dst.Γ .= src.Γ
    dst.λ .= src.λ
    return dst
end

# Keep both states independently writable, for example across a line search.
function _copy_imps_state!(dst::iMPS, src::iMPS)
    dst.n == src.n ||
        throw(DimensionMismatch("cannot copy iMPS states with different unit-cell lengths"))
    for (destination, source) in ((dst.Γ, src.Γ), (dst.λ, src.λ))
        resize!(destination, length(source))
        map!(copy, destination, source)
    end
    return dst
end

#---------------------------------------------------------------------------------------------------
"""
    iMPS(T, Γs; renormalize=true)

Construct an `iMPS` from a list of local tensors with element type `T`.

Parameters:
- `T`
  Element type used for the stored tensors.
- `Γs`
  Vector of local three-leg tensors, one per site in the unit cell. These are
  interpreted as raw input tensors; they do not need to already satisfy the
  package's canonical convention.

Keyword arguments:
- `renormalize=true`
  If `true`, the constructed state is immediately brought to the package's
  Schmidt-canonical form with [`canonical!`](@ref). If `false`, the tensors are
  stored as given and the Schmidt vectors are initialized as trivial all-ones
  placeholders.

Returns:
- A new [`iMPS`](@ref) with unit-cell length `length(Γs)`.

Notes:
- For normal user-facing construction, leaving `renormalize=true` is strongly
  recommended.
- When `renormalize=false`, the resulting object may not yet satisfy the stored
  right-canonical convention expected by many higher-level routines.

Example:
```julia
Γs = [rand(ComplexF64, 2, 2, 2), rand(ComplexF64, 2, 2, 2)]
psi = iMPS(ComplexF64, Γs; renormalize=true)
```
"""
function iMPS(
    T::DataType,
    Γs::AbstractVector{<:AbstractArray{<:Number, 3}};
    renormalize::Bool=true
)
    n = length(Γs)
    Γ = Array{T}.(Γs)
    λ = [ones(_schmidt_value_type(T), size(Γi, 3)) for Γi in Γs]
    ψ = iMPS(Γ, λ, n)
    return renormalize ? canonical!(ψ) : ψ
end

# Helper to get the appropriate real type for Schmidt values
_schmidt_value_type(::Type{T}) where T = real(T)

# Type-stable override for _support_tol (the generic method in TensorAlgebra.jl
# hard-codes Float64).  This more-specific method takes precedence for real
# Schmidt-value vectors and preserves the element type.
function _support_tol(vals::AbstractVector{S}; atol::Real=ZEROTOL, rtol::Real=sqrt(eps(S))) where {S<:Real}
    mags = abs.(vals)
    scale = isempty(mags) ? zero(S) : maximum(mags)
    return max(S(atol), S(rtol) * max(scale, one(S)))
end
#---------------------------------------------------------------------------------------------------
"""
    iMPS(Γs; renormalize=true)

Construct a complex-valued [`iMPS`](@ref) from a list of local tensors.

This is a convenience wrapper for `iMPS(ComplexF64, Γs; renormalize=...)`.
"""
function iMPS(Γs; renormalize::Bool=true)
    return iMPS(ComplexF64, Γs; renormalize)
end

#---------------------------------------------------------------------------------------------------
# INITIATE MPS
#---------------------------------------------------------------------------------------------------
export rand_iMPS
"""
    rand_iMPS(T, n, d, dim)
    rand_iMPS(n, d, dim)

Generate a random `iMPS` with:
- unit-cell size `n`,
- local Hilbert-space dimension `d`,
- bond dimension `dim`.

Parameters:
- `T`
  Element type of the random tensors in the typed method.
- `n`
  Number of sites in the unit cell.
- `d`
  Local Hilbert-space dimension at each site.
- `dim`
  Initial bond dimension used to sample the random local tensors.

Returns:
- A random [`iMPS`](@ref) already canonicalized with the package's default
  canonicalization settings.

Notes:
- The stored tensors in the returned state satisfy the package convention
  `ψ.Γ[i] = B_i = Γ_i λ_i`.
- The untyped method `rand_iMPS(n, d, dim)` uses `Float64`.

Example:
```julia
psi = rand_iMPS(ComplexF64, 2, 2, 4)
```
"""
function rand_iMPS(
    T::DataType,
    n::Integer,
    d::Integer,
    dim::Integer
)
    return rand_iMPS(default_rng(), T, n, d, dim)
end
rand_iMPS(n, d, dim) = rand_iMPS(Float64, n, d, dim)

"""
    rand_iMPS(rng::AbstractRNG, T, n, d, dim)

Same as `rand_iMPS(T, n, d, dim)` with the tensors drawn from `rng`:
`rand(rng, T, dim, d, dim)` per site, i.e. **uniform** entries (for complex `T`
uniform real and imaginary parts in [0, 1)), then canonicalized. The method
without `rng` uses the default RNG and is unchanged.

This is not the complex Gaussian distribution `randn(rng, ComplexF64, …)` that
some scripts use; to reproduce those seeds draw the tensors yourself and call
`iMPS(T, Γ; renormalize=true)`. For reproducible runs derive one RNG per task
from the task's identity, not from the scheduling order, e.g.
`Xoshiro(hash((grid_point, seed_id)))`:

```julia
using Random
rng = Xoshiro(hash((17, 3)))                                  # grid point 17, seed 3
uniform = rand_iMPS(rng, ComplexF64, 2, 2, 2)                 # this method
gauss = iMPS(ComplexF64, [randn(rng, ComplexF64, 2, 2, 2) for _ in 1:2]; renormalize=true)
```
"""
function rand_iMPS(rng::AbstractRNG, T::DataType, n::Integer, d::Integer, dim::Integer)
    Γ = [rand(rng, T, dim, d, dim) for i=1:n]
    iMPS(T, Γ; renormalize=true)
end

export translate
"""
    translate(ψ, k)

The state translated by `k` sites along the chain, as a new iMPS with
independent arrays: `out.Γ[i] = ψ.Γ[mod1(i - k, n)]` and
`out.λ[i] = ψ.λ[mod1(i - k, n)]` (each stored tensor `B = Γλ` moves with the
Schmidt spectrum of its **right** bond), so the canonical form is kept. The
content of site `j` of `ψ` ends up on site `j + k`; `k` may be negative, and
`translate(ψ, n) == ψ` for a cell of `n` sites.

For the staggered PXP chain, a one-site translation maps the Hamiltonian with
detunings `(μ+δ, μ−δ)` to the one with `(μ−δ, μ+δ)`: at `δ ≠ 0` it is not a
symmetry of a fixed grid point.
"""
function translate(ψ::iMPS, k::Integer)
    n = ψ.n
    idx = [mod1(i - k, n) for i in 1:n]
    return iMPS([copy(ψ.Γ[j]) for j in idx], [copy(ψ.λ[j]) for j in idx], n)
end
#---------------------------------------------------------------------------------------------------
export product_iMPS
"""
    product_iMPS(T, vectors)
    product_iMPS(vectors)

Construct a bond-dimension-1 `iMPS` from a list of local state vectors, one
for each site in the unit cell.

Parameters:
- `T`
  Element type used for the stored tensors in the typed method.
- `vectors`
  Vector of local state vectors, one per site in the unit cell. All vectors are
  assumed to have the same local dimension.

Returns:
- A bond-dimension-1 [`iMPS`](@ref), canonicalized on construction.

Notes:
- This is the easiest way to create simple product states such as N\'eel or
  `Z_2` states.

Example:
```julia
psi = product_iMPS(ComplexF64, [[0, 1], [1, 0], [0, 1], [1, 0]])
```
"""
function product_iMPS(
    T::DataType,
    v::AbstractVector{<:AbstractVector{<:Number}}
)
    !isempty(v) || throw(ArgumentError("vectors must contain at least one local state"))
    n = length(v)
    d = length(v[1])
    d > 0 || throw(ArgumentError("local state vectors must be nonempty"))
    Γ = [zeros(T, 1, d, 1) for i=1:n]
    λ = [ones(_schmidt_value_type(T), 1) for i=1:n]
    for i=1:n
        length(v[i]) == d || throw(ArgumentError("all local state vectors must have the same length"))
        vec = T.(v[i])
        all(isfinite, vec) || throw(ArgumentError("local state vectors must contain only finite values"))
        nrm = norm(vec)
        isfinite(nrm) && nrm > 0 || throw(ArgumentError("local state vectors must be nonzero"))
        Γ[i][1,:,1] .= vec ./ nrm
    end
    return iMPS(Γ, λ, n)
end
#---------------------------------------------------------------------------------------------------
function product_iMPS(v::AbstractVector{<:AbstractVector{<:Number}})
    T = float(promote_type(eltype.(v)...))
    product_iMPS(T, v)
end
#---------------------------------------------------------------------------------------------------
export canonical!

# Allow for the size of every fused prefix, including the final block.
# A large interior virtual bond can make a prefix larger than the full cell.
function _fits_grouped_cell(ψ::iMPS)
    prefix_bytes = float(sizeof(eltype(ψ))) * size(first(ψ.Γ), 1)
    for A in ψ.Γ
        prefix_bytes *= size(A, 2)
        prefix_bytes * size(A, 3) <= 2.0^20 || return false
    end
    return true
end

function _validate_canonical_options(maxdim, cutoff, noninjective::Symbol, symmetry_break::Symbol)
    maxdim isa Integer || throw(ArgumentError("maxdim must be an integer"))
    maxdim > 0 || throw(ArgumentError("maxdim must be positive"))
    cutoff isa Real || throw(ArgumentError("cutoff must be real"))
    isfinite(cutoff) && cutoff >= 0 || throw(ArgumentError("cutoff must be finite and non-negative"))
    noninjective in (:warn, :error, :ignore) ||
        throw(ArgumentError("noninjective must be one of :warn, :error, or :ignore"))
    symmetry_break in (:auto, :none) ||
        throw(ArgumentError("symmetry_break must be one of :auto or :none"))
    return nothing
end

"""
    canonical!(
        ψ;
        maxdim=MAXDIM,
        cutoff=SVDTOL,
        renormalize=true,
        noninjective=:warn,
        symmetry_break=:none,
    )

Bring `ψ` to Schmidt-canonical form in place.

This is the standard normalization step used throughout the package after
applying gates or rebuilding an `iMPS` from raw tensors.

Convention note:
- The package stores right-canonical tensors `B_i = Γ_i λ_i`.
- The Schmidt spectrum on bond `i` is still kept separately as `λ[i]`.
- Calling `ψ[i]` returns the bare Vidal tensor `Γ_i` together with `λ[i]`
  by dividing out the absorbed right Schmidt values.

This routine uses the standard injective canonicalization path, with a
conservative warning/sector-selection policy for likely non-injective inputs.

Parameters:
- `ψ`
  State to canonicalize in place.

Keyword arguments:
- `maxdim=MAXDIM`
  Maximum number of Schmidt values retained on each bond during the internal
  SVD step. This acts as a hard bond-dimension cap.
- `cutoff=SVDTOL`
  Singular values smaller than this threshold are discarded during
  canonicalization.
- `renormalize=true`
  If `true`, renormalize the retained Schmidt values after truncation.
  For a multi-site cell, `renormalize=false` keeps the scale of the retained
  state. With no truncation this is the original norm per cell. The
  one-site path includes a final normalization.
- `noninjective=:warn`
  Policy for likely non-injective or degenerate transfer spectra. Supported
  values are `:warn`, `:error`, and `:ignore`.
- `symmetry_break=:none`
  Do not run the explicit deterministic sector-selection heuristic for likely
  non-injective tensors. Use `:auto` to enable that heuristic for simple
  block-diagonal/GHZ-like tensors.

Returns:
- The same object `ψ`, mutated in place.

Notes:
- The stored tensors after this call satisfy the package convention
  `ψ.Γ[i] = B_i = Γ_i λ_i`.
- If you canonicalize with a small `maxdim` or a large `cutoff`, the resulting
  state is the truncated state.
- Dense cells with any fused prefix above 1 MiB, or whose physical
  dimensions differ, use sitewise transfer contractions and a streaming
  split with the same seam and left-to-right order of SVD cuts.
  The streaming degeneracy diagnostic uses the transfer spectrum on
  small virtual bonds and a diagonal-sector heuristic on larger bonds.
- If filtering full-support transfer metrics would cause premature rank loss,
  dense cells are rebalanced with periodic QR/LQ before applying the cutoff.
- The bare Vidal tensors can be recovered afterwards with `ψ[i]`.

Example:
```julia
psi = rand_iMPS(ComplexF64, 1, 2, 4)
canonical!(psi; maxdim=4, cutoff=1e-12, renormalize=true)
Gamma1, lambda1 = psi[1]
```
"""
function canonical!(
    ψ::iMPS;
    maxdim=MAXDIM,
    cutoff=SVDTOL,
    renormalize=true,
    noninjective::Symbol=:warn,
    symmetry_break::Symbol=:none,
    tol::Union{Nothing,Real}=nothing,
    maxiter::Union{Nothing,Integer}=nothing,
)
    _validate_canonical_options(maxdim, cutoff, noninjective, symmetry_break)
    split = if ψ isa DenseIMPS &&
               (!_fits_grouped_cell(ψ) || any(A -> size(A, 2) != size(ψ.Γ[1], 2), ψ.Γ))
        _schmidt_canonical_streaming
    else
        schmidt_canonical
    end
    function split_cell(tensors, spectra; options...)
        if ψ isa DenseIMPS
            return _split_canonical_cell(split, tensors, spectra; options...)
        end
        return split(tensors, spectra[end]; options...)
    end
    tensors, spectra = split_cell(ψ.Γ, ψ.λ;
        maxdim, cutoff, renormalize, noninjective, symmetry_break, tol, maxiter)
    # Truncation can break the canonical gauge. Run the same split on the
    # truncated state so that the second pass keeps its seam and order.
    if length.(spectra) != length.(ψ.λ)
        # Keep the storage precision of the first pass, as if it had
        # already been assigned to the iMPS.
        tensors = convert(typeof(ψ.Γ), tensors)
        spectra = convert(typeof(ψ.λ), spectra)
        tensors, spectra = split_cell(tensors, spectra;
            maxdim, cutoff, renormalize,
            noninjective=noninjective === :error ? :error : :ignore,
            symmetry_break=:none, tol, maxiter)
    end
    ψ.Γ .= tensors
    ψ.λ .= spectra
    return ψ
end

#---------------------------------------------------------------------------------------------------
# BASIC PROPERTIES
#---------------------------------------------------------------------------------------------------
eltype(::iMPS{ΓT}) where ΓT = eltype(ΓT)
#---------------------------------------------------------------------------------------------------
"""
    ψ[i]

Return the bare Vidal tensor `Γ_i` and Schmidt values `λ[i]` for site `i`.

The stored tensor in `ψ.Γ[i]` is the right-canonical tensor
`B_i = Γ_i λ_i`, so indexing divides out the absorbed right Schmidt
values before returning the local tensor.

Parameters:
- `i`
  Site index inside the periodic unit cell. Indices are wrapped periodically, so
  values outside `1:ψ.n` are reduced modulo the unit-cell length.

Returns:
- `(Γ_i, λ_i)` where `Γ_i` is the bare Vidal tensor on site `i` and `λ_i` is
  the Schmidt spectrum on the bond to its right.

Notes:
- This allocates a copy of the stored tensor before dividing out the absorbed
  Schmidt values.
- Use `ψ.Γ[i]` directly if you want the stored right-canonical tensor instead.
"""
function getindex(mps::DenseIMPS{T,S}, i::Integer) where {T,S}
    i = mod(i-1, mps.n) + 1
    Γ = copy(mps.Γ[i])
    λ_internal = mps.λ[i]
    # Divide out the right Schmidt values in-place, avoiding the allocation
    # of a full reciprocal vector. Use rtol = 0 (only the absolute ZEROTOL
    # cuts in) so that small-but-physical Schmidt values are inverted, not
    # zeroed: a state with λ = [1.0, 1e-9] should still produce a Vidal Γ
    # with the second mode intact. If your state has noise-level Schmidt
    # values that you want dropped, recanonicalize with a tighter `cutoff`
    # first rather than relying on getindex to filter.
    β = size(Γ, 3)
    Γ_reshaped = reshape(Γ, :, β)
    tol = _support_tol(λ_internal; atol=ZEROTOL, rtol=zero(S))
    for j in 1:β
        scale = abs(λ_internal[j]) > tol ? inv(λ_internal[j]) : zero(S)
        @inbounds Γ_reshaped[:, j] .*= scale
    end
    # Return a copy of the Schmidt vector so callers cannot accidentally mutate
    # the iMPS's internal state.
    Γ, copy(λ_internal)
end
#---------------------------------------------------------------------------------------------------
export mps_promote_type
"""
    mps_promote_type(T, mps)

Rebuild an `iMPS` with local tensors converted to element type `T`.

Parameters:
- `T`
  Target element type for the local tensors.
- `mps`
  Input state to convert.

Returns:
- A new [`iMPS`](@ref) whose local tensors have element type `T`.

Notes:
- The Schmidt spectra are reused unchanged.
- The element type of an `iMPS` is fixed at construction, so in-place routines
  like [`applygate!`](@ref) cannot promote a real state to complex. Use this
  to convert a state before real-time evolution, e.g.
  `psi = mps_promote_type(ComplexF64, psi)`.
"""
function mps_promote_type(
    T::DataType,
    mps::iMPS
)
    Γ_new = Array{T}.(mps.Γ)
    λ_new = [copy(s) for s in mps.λ]
    iMPS(Γ_new, λ_new, mps.n)
end
#---------------------------------------------------------------------------------------------------
"""
    ent_S(ψ, i)

Return the bipartite entanglement entropy across bond `i`.

Parameters:
- `ψ`
  Input state.
- `i`
  Bond index, wrapped periodically onto the unit cell.

Returns:
- The von Neumann entanglement entropy computed from `ψ.λ[i].^2`.

Notes:
- This uses the Schmidt spectrum stored in the canonical form. It is therefore
  most meaningful after the state has been canonicalized.

Example:
```julia
psi = rand_iMPS(ComplexF64, 2, 2, 4)
S = ent_S(psi, 1)
```
"""
function ent_S(mps::iMPS, i::Integer)
    j = mod(i-1, mps.n) + 1
    ρ = mps.λ[j] .^ 2
    entanglement_entropy(ρ)
end
#---------------------------------------------------------------------------------------------------
"""
    expect(ψ, O, i, j)

Expectation value of the local operator `O` acting on the contiguous region
from site `i` to site `j` inside the periodic unit cell of `ψ`.

The contraction is performed directly with the stored tensors
`B_i = Γ_i λ_i`.

Parameters:
- `ψ`
  Input state.
- `O`
  Dense local operator acting on the contiguous block from site `i` to site
  `j`. Its matrix dimension must match the local Hilbert-space dimension raised
  to the block length.
- `i`, `j`
  Start and end sites of the support inside the unit cell. If `j < i`, the
  support is interpreted with periodic wraparound.

Returns:
- The real expectation value of `O` in the state `ψ`.

Notes:
- This routine works directly with the stored right-canonical tensors rather
  than reconstructing bare Vidal tensors.
- The operator must act on a contiguous region matching the chosen interval.

Example:
```julia
psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
Z = [1 0; 0 -1]
val = expect(psi, kron(Z, Z), 1, 2)
```
"""
function expect(ψ::iMPS, O::AbstractMatrix, i::Integer, j::Integer)
    # Wrap the site indices periodically, exactly as applygate! does, so e.g.
    # expect(ψ, h, n, n + 1) measures the wraparound bond instead of throwing.
    i0, j0 = _normalize_gate_sites(ψ, i, j)
    inds = _gate_indices(ψ, i0, j0)
    # Same boundary conversion as applygate!: user operators follow the
    # documented kron convention (leftmost site ↔ leftmost factor), while the
    # fused-leg contraction puts the leftmost site's index fastest.
    O_int = _operator_to_internal(O, Int[size(ψ.Γ[k], 2) for k in inds])
    return _expect_internal(ψ, O_int, inds)
end

function _expect_internal(ψ::iMPS, O, inds)
    λl = ψ.λ[mod1(first(inds) - 1, ψ.n)]
    return real(ocontract(ψ.Γ[inds], O, λl))
end

function _mean_local_expectation(ψ, observables)
    value = 0.0
    for (O, inds) in observables
        value += _expect_internal(ψ, O, inds)
    end
    return value / ψ.n
end


#---------------------------------------------------------------------------------------------------
# MANIPULATION
#---------------------------------------------------------------------------------------------------
"""
    conj(mps)

Complex-conjugate an `iMPS`.

Parameters:
- `mps`
  Input state.

Returns:
- A new [`iMPS`](@ref) whose stored local tensors are complex conjugated.

Notes:
- The Schmidt spectra are copied unchanged because they are stored as real
  vectors.
"""
function conj(mps::iMPS)
    # conj.(B) rather than conj(B): for real element types Base.conj on an
    # array is the identity and would alias the input state's storage, so
    # later in-place gates on the "copy" would silently mutate the original.
    Γ_new = [conj.(B) for B in mps.Γ]
    λ_new = [copy(s) for s in mps.λ]
    iMPS(Γ_new, λ_new, mps.n)
end

#---------------------------------------------------------------------------------------------------
"""
    gtrm(mps1, mps2)

General transfer matrix between two `iMPS` objects.

If `mps1` and `mps2` have a common unit-cell length `n`, this returns the
unit-cell transfer matrix

`E_cell(mps1, mps2) = E_1 * E_2 * ... * E_n`,

where each `E_i` is the local mixed transfer matrix built from the stored local
tensors `mps1.Γ[i]` and `mps2.Γ[i]`.

This is a thin convenience wrapper for `gtrm(mps1.Γ, mps2.Γ)`.

Notes:
- The dominant eigenvalue of this unit-cell transfer matrix is the quantity used
  by [`inner_product`](@ref) to define the overlap per unit cell.
"""
gtrm(mps1::iMPS, mps2::iMPS) = gtrm(mps1.Γ, mps2.Γ)

function apply_chain_transfer(
    ψ1::iMPS{<:AbstractArray{<:Number, 3}},
    ψ2::iMPS{<:AbstractArray{<:Number, 3}},
    ρ::AbstractMatrix;
    dir::Symbol=:r,
)
    return apply_chain_transfer(ψ1.Γ, ψ2.Γ, ρ; dir)
end

function apply_chain_transfer(
    ψ::iMPS{<:AbstractArray{<:Number, 3}}, ρ::AbstractMatrix; dir::Symbol=:r
)
    return apply_chain_transfer(ψ, ψ, ρ; dir)
end
