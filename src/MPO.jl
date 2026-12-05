#---------------------------------------------------------------------------------------------------
# INFINITE MPO
#---------------------------------------------------------------------------------------------------
export iMPO, bonddims, layer_mpo, check_commuting, compress_mpo, mpo_multiply
export apply!, trotter_mpos, truncate!, energy_fix!, constraint_leakage, MPOAnnihilationError

"""
    CanonicalFormError

Thrown when the QR/LQ iteration that restores the canonical form after an MPO
application (or for a projected state) does not converge, typically for states
with a very long correlation length, or when the solver cannot resolve whether
an MPO output at the roundoff scale is zero.
"""
struct CanonicalFormError <: Exception
    msg::String
end
Base.showerror(io::IO, e::CanonicalFormError) = print(io, "CanonicalFormError: ", e.msg)
export CanonicalFormError

"""
    MPOAnnihilationError

Thrown by [`apply!`](@ref) (and the MPO [`evolve!`](@ref)) when the MPO maps the
state to zero, i.e. to a norm per cell at the roundoff level of the contraction. The state passed to `apply!` is left unchanged. A search can catch this
type to tell "candidate excluded by a projector" apart from a solver failure.
"""
struct MPOAnnihilationError <: Exception
    msg::String
end
Base.showerror(io::IO, e::MPOAnnihilationError) = print(io, "MPOAnnihilationError: ", e.msg)

"""Default relative singular-value cutoff used when splitting gates into MPOs."""
const MPO_CUTOFF::Float64 = 1e-14

"""
    ControlledCenter

Structure of a two-site-cell layer of three-site gates whose outer sites are
controls: every gate on `(control, center, control)` has the form
`G = Σ_{a,b} |a⟩⟨a| ⊗ M[:, :, a, b] ⊗ |b⟩⟨b|`, i.e. it is diagonal in the two
outer occupations. Examples are PXP gates `exp(-i dt (P X P + c n))`, with or
without the blockade projector `P3` folded in, and their imaginary-time
versions. [`layer_mpo`](@ref) detects this structure and stores it in the
[`iMPO`](@ref); [`apply!`](@ref) then uses a sector-resolved update (see the
"Layer MPOs" manual page). `source` is the original local block when the
input gate was exactly diagonal in its controls.
"""
struct ControlledCenter
    control::Int
    center::Int
    M::Array{ComplexF64,4}     # M[s_out, s_in, a, b]
    source::Union{Nothing,Array{ComplexF64,4}}
end
ControlledCenter(control, center, M) = ControlledCenter(control, center, M, nothing)

"""
    iMPO{T}

Infinite matrix-product operator with a periodic unit cell of `n` sites.

Fields:
- `W::Vector{Array{T,4}}`
  One tensor per unit-cell site, indexed `W[i][l, o, s, r]`: left bond `l`,
  output (bra) physical index `o`, input (ket) physical index `s`, right bond
  `r`. Shape `(Dl, d_out, d_in, Dr)`. The bond to the right of site `i` must
  match the bond to the left of site `i + 1`, with periodic wraparound.
- `n::Int`
  Unit-cell length.

Indexing `W[i]` returns the tensor of site `mod1(i, n)`. The operator acts on
an iMPS whose unit cell is a multiple of `n`; see [`apply!`](@ref).

Construct from a list of tensors with `iMPO(Ws)`, or from commuting local gates
with [`layer_mpo`](@ref) and [`trotter_mpos`](@ref). `A * B` is the operator
product (`B` acts first); see [`mpo_multiply`](@ref).

Example:
```julia
X = ComplexF64[0 1; 1 0]
W = iMPO([reshape(X, 1, 2, 2, 1)])   # the product operator ⊗_j X_j
bonddims(W)                          # [1]
```
"""
struct iMPO{T<:Number}
    W::Vector{Array{T,4}}
    n::Int
    # Optional layer structure retained from construction (`nothing` for general MPOs,
    # products and compressed MPOs). Only used to select a faster, equivalent update.
    structure::Union{Nothing,ControlledCenter}
    # Copy of the tensors the structure was derived from. The structure is used only while
    # `W` still equals it, so editing tensors through `W[i]` disables the fast path.
    snapshot::Vector{Array{T,4}}

    function iMPO(W::Vector{Array{T,4}}, n::Integer,
                  structure::Union{Nothing,ControlledCenter}=nothing) where {T<:Number}
        n > 0 || throw(ArgumentError("iMPO unit-cell length n must be positive (got $n)"))
        length(W) == n || throw(ArgumentError("iMPO: length(W) = $(length(W)) but n = $n"))
        for i in 1:n
            j = mod1(i + 1, n)
            size(W[i], 4) == size(W[j], 1) || throw(DimensionMismatch(
                "iMPO bond $i: size(W[$i], 4) = $(size(W[i], 4)) but " *
                "size(W[$j], 1) = $(size(W[j], 1))"))
            all(isfinite, W[i]) || throw(ArgumentError("iMPO tensor W[$i] contains non-finite values"))
        end
        snapshot = isnothing(structure) ? Array{T,4}[] : [copy(A) for A in W]
        return new{T}(W, Int(n), structure, snapshot)
    end
end

function iMPO(Ws::AbstractVector{<:AbstractArray{<:Number,4}})
    isempty(Ws) && throw(ArgumentError("iMPO needs at least one tensor"))
    T = mapreduce(eltype, promote_type, Ws)
    return iMPO([Array{T,4}(A) for A in Ws], length(Ws))
end

Base.eltype(::iMPO{T}) where {T} = T
Base.length(W::iMPO) = W.n
Base.getindex(W::iMPO, i::Integer) = W.W[mod1(i, W.n)]
Base.copy(W::iMPO) = iMPO([copy(A) for A in W.W], W.n, _valid_structure(W))

# The stored structure if it still describes the tensors (no edit since construction).
_valid_structure(W::iMPO) =
    !isnothing(W.structure) && W.W == W.snapshot ? W.structure : nothing

"""
    bonddims(W::iMPO)

Bond dimensions of `W`; entry `i` is the bond to the right of site `i`.
"""
bonddims(W::iMPO) = [size(A, 4) for A in W.W]

function Base.show(io::IO, W::iMPO{T}) where {T}
    print(io, "iMPO{$T}(n=$(W.n), d=$([size(A, 3) for A in W.W]), bonddims=$(bonddims(W)))")
end

# The site tensors over `m` sites, cycling through the cell.
_tiled_tensors(W::iMPO, m::Integer) = [W[i] for i in 1:m]

#---------------------------------------------------------------------------------------------------
# Supports longer than the cell
#---------------------------------------------------------------------------------------------------
"""
    _term_support(i, j, n)

Absolute support `(i, j)` with `i ≤ j` and `i ∈ 1:n` of a local term.

Convention (used by [`layer_mpo`](@ref), [`trotter_mpos`](@ref),
[`check_commuting`](@ref) and the site-dependent [`energy_density`](@ref)):
`(i, j)` with `i ≤ j` denotes the chain sites `i, i+1, …, j`, which may be
more sites than the unit cell holds; site `k` is unit-cell site `mod1(k, n)`.
The term is repeated with period `n`. The legacy wraparound form `j < i` of
`trotter_gates` is accepted and means `j + n` (for example `(4, 1)` in a
four-site cell is the pair of sites 4 and 5).
"""
function _term_support(i::Integer, j::Integer, n::Integer)
    n > 0 || throw(ArgumentError("unit-cell length must be positive"))
    j < i && (j += n * cld(i - j, n))
    shift = fld(i - 1, n) * n
    return Int(i - shift), Int(j - shift)
end

function _term_support(i::Integer, j::Integer, ::Nothing)
    i <= j || throw(ArgumentError("without n, supports must satisfy i ≤ j (got ($i, $j))"))
    return Int(i), Int(j)
end

function _support_span(G::AbstractMatrix, i::Integer, j::Integer, n, d)
    size(G, 1) == size(G, 2) || throw(ArgumentError("local operators must be square"))
    a, b = _term_support(i, j, n)
    L = b - a + 1
    D = size(G, 1)
    dd = isnothing(d) ? round(Int, D^(1 / L)) : Int(d)
    dd^L == D || throw(ArgumentError(
        "operator of size $D cannot act on the $L sites $i:$j" *
        (isnothing(d) ? "" : " of local dimension $dd") *
        (isnothing(n) ? "" : ". Supports longer than the cell are written with i ≤ j, " *
         "e.g. (2, 4) for three sites of a two-site cell")))
    return a, b, L, dd
end

# Parse each term once and retain absolute support until a site is placed
# into the periodic MPO cell.
function _layer_supports(terms, n, d)
    supports = UnitRange{Int}[]
    sizehint!(supports, length(terms))
    for (G, i, j) in terms
        a, b, _, localdim = _support_span(G, i, j, n, d)
        d = localdim
        push!(supports, a:b)
    end
    return supports, d
end

function _crossing_conflict(supports, n)
    crossing = zeros(Int, n)
    for (g, support) in enumerate(supports), site in first(support):last(support)-1
        bond = mod1(site, n)
        previous = crossing[bond]
        iszero(previous) || return (; bond, previous, gate=g)
        crossing[bond] = g
    end
    return nothing
end

#---------------------------------------------------------------------------------------------------
# Commutation check
#---------------------------------------------------------------------------------------------------
# Embed G (kron convention) acting on sites a:b into the interval lo:hi.
function _embed(G::AbstractMatrix, a, b, lo, hi, d)
    left = d^(a - lo)
    right = d^(hi - b)
    M = Matrix(G)
    left > 1 && (M = kron(Matrix{eltype(M)}(I, left, left), M))
    right > 1 && (M = kron(M, Matrix{eltype(M)}(I, right, right)))
    return M
end

"""
    check_commuting(layer; n=nothing, atol=1e-12, d=nothing)

Check numerically that the overlapping gates of `layer` commute, and throw an
`ArgumentError` naming the first offending pair otherwise. Returns `true`.

`layer` is a list of `(G, i, j)` tuples. Supports follow the convention of
[`layer_mpo`](@ref): `i ≤ j` are chain sites, possibly more than one cell.
With `n` given, the layer is treated as periodic with period `n`, and every
translate of every gate is tested against every overlapping translate
(including a gate against its own translates). Without `n`, only the listed
gates are compared, at the listed positions.

The test is `‖AB − BA‖ ≤ atol · ‖A‖ · ‖B‖` (Frobenius norms) on the union of
the two supports. Gates that do not overlap always commute.

Example:
```julia
n = [0 0; 0 1]; X = [0 1; 1 0]
check_commuting([(kron(n, X), 1, 2), (kron(n, X), 2, 3)])  # throws: X and n meet on site 2
```
"""
function check_commuting(layer; n::Union{Nothing,Integer}=nothing, atol::Real=1e-12,
                         d::Union{Nothing,Integer}=nothing)
    terms = collect(layer)
    isempty(terms) && return true
    supports, dd = _layer_supports(terms, n, d)
    return _check_commuting(terms, supports, n, dd, atol)
end

function _check_commuting(terms, supports, n, dd, atol=1e-12)
    period = isnothing(n) ? 0 : Int(n)
    for p in eachindex(terms), q in p:length(terms)
        ap, bp = first(supports[p]), last(supports[p])
        aq, bq = first(supports[q]), last(supports[q])
        # Only visit translates that can overlap p. With no period, visit
        # the listed position once.
        translates = period == 0 ? (0:0) : (cld(ap - bq, period):fld(bp - aq, period))
        for k in translates
            p == q && k == 0 && continue
            s = k * period
            a2, b2 = aq + s, bq + s
            max(ap, a2) <= min(bp, b2) || continue
            lo, hi = min(ap, a2), max(bp, b2)
            A = _embed(terms[p][1], ap, bp, lo, hi, dd)
            B = _embed(terms[q][1], a2, b2, lo, hi, dd)
            err = norm(A * B - B * A)
            err <= atol * norm(A) * norm(B) || throw(ArgumentError(
                "gates $p (sites $ap:$bp) and $q (sites $a2:$b2) do not commute " *
                "(‖[A, B]‖ = $err). layer_mpo requires overlapping gates of a layer to commute; " *
                "put them in different layers"))
        end
    end
    return true
end

#---------------------------------------------------------------------------------------------------
# Gate → MPO
#---------------------------------------------------------------------------------------------------
# Operator Schmidt decomposition of an L-site gate (kron convention) into L
# tensors (Dl, d, d, Dr), cutting every internal bond by an SVD and dropping
# singular values below `cutoff` times the largest one on that cut.
function _gate_mpo_pieces(G::AbstractMatrix, d::Integer, L::Integer, cutoff::Real)
    T = promote_type(eltype(G), Float64)
    M = Matrix{T}(G)
    L == 1 && return [reshape(Matrix{T}(M), 1, d, d, 1)]
    # reshape gives indices (o_L, …, o_1, i_L, …, i_1); reorder to (o_1, i_1, …, o_L, i_L)
    tensor = reshape(M, ntuple(_ -> d, 2L))
    perm = Int[]
    for p in 1:L
        push!(perm, L - p + 1, 2L - p + 1)
    end
    rest = reshape(permutedims(tensor, perm), d * d, :)
    pieces = Vector{Array{T,4}}(undef, L)
    Dl = 1
    for p in 1:L-1
        F = svd(reshape(rest, Dl * d * d, :))
        smax = isempty(F.S) ? zero(real(T)) : F.S[1]
        k = max(1, count(>(cutoff * smax), F.S))
        pieces[p] = reshape(F.U[:, 1:k], Dl, d, d, k)
        rest = F.S[1:k] .* F.Vt[1:k, :]
        Dl = k
    end
    pieces[L] = reshape(rest, Dl, d, d, 1)
    return pieces
end

# Inverse of `_gate_mpo_pieces`: the L-site operator (kron convention) the pieces represent.
function _contract_pieces(pieces, d)
    L = length(pieces)
    acc = reshape(pieces[1], d * d, size(pieces[1], 4))          # (o1 i1, r)
    for p in 2:L
        A = pieces[p]
        acc = reshape(acc * reshape(A, size(A, 1), :), :, size(A, 4))   # ((o i)_1..p, r)
    end
    t = reshape(acc, ntuple(_ -> d, 2L))                         # (o1, i1, o2, i2, …)
    perm = vcat([2(L - p) - 1 for p in 0:L-1], [2(L - p) for p in 0:L-1])
    return reshape(permutedims(t, perm), d^L, d^L)
end

# W_new = P ∘ W (P acts after W); bonds fuse as (bond of W) fastest.
function _compose_site(P::AbstractArray{<:Number,4}, W::AbstractArray{<:Number,4})
    @tensor C[lw, lp, o, i, rw, rp] := P[lp, o, m, rp] * W[lw, m, i, rw]
    s = size(C)
    return reshape(C, s[1] * s[2], s[3], s[4], s[5] * s[6])
end

"""
    layer_mpo(layer, n; cutoff=1e-14, check=true, d=nothing, structured=true)

Build the exact infinite MPO of one commuting layer of local gates, repeated
with period `n`.

`layer` is a list of `(G, i, j)` tuples, as in a layer of
[`trotter_gates`](@ref): a dense gate `G` (in the `kron` convention, leftmost
site = leftmost factor) on the contiguous sites `i..j`.

Support convention:
- `(i, j)` with `i ≤ j` are chain sites `i, i+1, …, j`, and site `k` lives on
  unit-cell site `mod1(k, n)`. A support may be longer than the cell: in a
  two-site cell, the three-site term centred on site 1 is `(2, 4)` (sites
  2, 1, 2 of the cell) and the one centred on site 2 is `(1, 3)`. In general
  a term of span `L` centred on `c` is `(c - (L-1)÷2, c + L÷2)`; any shift by
  a multiple of `n` names the same term.
- `j < i` is the legacy wraparound of `trotter_gates` and means `j + n`.
- The gate size must equal `d^L` with `L = j - i + 1` (checked).

Precondition (the supported case):
- Gates may overlap, including a gate with its own translates by `n`, but only
  on sites where they commute. `check=true` verifies this with
  [`check_commuting`](@ref) and throws otherwise.
- Each bond of the cell is crossed by at most one gate (counting translates).
  This also bounds the span by `n + 1`. A violation throws an `ArgumentError`.

Method: each gate is split by an operator Schmidt decomposition (an SVD
across each internal bond, dropping singular values below `cutoff` times the
largest on that cut). Where gate pieces share a site, their single-site
operators are multiplied in layer order (the first listed gate acts first).
Bonds that no gate crosses get bond dimension 1. Since every bond is crossed
by one gate, the MPO bond dimension equals the operator Schmidt rank of that
gate across that bond, and the MPO equals the product of all gates exactly
(up to the dropped singular values).

Returns an [`iMPO`](@ref) with cell length `n`.

Structure: with `structured=true`, a layer of one three-site gate on a
two-site cell (local dimension 2) that is diagonal in its two outer sites —
PXP-type gates, with or without a folded blockade projector, real or imaginary
time — is recorded as a `ControlledCenter` in the returned MPO.
[`apply!`](@ref) then uses an equivalent sector-resolved update (much faster
for PXP); all other layers, and `structured=false`, use the generic update.

Example (PXP: each gate flips the centre only if both neighbours are empty, so
the operator Schmidt rank is 2 on every bond):
```julia
X = [0 1; 1 0]; P = [1 0; 0 0]
U = exp(-0.1im * kron(P, X, P))
W = layer_mpo([(U, 2, 4)], 2)   # gates centred on the odd sites of a 2-site cell
bonddims(W)                     # [2, 2]
```
"""
function layer_mpo(layer, n::Integer; cutoff::Real=MPO_CUTOFF, check::Bool=true,
                   d::Union{Nothing,Integer}=nothing, structured::Bool=true)
    n > 0 || throw(ArgumentError("unit-cell length n must be positive"))
    isfinite(cutoff) && cutoff >= 0 || throw(ArgumentError("cutoff must be finite and non-negative"))
    terms = collect(layer)
    isempty(terms) && throw(ArgumentError("layer_mpo needs at least one gate"))
    supports, dd = _layer_supports(terms, n, d)
    check && _check_commuting(terms, supports, n, dd)
    conflict = _crossing_conflict(supports, n)
    isnothing(conflict) || throw(ArgumentError(
        "bond $(conflict.bond) of the cell is crossed by gate $(conflict.previous) and by " *
        "gate $(conflict.gate) (or by two translates of one gate). layer_mpo supports at most " *
        "one gate across each bond; split the layer, or use a larger cell n"))

    T = mapreduce(t -> eltype(t[1]), promote_type, terms)
    T = promote_type(T, Float64)
    pieces = Vector{Vector{Array{T,4}}}(undef, length(terms))
    at_site = [Tuple{Int,Int}[] for _ in 1:n]
    for (g, support) in enumerate(supports)
        pieces[g] = [Array{T,4}(A) for A in _gate_mpo_pieces(terms[g][1], dd, length(support), cutoff)]
        for (p, site) in enumerate(support)
            push!(at_site[mod1(site, n)], (g, p))
        end
    end

    W = Vector{Array{T,4}}(undef, n)
    for c in 1:n
        # Layer order: earlier gates act first. Among the pieces of one gate on
        # a site (span n + 1), the left translate's piece acts first.
        order = sort(at_site[c]; by=gp -> (gp[1], -gp[2]))
        site = reshape(Matrix{T}(I, dd, dd), 1, dd, dd, 1)
        for (g, p) in order
            site = _compose_site(pieces[g][p], site)
        end
        W[c] = site
    end
    structure = nothing
    if structured && n == dd == 2 && length(terms) == 1 && length(only(supports)) == 3
        site = first(only(supports))
        source = _detect_controlled_center(terms[1][1], site; tolerance=0.0)
        if !isnothing(source)
            # Read the structure from what was stored after the cutoff.
            stored = _detect_controlled_center(_contract_pieces(pieces[1], dd), site)
            isnothing(stored) ||
                (structure = ControlledCenter(stored.control, stored.center, stored.M, source.M))
        end
    end
    return iMPO(W, n, structure)
end

#---------------------------------------------------------------------------------------------------
# MPO algebra
#---------------------------------------------------------------------------------------------------
"""
    compress_mpo(W; cutoff=1e-14, orth_tol=nothing)

Remove redundant bond dimension from an [`iMPO`](@ref).

`W` is treated as an iMPS in operator space (physical leg `d_out · d_in`) and
brought to canonical form; operator Schmidt values below `cutoff` (relative to
a unit Hilbert-Schmidt norm per cell) are dropped. The complex scale per cell
is restored afterwards, so the result represents the same operator, not just
the same operator up to normalization. If no bond shrinks, `W` itself is
returned unchanged.

Use `orth_tol` to set the canonicalization tolerance as in [`truncate!`](@ref).
This is meant for exact (lossless up to `cutoff`) compression, e.g. after a
product of MPOs. It assumes the operator, viewed as a state, is injective.
"""
function compress_mpo(W::iMPO; cutoff::Real=MPO_CUTOFF, orth_tol::Union{Nothing,Real}=nothing)
    _validate_orth_tol(orth_tol)
    all(==(1), bonddims(W)) && return W
    T = promote_type(eltype(W), Float64)
    dims = [(size(A, 2), size(A, 3)) for A in W.W]
    Γs = [reshape(Array{T}(A), size(A, 1), size(A, 2) * size(A, 3), size(A, 4)) for A in W.W]
    ψ = iMPS(copy(Γs), [ones(real(T), size(A, 3)) for A in Γs], W.n)
    _canonical_truncate!(ψ; maxdim=typemax(Int), cutoff, truncerr=0.0, renormalize=true, orth_tol)
    newdims = [length(λ) for λ in ψ.λ]
    all(newdims .>= bonddims(W)) && return W
    z = _dominant_chain_eigenvalue(ψ.Γ, Γs; dense_threshold=0, dense_size=64, tol=1e-14)
    # Keep the input operator if its scale could not be recovered.
    isfinite(z) && !iszero(z) || return W
    out = [reshape(Array{T}(ψ.Γ[i]), size(ψ.Γ[i], 1), dims[i]..., size(ψ.Γ[i], 3)) for i in 1:W.n]
    out[1] .*= T <: Real ? real(z) : z
    return iMPO(out, W.n)
end

"""
    mpo_multiply(A, B; compress=true, cutoff=1e-14, orth_tol=nothing)
    A * B

Operator product `A · B` of two [`iMPO`](@ref)s (`B` acts first). The result
has cell length `lcm(A.n, B.n)` and bond dimensions multiply. With
`compress=true` (the default, also used by `*`) the product is passed through
[`compress_mpo`](@ref) at the stated `cutoff` and `orth_tol`, which for instance turns
`U_A(dt/2) * U_A(dt/2)` back into a bond-dimension-2 representation of
`U_A(dt)`.
"""
function mpo_multiply(A::iMPO, B::iMPO; compress::Bool=true, cutoff::Real=MPO_CUTOFF,
                      orth_tol::Union{Nothing,Real}=nothing)
    m = lcm(A.n, B.n)
    W = Vector{Array{promote_type(eltype(A), eltype(B)),4}}(undef, m)
    for i in 1:m
        size(A[i], 3) == size(B[i], 2) || throw(DimensionMismatch(
            "site $i: A has input dimension $(size(A[i], 3)) but B has output dimension $(size(B[i], 2))"))
        W[i] = _compose_site(A[i], B[i])
    end
    P = iMPO(W, m)
    return compress ? compress_mpo(P; cutoff, orth_tol) : P
end

Base.:*(A::iMPO, B::iMPO) = mpo_multiply(A, B)

#---------------------------------------------------------------------------------------------------
# Truncation in canonical form
#---------------------------------------------------------------------------------------------------
function _validate_mpo_truncation(maxdim, cutoff, truncerr)
    maxdim isa Integer && maxdim > 0 || throw(ArgumentError("maxdim must be a positive integer"))
    isfinite(cutoff) && cutoff >= 0 || throw(ArgumentError("cutoff must be finite and non-negative"))
    isfinite(truncerr) && truncerr >= 0 || throw(ArgumentError("truncerr must be finite and non-negative"))
    return nothing
end

function _validate_orth_tol(orth_tol)
    isnothing(orth_tol) || (isfinite(orth_tol) && orth_tol > 0) ||
        throw(ArgumentError("orth_tol must be finite and positive"))
    return nothing
end

#---------------------------------------------------------------------------------------------------
# Single-layer canonical form (Vanderstraeten, Haegeman, Verstraete, SciPost Phys. Lect. Notes 7
# (2019), Sec. 2.3, Algorithms 1 and 2)
#---------------------------------------------------------------------------------------------------
# `canonical!` follows Orús and Vidal (PRB 78, 155117): it solves for the transfer fixed points
# l, r and takes their square roots. Their eigenvalues are squared Schmidt values, so precision
# drops to min(√ε, ε/√η) for Schmidt weights η, and the inverses of the square roots leave
# tensors that violate orthonormality at the same order. After an MPO application the small
# values matter. The single-layer route never forms l or r: it iterates (A_L, L) ← QRPos(L A)
# around the cell until the seam factor L is stationary (unique by the positive diagonal),
# accelerated by an Arnoldi step on the mixed transfer map, then does the same from the left
# on the right-isometric chain and diagonalizes the bond centers by SVD.
#
# Bonds produced by an MPO often carry exact null directions. A zero pivot makes the QR
# factor non-unique, so they are removed first by an exact re-representation of the cell:
# a rank-revealing SVD sweep writes the cell as C₀ B₁⋯Bₙ (or A₁⋯Aₙ D₀), and absorbing the seam
# factor into the cell gives a cell with reduced bonds for the same infinite state. Sweeps
# alternate direction until no bond shrinks.

const _ORTH_TOL = 1e-13
const _ORTH_MAXITER = 2000
# The default targets _ORTH_TOL but allows a roundoff floor on slow or stalled sweeps.
# An explicit orth_tol is always enforced on the final sweep.
const _ORTH_STALL = 25
const _ORTH_FLOOR = 1e-10

# Convergence bookkeeping: returns (done, best, since_best).
function _orth_progress(δ, best, since, orth_tol)
    δ <= something(orth_tol, _ORTH_TOL) && return true, δ, 0
    δ < best && return false, δ, 0
    since += 1
    return isnothing(orth_tol) && since >= _ORTH_STALL && δ <= _ORTH_FLOOR, best, since
end

function _check_orth_convergence(δ, orth_tol, maxiter, side)
    limit = something(orth_tol, _ORTH_FLOOR)
    δ <= limit || throw(CanonicalFormError(
        "canonical form: $side orthonormalization did not converge in $maxiter sweeps " *
        "(residual $δ exceeds tolerance $limit)"))
    return nothing
end

# Phases making the diagonal of a triangular factor real and non-negative. A pivot at the
# roundoff level gets phase 1, so null directions do not stop the iteration.
function _pivot_phases(T::AbstractMatrix)
    tiny = 100 * eps(real(eltype(T))) * max(norm(T), floatmin(real(eltype(T))))
    return [begin
        pivot = T[i, i]
        magnitude = abs(pivot)
        magnitude > tiny ? pivot / magnitude : one(pivot)
    end for i in 1:min(size(T)...)]
end

# A fixed-space sweep requires every pivot to be resolved. Normalize the
# carry here so the scale is measured before changing phases.
function _phase_triangular!(T, orient, fixed)
    if fixed
        ph, scale = _qr_phases(T)
        T .*= orient(conj.(ph)) ./ scale
        return ph, scale
    end
    ph = _pivot_phases(T)
    T .*= conj.(orient(ph))
    return ph, nothing
end

# Keep the Householder data separate from the triangular factor so a sweep
# can defer materializing the thin isometry until it needs the tensor.
function _phased_lq!(M::AbstractMatrix, fixed=false)
    F = lq!(M)
    # Base's dense factorization already copies out the triangular part.
    L = F isa LinearAlgebra.LQ && F.factors isa Matrix ? F.L : Matrix(F.L)
    ph, scale = _phase_triangular!(L, transpose, fixed)
    return L, (F, ph), scale
end

function _lq_isometry((F, ph))
    Q = Matrix(F.Q)
    Q .*= ph
    return Q
end

function _phased_qr!(M::AbstractMatrix, fixed=false)
    F = qr!(M)
    R = F isa Union{LinearAlgebra.QR,LinearAlgebra.QRCompactWY} && F.factors isa Matrix ?
        F.R : Matrix(F.R)
    ph, scale = _phase_triangular!(R, identity, fixed)
    return R, (F, ph), scale
end

function _qr_isometry((F, ph))
    Q = Matrix(F.Q)
    Q .*= transpose(ph)
    return Q
end

const _NULL_RTOL = 1e-14

function _revealing_svd(M::AbstractMatrix, rtol)
    F = try
        svd(M)
    catch err
        err isa LAPACKException || rethrow()
        svd(M; alg=LinearAlgebra.QRIteration())
    end
    k = max(1, count(>(rtol * F.S[1]), F.S))
    return F.U[:, 1:k], F.S[1:k], F.Vt[1:k, :]
end

function _checked_norm(S)
    nrm = norm(S)
    isfinite(nrm) || throw(ArgumentError("canonical form: non-finite tensor entries"))
    nrm > 0 || throw(MPOAnnihilationError("the state has zero norm (the MPO annihilates it)"))
    return nrm
end

# One rank-revealing sweep, then the seam factor is absorbed into the cell. Returns the new
# cell and the log of the scale removed.
function _reduce_sweep(A, dir::Symbol, rtol)
    n = length(A)
    A = copy(A)
    logc = 0.0
    if dir === :right
        χ = size(A[n], 3)
        C = Matrix{eltype(A[1])}(I, χ, χ)
        for i in n:-1:1
            l, d, r = size(A[i])
            U, S, Vt = _revealing_svd(reshape(reshape(A[i], l * d, r) * C, l, :), rtol)
            A[i] = reshape(Vt, length(S), d, :)
            nrm = _checked_norm(S)
            logc += log(nrm)
            C = U .* transpose(S ./ nrm)
        end
        l, d, r = size(A[n])            # ⋯ C₀ B₁⋯Bₙ C₀ B₁⋯ : put C₀ to the right of Bₙ
        A[n] = reshape(reshape(A[n], l * d, r) * C, l, d, :)
    else
        χ = size(A[1], 1)
        D = Matrix{eltype(A[1])}(I, χ, χ)
        for i in 1:n
            l, d, r = size(A[i])
            U, S, Vt = _revealing_svd(reshape(D * reshape(A[i], l, :), size(D, 1) * d, r), rtol)
            A[i] = reshape(U, size(D, 1), d, :)
            nrm = _checked_norm(S)
            logc += log(nrm)
            D = (S ./ nrm) .* Vt
        end
        l, d, r = size(A[1])            # ⋯ A₁⋯Aₙ D₀ A₁⋯ : put D₀ to the left of A₁
        A[1] = reshape(D * reshape(A[1], l, :), size(D, 1), d, :)
    end
    return A, logc
end

function _remove_null_directions(A; rtol=_NULL_RTOL, maxpasses=20)
    logc = 0.0
    dims = [size(T, 3) for T in A]
    for _ in 1:maxpasses
        A, c1 = _reduce_sweep(A, :right, rtol)
        A, c2 = _reduce_sweep(A, :left, rtol)
        logc += c1 + c2
        new = [size(T, 3) for T in A]
        new == dims && return A, logc
        dims = new
    end
    return A, logc
end

# The sweeps retain the Householder factorizations of the local products. The
# Arnoldi map and converged output materialize their isometries as needed.

function _orthogonalization_products(tensors, seed)
    T = promote_type(eltype(first(tensors)), eltype(seed))
    return [Matrix{T}(undef, 0, 0) for _ in eachindex(tensors)]
end

function _orthogonalization_product!(scratch::Vector{Matrix{T}}, i, A, B) where {T}
    T <: LinearAlgebra.BlasFloat && eltype(A) === T && eltype(B) === T || return A * B
    M = scratch[i]
    dims = (size(A, 1), size(B, 2))
    if size(M) != dims
        M = Matrix{T}(undef, dims)
        scratch[i] = M
    end
    return mul!(M, A, B)
end

# Right-to-left sweep: A₁⋯Aₙ C = c C' B₁⋯Bₙ with right-isometric B and lower-triangular C'.
# The factors in `packs` borrow the products until the next sweep.
function _lq_sweep!(packs, scratch, A, C; fixed=false)
    logc = fixed ? zero(real(eltype(C))) : 0.0
    for i in length(A):-1:1
        l, d, r = size(A[i])
        fixed && l > d*r && throw(ArgumentError(
            "bond before site $i cannot be right-isometric at fixed dimension"))
        M = _orthogonalization_product!(scratch, i, reshape(A[i], l * d, r), C)
        C, factor, scale = _phased_lq!(reshape(M, l, :), fixed)
        if isnothing(scale)
            scale = _checked_norm(C)
            C ./= scale
        end
        logc += log(scale)
        packs[i] = (factor, l, d)
    end
    return C, logc
end

function _right_isometries(packs)
    return map(packs) do (factor, l, d)
        reshape(_lq_isometry(factor), l, d, :)
    end
end

# Left-to-right sweep: D B₁⋯Bₙ = A₁⋯Aₙ D' with left-isometric A. Store each
# bond factor in `centers` and its factorization in `packs` until the next sweep.
function _qr_sweep!(packs, centers, scratch, B, D; fixed=false)
    for i in eachindex(B)
        l, d, r = size(B[i])
        fixed && r > l*d && throw(ArgumentError(
            "bond after site $i cannot be left-isometric at fixed dimension"))
        m = size(D, 1)
        M = _orthogonalization_product!(scratch, i, D, reshape(B[i], l, :))
        D, factor = _phased_qr!(reshape(M, m * d, r), fixed)
        fixed || (D ./= norm(D))
        centers[i] = D
        packs[i] = (factor, m, d)
    end
    return D
end

function _left_isometries(packs)
    return map(packs) do (factor, m, d)
        reshape(_qr_isometry(factor), m, d, :)
    end
end

# Arnoldi acceleration (Algorithm 1, line 9): one unrestarted Krylov pass for the dominant
# eigenvector of a transfer map, started from the current factor. A Krylov pass costs tens of
# transfer applications, and for gapped states the plain sweeps already contract by a factor
# 0.1-0.5 per sweep (measured on PXP states, χ ≤ 128), so the pass is a fallback: it is used
# only after `_ACCEL_AFTER` sweeps whose residual ratio exceeds `_ACCEL_RATIO` (a small
# transfer gap), and not near the roundoff floor, where the ratio only reflects noise.
const _ACCEL_AFTER = 10
const _ACCEL_RATIO = 0.8
const _ACCEL_MIN = 1e-9
function _accelerate(map, X, δ)
    length(X) <= 1 && return X
    vals, vecs, info = try
        eigsolve(map, X, 1, :LM; tol=max(δ / 10, eps()), maxiter=1,
                 krylovdim=min(30, length(X)), ishermitian=false)
    catch err
        err isa Union{ArgumentError,LAPACKException,DomainError} || rethrow()
        return X
    end
    isempty(vecs) && return X
    Y = first(vecs)
    eltype(X) <: Real && (Y = real(Y))
    all(isfinite, Y) ? Y : X
end

function _converge_mpo_sweeps(sweep!, propose, seed, orth_tol, maxiter)
    previous = seed
    carry, factors = sweep!(previous)
    δ, δprev = norm(carry - previous), Inf
    done, best, since = _orth_progress(δ, Inf, 0, orth_tol)
    for iteration in 1:maxiter-1
        done && break
        previous = if iteration >= _ACCEL_AFTER && δ > _ACCEL_MIN && δ > _ACCEL_RATIO * δprev
            propose(carry, factors, δ)
        else
            carry
        end
        carry, factors = sweep!(previous)
        δprev, δ = δ, norm(carry - previous)
        done, best, since = _orth_progress(δ, best, since, orth_tol)
    end
    return (; previous, carry, factors, residual=δ, converged=done)
end

function _normalized_seam_proposal(action, carry, δ, factorize!)
    proposed = first(factorize!(copy(_accelerate(action, carry, δ))))
    return proposed ./= norm(proposed)
end

# Right-isometric B with A₁⋯Aₙ C = c C B₁⋯Bₙ, C the converged seam factor.
function _right_orthonormalize(A; orth_tol=nothing, maxiter=_ORTH_MAXITER)
    χ = size(A[end], 3)
    seed = Matrix{eltype(A[1])}(I, χ, χ) ./ sqrt(χ)
    packs = Vector{Any}(undef, length(A))
    scratch = _orthogonalization_products(A, seed)
    sweep!(C) = _lq_sweep!(packs, scratch, A, C)
    function propose(C, _, δ)
        action = _chain_transfer_action(_right_isometries(packs), A; dir=:r)
        return _normalized_seam_proposal(action, C, δ, _phased_lq!)
    end
    result = _converge_mpo_sweeps(sweep!, propose, seed, orth_tol, maxiter)
    _check_orth_convergence(result.residual, orth_tol, maxiter, :right)
    return _right_isometries(packs), result.carry, result.factors
end

# Bond factors of a right-isometric chain from left orthonormalization (D B⋯ = A⋯ D).
function _left_factors(B, seed; orth_tol=nothing, maxiter=_ORTH_MAXITER)
    packs = Vector{Any}(undef, length(B))
    centers = Vector{Matrix{eltype(B[1])}}(undef, length(B))
    scratch = _orthogonalization_products(B, seed)
    sweep!(D) = (_qr_sweep!(packs, centers, scratch, B, D), nothing)
    function propose(D, _, δ)
        action = _left_chain_transfer_action(_left_isometries(packs), B)
        return _normalized_seam_proposal(action, D, δ, _phased_qr!)
    end
    result = _converge_mpo_sweeps(sweep!, propose, seed, orth_tol, maxiter)
    _check_orth_convergence(result.residual, orth_tol, maxiter, :left)
    centers[end] = result.previous
    return centers
end

# The right sweep determines the cell norm before the left Schmidt factors are needed.
function _right_canonical_with_norm(A; reduce::Bool=true, orth_tol=nothing)
    A, lognull = reduce ? _remove_null_directions(A) : (A, 0.0)
    B, _, logc = _right_orthonormalize(A; orth_tol)
    return B, logc + lognull
end

# Schmidt-canonical form of the cell `A` in the stored convention B = Γλ.
# Returns (tensors, spectra, log of the norm per cell).
function _mixed_canonical(A::Vector{<:AbstractArray{<:Number,3}};
                          reduce::Bool=true, orth_tol=nothing)
    n = length(A)
    B, logc = _right_canonical_with_norm(A; reduce, orth_tol)
    k = size(B[1], 1)
    D0 = Matrix{eltype(B[1])}(I, k, k)
    D0 ./= norm(D0)
    centers = _left_factors(B, D0; orth_tol)
    Vs = Vector{Matrix{eltype(B[1])}}(undef, n)
    spectra = Vector{Vector{real(eltype(B[1]))}}(undef, n)
    for i in 1:n
        F = svd(centers[i])
        Vs[i] = F.V
        spectra[i] = F.S ./ norm(F.S)
    end
    out = similar(B)
    for i in 1:n
        Vl = Vs[mod1(i - 1, n)]
        l, d, r = size(B[i])
        X = reshape(Vl' * reshape(B[i], l, :), :, r) * Vs[i]
        out[i] = reshape(X, size(Vl, 2), d, size(Vs[i], 2))
    end
    return out, spectra, logc
end

function _precise_canonical!(ψ::DenseIMPS; renormalize::Bool=true, reduce::Bool=true,
                             orth_tol=nothing)
    T = eltype(ψ)
    tensors, spectra, lognorm = _mixed_canonical(ψ.Γ; reduce, orth_tol)
    if !renormalize
        R = real(float(T))
        scale = exp(lognorm)
        if isfinite(R(scale)) && scale >= floatmin(R)
            tensors[1] .*= scale
        else
            # The cell scale can be outside the element type's range
            # even when each site is representable.
            scale = exp(lognorm / ψ.n)
            isfinite(R(scale)) && R(scale) > 0 || throw(ArgumentError(
                "canonical form: the unnormalized scale is not representable per site"))
            for A in tensors
                A .*= scale
                !iszero(A) && all(isfinite, A) || throw(ArgumentError(
                    "canonical form: the unnormalized tensor is not representable"))
            end
        end
    end
    for i in 1:ψ.n
        ψ.Γ[i] = Array{T,3}(tensors[i])
        ψ.λ[i] = convert(typeof(ψ.λ[i]), spectra[i])
    end
    return lognorm
end

# Schmidt values below this (relative to the largest, after normalization) are numerical
# null directions and are always dropped.
const _NULL_FLOOR = 1e-14

# Exact canonical form, then every bond keeps its own largest Schmidt values (at most
# `maxdim`, discarded weight ≤ `truncerr`, none below `cutoff`), as Orús and Vidal truncate
# all bonds at once. With `recanonicalize=true` the gauge is restored afterwards; otherwise
# the sliced state is only renormalized (the next canonicalization repairs the gauge, as in
# their scheme). Returns (per-bond BondStats, log norm per cell of the input, whether any
# bond was sliced).
function _canonical_truncate!(ψ::DenseIMPS; maxdim, cutoff, truncerr, renormalize,
                              recanonicalize::Bool=true, orth_tol=nothing)
    lognorm = _precise_canonical!(ψ; renormalize, orth_tol)
    stats, sliced = _truncate_canonical!(ψ; maxdim, cutoff, truncerr, renormalize,
                                         recanonicalize, orth_tol)
    return stats, lognorm, sliced
end

# Per-bond truncation of a state already in exact canonical form (shared by the generic
# and the structured MPO updates, so both truncate identically).
function _truncate_canonical!(ψ::DenseIMPS; maxdim, cutoff, truncerr, renormalize,
                              recanonicalize::Bool=true, orth_tol=nothing)
    stats = Vector{BondStat}(undef, ψ.n)
    keep = Vector{Int}(undef, ψ.n)
    floor = max(cutoff, _NULL_FLOOR)
    for b in 1:ψ.n
        eligible = max(1, count(>=(floor), ψ.λ[b]))
        c = _discarded_weight_choice(ψ.λ[b]; mindim=1, maxdim, truncerr, svd_min=floor)
        keep[b] = c.chi_keep
        # Requested dimension and saturation count only Schmidt values at or above the floor:
        # values the cutoff removes anyway do not make `maxdim` binding. (Their number depends
        # on how null directions were removed, so counting them would make the statistic
        # representation-dependent.)
        chi_req = min(c.chi_req, eligible)
        stats[b] = BondStat(b, chi_req, c.chi_keep, c.discarded_weight, chi_req > maxdim,
                            c.target_met, c.smallest_kept_sv, c.largest_discarded_sv)
    end
    sliced = any(b -> keep[b] < length(ψ.λ[b]), 1:ψ.n)
    if sliced
        # Each tensor sees the cuts of both adjacent bonds in the Schmidt basis.
        for b in 1:ψ.n
            A = ψ.Γ[b]
            left, right = keep[mod1(b - 1, ψ.n)], keep[b]
            if left < size(A, 1) || right < size(A, 3)
                ψ.Γ[b] = A[1:left, :, 1:right]
            end
            λ = ψ.λ[b]
            if right < length(λ)
                λ = λ[1:right]
                !recanonicalize && renormalize && (λ ./= norm(λ))
            elseif !recanonicalize && renormalize
                scale = norm(λ)
                isone(scale) || (λ = λ ./ scale)
            end
            ψ.λ[b] = λ
        end
        if recanonicalize
            # Restore the gauge on the retained bond support.
            _precise_canonical!(ψ; renormalize, reduce=false, orth_tol)
        end
    end
    return stats, sliced
end

function _truncated_state(ψ::DenseIMPS; maxdim, cutoff, truncerr, renormalize,
                          canonical_input::Bool=false, orth_tol=nothing)
    # Canonicalization and slicing replace the tensors and spectra before mutating them.
    trial = _stage_imps(ψ)
    if canonical_input
        stats, sliced = _truncate_canonical!(trial; maxdim, cutoff, truncerr, renormalize,
                                              orth_tol)
        return trial, stats, 0.0, sliced
    end
    stats, lognorm, sliced = _canonical_truncate!(trial; maxdim, cutoff, truncerr, renormalize,
                                                  orth_tol)
    return trial, stats, lognorm, sliced
end

function _truncation_summary(stats::AbstractVector{BondStat}; path::Symbol=:generic)
    return (
        path=path,
        bond_stats=stats,
        max_discarded_weight=isempty(stats) ? 0.0 : maximum(s.discarded_weight for s in stats),
        kept_dims=[s.chi_keep for s in stats],
        num_saturated=count(s -> s.saturated, stats),
    )
end

"""
    truncate!(ψ::iMPS, χ; cutoff=SVDTOL, truncerr=0.0, renormalize=true,
              return_stats=false, orth_tol=nothing)

Truncate every bond of `ψ` to at most `χ` Schmidt values, treating all bonds
alike.

Procedure: bring `ψ` to exact canonical form; then each bond keeps its own
`χ` largest Schmidt values (fewer if `truncerr > 0` allows it, or if values
fall below `cutoff`); the canonical gauge is then restored. Because no bond is
singled out, a state that is invariant under a translation of the cell stays
invariant (up to roundoff) — tiling a two-site state onto four sites and
truncating gives the tiled truncated two-site state.

The state is updated only after truncation and canonicalization succeed.

`orth_tol` sets the tolerance on the left and right orthonormalization
residuals (Frobenius norm of the change in the normalized seam factor per
sweep). With `nothing`, the sweeps target `1e-13` and may accept a residual
up to `1e-10` after stalling or reaching the sweep cap. With a finite positive
tolerance, failure to meet it within the sweep budget raises
`CanonicalFormError`. This tolerance is separate from the Schmidt cutoff.

Returns `ψ`, or `(ψ, stats)` with `return_stats=true`; `stats` has fields
`bond_stats`, `max_discarded_weight`, `kept_dims` and `num_saturated`.

Example:
```julia
psi = rand_iMPS(ComplexF64, 2, 2, 8)
truncate!(psi, 2)
length.(psi.λ)      # [2, 2]
```
"""
function truncate!(ψ::iMPS, χ::Integer; cutoff::Real=SVDTOL, truncerr::Real=0.0,
                   renormalize::Bool=true, return_stats::Bool=false,
                   orth_tol::Union{Nothing,Real}=nothing)
    ψ isa DenseIMPS || throw(ArgumentError("truncate! supports dense iMPS states"))
    _validate_mpo_truncation(χ, cutoff, truncerr)
    _validate_orth_tol(orth_tol)
    trial, stats, _ = _truncated_state(ψ; maxdim=χ, cutoff, truncerr, renormalize, orth_tol)
    _commit_imps!(ψ, trial)
    return return_stats ? (ψ, _truncation_summary(stats)) : ψ
end

#---------------------------------------------------------------------------------------------------
# MPO application
#---------------------------------------------------------------------------------------------------
function _check_mpo_state(ψ::iMPS, W::iMPO)
    ψ isa DenseIMPS || throw(ArgumentError("apply! supports dense iMPS states"))
    ψ.n % W.n == 0 || throw(ArgumentError(
        "the iMPS cell length $(ψ.n) must be a multiple of the iMPO cell length $(W.n)"))
    for i in 1:ψ.n
        size(W[i], 3) == size(ψ.Γ[i], 2) || throw(DimensionMismatch(
            "site $i: iMPO input dimension $(size(W[i], 3)) but iMPS physical dimension $(size(ψ.Γ[i], 2))"))
    end
    if eltype(ψ) <: Real && eltype(W) <: Complex
        throw(ArgumentError(
            "cannot apply a complex iMPO in place to an iMPS with real element type $(eltype(ψ)); " *
            "convert the state first with mps_promote_type(ComplexF64, ψ)"))
    end
    return nothing
end

"""
    apply!(ψ, W::iMPO; maxdim=MAXDIM, cutoff=SVDTOL, truncerr=0.0, renormalize=true, recanonicalize=true, return_stats=false, structured=true, orth_tol=nothing)

Apply the infinite MPO `W` to `ψ` in place and truncate.

The cell length of `ψ` must be a multiple of `W.n`. Each stored tensor
`B_i = Γ_i λ_i` is contracted with `W[i]` (the bond dimensions multiply),
after which the state is brought to exact canonical form and every bond keeps
its own largest Schmidt values, as in [`truncate!`](@ref): at most `maxdim`,
with discarded weight at most `truncerr` when `truncerr > 0`, and none below
`cutoff`. `orth_tol` controls the orthonormalization sweeps as in
[`truncate!`](@ref).

`W` need not be unitary: imaginary-time layers and projectors work. With
`renormalize=true` (the default) the result is normalized.

Failure handling: the update is computed on new arrays and committed only on
success, so if `apply!` throws, `ψ` is unchanged. An MPO that annihilates the
state throws [`MPOAnnihilationError`](@ref). When the cell norm is small,
the implementation checks for local cancellation at the roundoff level or
an exactly zero transfer. A small cell norm alone can result from many
finite suppressions along the chain. An unresolved output raises
[`CanonicalFormError`](@ref).

This is the procedure of Orús and Vidal (PRB 78, 155117, Sec. III): contract,
orthonormalize, truncate all bonds at once. The orthonormalization is the
single-layer QR iteration of Vanderstraeten, Haegeman and Verstraete (SciPost
Phys. Lect. Notes 7, Sec. 2.3), which resolves Schmidt values to machine
precision rather than its square root. Exact null directions of the enlarged
bond are removed. With `recanonicalize=false` a truncated state is not
regauged: the tensors are not in canonical form and the stored `λ` are only
the sliced spectra, so Schmidt-gauge observables (`expect`, `ent_S`) are not
reliable until the next `apply!`, `truncate!` or `canonical!`. With
`renormalize=true` the state is still normalized per cell (the transfer-matrix
norm is divided out). [`evolve!`](@ref) skips that normalization in all but
its last application, since the next application canonicalizes anyway.

Structured update: if `W` carries a controlled-center structure (see
[`layer_mpo`](@ref)), `structured=true`, the state is a dense complex two-site
cell and `renormalize=true`, the update is computed sector by sector over the
control occupations instead of from the enlarged MPO×MPS. It is the same
state, truncated by the same code; it falls back to the generic update if its
iteration does not converge or anything fails numerically. `stats.path`
reports which update ran (`:controlled` or `:generic`).

Returns `ψ`, or `(ψ, stats)` with `return_stats=true`. `stats` matches the
style of [`evolve!`](@ref): `path`, `bond_stats` (one `BondStat` per bond),
`max_discarded_weight` (fraction of the squared Schmidt weight discarded,
maximized over bonds), `kept_dims` and `num_saturated` (bonds where `maxdim`
removed Schmidt values at or above the truncation floor `max(cutoff, 1e-14)`;
values the cutoff removes anyway are not counted).

Example:
```julia
X = [0 1; 1 0]; P = [1 0; 0 0]
W = layer_mpo([(exp(-0.1im * kron(P, X, P)), 2, 4)], 2)
psi = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
apply!(psi, W; maxdim=16)
```
"""
function apply!(ψ::iMPS, W::iMPO; maxdim::Integer=MAXDIM, cutoff::Real=SVDTOL,
                truncerr::Real=0.0, renormalize::Bool=true, recanonicalize::Bool=true,
                return_stats::Bool=false, structured::Bool=true,
                orth_tol::Union{Nothing,Real}=nothing)
    _validate_orth_tol(orth_tol)
    stats, path = _apply_mpo!(ψ, W; maxdim, cutoff, truncerr, renormalize, recanonicalize,
                              normalize_cells=true, structured, orth_tol)
    return return_stats ? (ψ, _truncation_summary(stats; path)) : ψ
end

# W·ψ as a new iMPS (fused bond index: state index fastest). `ψ` is not modified.
function _contract_mpo_site(A, B)
    @tensor C[a, l, o, b, r] := A[l, o, s, r] * B[a, s, b]
    a, l, o, b, r = size(C)
    return reshape(C, a * l, o, b * r)
end

function _contract_mpo(ψ::DenseIMPS, W::iMPO)
    T = eltype(ψ)
    Γ = Vector{Array{T,3}}(undef, ψ.n)
    λ = similar(ψ.λ)
    for i in 1:ψ.n
        B = ψ.Γ[i]
        A = W[i]
        Γ[i] = Array{T,3}(_contract_mpo_site(A, B))
        # Placeholder spectra with the fused bond layout (only their sizes are used).
        λ[i] = kron(ones(eltype(ψ.λ[i]), size(A, 4)), ψ.λ[i])
    end
    return iMPS(Γ, λ, ψ.n)
end

const _ANNIHILATION_MARGIN = 1e4

# Scale the local factors by powers of two. Skip this certificate if a
# four-factor product can underflow even after scaling.
function _scale_zero_certificate(A)
    m = float(maximum(abs, A))
    isfinite(m) || return nothing
    iszero(m) && return A
    scale = ldexp(one(m), exponent(m))
    floor = sqrt(sqrt(floatmin(typeof(m))))
    all(v -> iszero(v) || abs(v) / scale >= floor, A) || return nothing
    return A ./ scale
end

function _controlled_zero_block(A, B, C, M)
    return all(Iterators.product(1:2, 1:2, 1:2)) do (a, b, s)
        left = view(A, :, a, :)
        right = view(C, :, b, :)
        iszero(left) || iszero(right) || iszero(
            left * (M[s, 1, a, b] .* view(B, :, 1, :) .+
                    M[s, 2, a, b] .* view(B, :, 2, :)) * right)
    end
end

# Test both the original gate and the reconstructed controlled blocks. Drop
# split roundoff only in this certificate, which also checks the source gate.
function _controlled_annihilation(ψ, W)
    S = _valid_structure(W)
    (isnothing(S) || isnothing(S.source)) && return false
    threshold = _CONTROLLED_DETECT_TOL * maximum(abs, S.M)
    cleaned = map(v -> abs(v) > threshold ? v : zero(v), S.M)
    M, source = _scale_zero_certificate(cleaned), _scale_zero_certificate(S.source)
    (isnothing(M) || isnothing(source)) && return false
    for i in S.center:W.n:ψ.n
        A = _scale_zero_certificate(ψ.Γ[mod1(i-1, ψ.n)])
        B = _scale_zero_certificate(ψ.Γ[i])
        C = _scale_zero_certificate(ψ.Γ[mod1(i+1, ψ.n)])
        any(isnothing, (A, B, C)) && continue
        _controlled_zero_block(A, B, C, source) && _controlled_zero_block(A, B, C, M) && return true
    end
    return false
end

const _MPO_EXACT_SUPPORT_BUDGET = 1_000_000

# A repeated cell transfer is nilpotent exactly when its motif is. Drop
# bond coordinates that vanish on either adjacent site as well: every
# term in a physical word using one of those coordinates is already zero.
function _mpo_support_cell(tensors)
    n = length(tensors)
    for p in 1:n÷2
        n % p == 0 || continue
        if all(i -> tensors[i] == tensors[mod1(i, p)], p+1:n)
            tensors = view(tensors, 1:p)
            break
        end
    end
    kept = map(eachindex(tensors)) do i
        A = tensors[i]
        B = tensors[mod1(i+1, length(tensors))]
        findall(j -> !iszero(view(A, :, :, j)) && !iszero(view(B, j, :, :)), axes(A, 3))
    end
    any(isempty, kept) && return nothing
    all(i -> length(kept[i]) == size(tensors[i], 3), eachindex(tensors)) && return tensors
    return [tensors[i][kept[mod1(i-1, length(kept))], :, kept[i]] for i in eachindex(tensors)]
end

# For a right transfer with Kraus matrices K_s, the image of an environment
# with support V has support span_s(K_s V). Keep one pivot column per row.
function _exact_support_step(A, support)
    rows = size(A, 1)
    T = eltype(support)
    basis = zeros(T, rows, rows)
    pivots = falses(rows)
    rank = 0
    for s in axes(A, 2)
        images = view(A, :, s, :) * support
        for image in eachcol(images)
            for i in 1:rows
                pivot = image[i]
                iszero(pivot) && continue
                if pivots[i]
                    image .-= pivot .* view(basis, :, i)
                else
                    basis[:, i] .= image ./ pivot
                    pivots[i] = true
                    rank += 1
                    rank == rows && return Matrix{T}(I, rows, rows)
                    break
                end
            end
        end
    end
    return basis[:, pivots]
end

# Starting from the full seam space gives nested cell supports. A nonzero
# support of unchanged dimension is invariant, and a vanishing one proves
# nilpotence. Use exact arithmetic to avoid SVD roundoff and underflow.
function _nilpotent_mpo_transfer(tensors)
    seam = argmin(i -> size(tensors[i], 3), eachindex(tensors))
    χ = size(tensors[seam], 3)
    R = Rational{BigInt}
    T = eltype(first(tensors)) <: Real ? R : Complex{R}
    budget = _MPO_EXACT_SUPPORT_BUDGET - sum(length, tensors)
    budget < 0 && return nothing
    exact = [Array{T,3}(A) for A in tensors]
    support = Matrix{T}(I, χ, χ)
    while true
        dim = size(support, 2)
        for off in 0:(length(exact)-1)
            A = exact[mod1(seam-off, length(exact))]
            rows, phys, cols = size(A)
            budget -= rows * phys * size(support, 2) * (rows + cols)
            budget < 0 && return nothing
            support = _exact_support_step(A, support)
            isempty(support) && return true
        end
        size(support, 2) == dim && return false
    end
end

# An ordinary long cell can trip the product-of-norms screen even though
# its transfer is well resolved. If each local right transfer maps I to a
# positive definite matrix with resolved support, their product does too.
function _full_local_mpo_support(tensors)
    return all(tensors) do A
        M = reshape(A, size(A, 1), :)
        size(M, 1) <= size(M, 2) || return false
        scale = maximum(abs, M)
        isfinite(scale) && scale > 0 || return false
        values = svdvals(M ./ scale)
        tol = 16 * eps(eltype(values)) * maximum(size(M))
        return last(values) > tol * first(values)
    end
end

_mpo_log_norm_bound(ψ, W) = sum(log(norm(ψ.Γ[i])) + log(norm(W[i])) for i in 1:ψ.n)

# `lognorm` is the log norm per cell of the unnormalized result.
#
# The product of the local norms gives a cheap screen. Comparing the norm
# of the whole cell with the absolute-value contraction would make the
# decision change under tiling, since both norms are multiplied over sites.
function _annihilated(lognorm, ψ, W::iMPO; contracted=nothing, logbound=_mpo_log_norm_bound(ψ, W))
    margin = _ANNIHILATION_MARGIN * eps(Float64)
    threshold = log(margin) + logbound
    lognorm >= threshold && return false
    _controlled_annihilation(ψ, W) && return true

    tensors = isnothing(contracted) ? _contract_mpo(ψ, W).Γ : contracted
    for i in eachindex(tensors)
        C = tensors[i]
        iszero(C) && return true
        A, B = W[i], ψ.Γ[i]
        # Allow a small multiple of the summation error at this site. The
        # looser cell-level screen must not be used for the certification.
        local_margin = 16 * size(B, 2) * eps(real(float(eltype(C))))
        maximum(abs, C) <= local_margin * norm(A) * norm(B) || continue
        absC = _contract_mpo_site(abs.(A), abs.(B))
        if all(isfinite, absC) && all(abs.(C) .<= local_margin .* absC)
            return true
        end
    end
    support_cell = _mpo_support_cell(tensors)
    isnothing(support_cell) && return true
    _full_local_mpo_support(support_cell) && return false
    nilpotent = _nilpotent_mpo_transfer(support_cell)
    isnothing(nilpotent) || return nilpotent
    throw(CanonicalFormError("cannot resolve whether the small MPO output vanishes within the exact support budget"))
end

# Transactional MPO application. `normalize_cells=false` skips the per-cell normalization of
# an unregauged truncated state (used inside `evolve!`, where the next application
# canonicalizes anyway).
function _apply_mpo!(ψ::iMPS, W::iMPO; maxdim, cutoff, truncerr, renormalize, recanonicalize,
                     normalize_cells::Bool, structured::Bool=true, snapshot=nothing, orth_tol=nothing)
    _validate_mpo_truncation(maxdim, cutoff, truncerr)
    _check_mpo_state(ψ, W)
    structure = structured ? _applicable_controlled_structure(ψ, W, renormalize) : nothing
    logbound = _mpo_log_norm_bound(ψ, W)
    res = isnothing(structure) ? nothing :
        _apply_controlled(ψ, structure; maxdim, cutoff, truncerr, renormalize,
                          recanonicalize, orth_tol,
                          min_log_norm=logbound + log(_CONTROLLED_DETECT_TOL / sqrt(eps(Float64))))
    if isnothing(res)
        path = :generic
        trial = _contract_mpo(ψ, W)
        stats, lognorm, sliced = _canonical_truncate!(trial; maxdim, cutoff, truncerr, renormalize,
                                                      recanonicalize, orth_tol)
    else
        path = :controlled
        trial, stats, lognorm, sliced = res
    end
    # At an observed unmerged boundary, the sample and main trajectory
    # share the same cut. Finish the sample's gauge before committing either.
    if !isnothing(snapshot)
        if sliced
            _commit_imps!(snapshot, trial)
            _precise_canonical!(snapshot; renormalize, reduce=false, orth_tol)
        else
            _copy_imps_state!(snapshot, trial)
        end
    end
    _annihilated(lognorm, ψ, W; logbound) && throw(MPOAnnihilationError(
        "the MPO maps the state to zero (norm per cell at the roundoff level)"))
    if sliced && !recanonicalize && renormalize && normalize_cells
        η = inner_product(trial)
        isfinite(η) && η > 0 && (trial.Γ[1] ./= sqrt(η))
    end
    _commit_imps!(ψ, trial)
    return stats, path
end

#---------------------------------------------------------------------------------------------------
# Trotterized MPO evolution
#---------------------------------------------------------------------------------------------------
_layer_exp(h::AbstractMatrix, scale) = _trotter_gate_exp(h isa Diagonal ? h : Matrix(h), scale)

"""
    trotter_mpos(layers, dt; trotter=:second, evolution=:real, n, cutoff=1e-14, check=true, gate_map=identity)

The sequence of layer MPOs for one Trotter step of length `dt`.

`layers` has the same shape as for [`trotter_gates`](@ref): each layer is a
list of local terms `(h, i, j)` whose overlapping terms commute. The supports
follow the convention of [`layer_mpo`](@ref) (`i ≤ j` may span more than the
cell `n`). The stage schedule and time prefactors are those of
`trotter_gates` (`_trotter_stage_schedule`, `_trotter_time_prefactor`), so
`:second` gives `[U_1(dt/2), U_2(dt/2), …, U_m(dt), …, U_1(dt/2)]` and
`:fourth`/`:fourth_opt` their real-time compositions. Each stage becomes
`layer_mpo([(exp(c·h), i, j) …], n)` with `c = -i·coeff·dt` for
`evolution=:real` and `c = -coeff·dt` for `evolution=:imaginary`.

With `check=true`, each layer's terms are checked with
[`check_commuting`](@ref) once (commuting terms give commuting gates).

`gate_map` is applied to every exponentiated gate before it is split into an
MPO, e.g. `gate_map = G -> P3 * G` folds a blockade projector `P3` into each
gate. The mapped gates must still commute where they overlap (with
`check=true` they are checked again).

Returns a `Vector{iMPO}`; apply it with
`evolve!(ψ, mpos, steps)`, which merges the half steps at step boundaries.

Example:
```julia
X = [0 1; 1 0]; P = [1 0; 0 0]; nn = [0 0; 0 1]; I2 = [1 0; 0 1]
h(c) = kron(P, X, P) + c * kron(I2, nn, I2)
layers = [[(h(1.2), 2, 4)], [(h(0.6), 1, 3)]]   # A = site 1, B = site 2
U = trotter_mpos(layers, 0.05; n=2)             # [U_A(dt/2), U_B(dt), U_A(dt/2)]
```
"""
function trotter_mpos(layers, dt::Real; trotter::Symbol=:second, evolution::Symbol=:real,
                      n::Integer, cutoff::Real=MPO_CUTOFF, check::Bool=true,
                      d::Union{Nothing,Integer}=nothing, gate_map=identity)
    isfinite(dt) || throw(ArgumentError("dt must be finite"))
    _validate_trotter_scheme(length(layers), trotter)
    _validate_trotter_evolution(trotter, evolution)
    if check
        for layer in layers
            check_commuting(layer; n, d)
        end
    end
    stages = _trotter_stage_schedule(length(layers), trotter, 1)
    cache = Dict{Tuple{Int,Float64},iMPO}()
    # A custom gate_map may mutate the supplied gate or captured terms.
    # Keep its individual calls and fresh exponentials.
    pure = gate_map === identity
    exponentials = IdDict{Any,Dict{Float64,AbstractMatrix}}()
    stage_gate(h, coeff, scale) = if pure
        _cached_trotter_gate!(() -> _layer_exp(h, scale), exponentials, h, coeff)
    else
        gate_map(_layer_exp(h, scale))
    end
    function build_stage(k, coeff)
        scale = _trotter_time_prefactor(dt, coeff, evolution)
        gates = [(stage_gate(h, coeff, scale), i, j) for (h, i, j) in layers[k]]
        return layer_mpo(gates, n; cutoff, check=check && !pure, d)
    end
    mpos = map(stages) do (k, coeff)
        pure ? get!(() -> build_stage(k, coeff), cache, (k, Float64(coeff))) : build_stage(k, coeff)
    end
    T = mapreduce(eltype, promote_type, mpos)
    return [W isa iMPO{T} ? W : iMPO([Array{T,4}(A) for A in W.W], W.n, _valid_structure(W)) for W in mpos]
end

# Accept a merged boundary MPO only if it is no larger than the parts. In time order
# `last_mpo` (end of one step) acts before `first_mpo` (start of the next), so the merged
# operator is first_mpo · last_mpo.
function _merged_boundary(last_mpo::iMPO, first_mpo::iMPO; orth_tol=nothing)
    last_mpo.n == first_mpo.n || return nothing
    merged = mpo_multiply(first_mpo, last_mpo; compress=true, orth_tol)
    bound = max.(bonddims(last_mpo), bonddims(first_mpo))
    merged.n == last_mpo.n && all(bonddims(merged) .<= bound) || return nothing
    structure = _merged_structure(_valid_structure(first_mpo), _valid_structure(last_mpo))
    return isnothing(structure) ? merged : iMPO(merged.W, merged.n, structure)
end

"""
    evolve!(ψ, mpos::AbstractVector{<:iMPO}, steps; maxdim=MAXDIM, cutoff=SVDTOL, truncerr=0.0, renormalize=true, merge=true, return_stats=false, structured=true, observe=nothing, every=1, orth_tol=nothing)

Apply the MPO sequence `mpos` (one Trotter step, e.g. from
[`trotter_mpos`](@ref)) `steps` times with [`apply!`](@ref), truncating after
every MPO. Intermediate truncated states are not regauged (the next
application does that); the returned state is canonical and normalized. Each
application is transactional, so if one throws (e.g.
[`MPOAnnihilationError`](@ref)), `ψ` holds the state after the last
successful application.

`orth_tol` is the orthonormalization tolerance of [`truncate!`](@ref) and
applies to each MPO update, observed snapshot, and half-step compression.

Half-step merging: with `merge=true` and `steps > 1`, the last MPO of a step
and the first MPO of the next step (for `:second`, `U_A(dt/2) U_A(dt/2)`) are
multiplied and compressed once with [`compress_mpo`](@ref). The merged MPO is
used at every interior step boundary if its bond dimensions do not exceed
those of the two factors (exact for commuting layer MPOs, giving `U_A(dt)`);
otherwise the two are applied separately. Merging removes one MPO
application and one truncation per step. Because of it, `steps` calls of
`evolve!(ψ, mpos, 1)` are **not** the same integrator as one call with
`steps`: use `observe` to sample a trajectory.

Observation: `observe(φ, k, stats)` is called with `k = 0` (the input state as
given, `stats = nothing`), after every `every` complete Trotter steps, and after
the last step (also when `steps` is not a multiple of `every`). `φ` is the
state at time `k·dt` returned by the corresponding prefix evolution
with the same options. This also holds at a merged
boundary, where the pending half step is applied to a **snapshot** with the
final-application settings; the main trajectory, its truncations and the
returned `ψ` are the same as without `observe`. For `0 < k < steps`, `φ` is a
private snapshot the observer may keep; at `k = 0` and `k = steps` it is `ψ`
itself — copy it (`deepcopy`) to keep it. The observer must not modify `φ`.
`stats` aggregates the main-line applications since the previous sample.
When half steps are merged, an intermediate interval also counts the
application that completed the snapshot. At an unmerged boundary, the
ordinary ending application is counted once. With `return_stats=:summary`,
the observer receives scalar totals. With `false` or `true`, the observer
also receives `updates` for the latest interval.

Returns `ψ`, or `(ψ, stats)` with `return_stats=:summary` or `true`. The latter
also retains `updates` (the stats of each [`apply!`](@ref)). The full-run
statistics cover only the main trajectory and include `sum_discarded_weight`,
`max_discarded_weight`, `mean_discarded_weight`, `max_kept_dim`, `num_bond_updates`,
`num_saturated` (requests exceeding `maxdim`), `num_at_cap` (dimensions
retained at `maxdim`), `num_target_unmet` and `num_structured`, the number of
applications that used the structured update.
`structured=true` allows it (see [`apply!`](@ref)).

Example:
```julia
X = [0 1; 1 0]; P = [1 0; 0 0]
layers = [[(kron(P, X, P), 2, 4)], [(kron(P, X, P), 1, 3)]]
U = trotter_mpos(layers, 0.05; n=2)
psi = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
evolve!(psi, U, 20; maxdim=16)
```
"""
function evolve!(ψ::iMPS, mpos::AbstractVector{<:iMPO}, steps::Integer;
                 maxdim::Integer=MAXDIM, cutoff::Real=SVDTOL, truncerr::Real=0.0,
                 renormalize::Bool=true, merge::Bool=true, return_stats::Union{Bool,Symbol}=false,
                 structured::Bool=true, observe=nothing, every::Integer=1,
                 orth_tol::Union{Nothing,Real}=nothing)
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    _validate_mpo_truncation(maxdim, cutoff, truncerr)
    _validate_orth_tol(orth_tol)
    foreach(W -> _check_mpo_state(ψ, W), mpos)
    k = length(mpos)
    merged = merge && k >= 2 && steps >= 2 ? _merged_boundary(mpos[end], mpos[1]; orth_tol) : nothing
    return _evolve_sequence!(ψ, mpos, merged, steps; maxdim, cutoff, truncerr, renormalize,
                             return_stats, structured, observe, every, orth_tol)
end

# `merged`: precomputed boundary MPO (or nothing for no merging); see `evolve!`.
function _evolve_sequence!(ψ, mpos, merged, steps; maxdim, cutoff, truncerr, renormalize,
                           return_stats, structured, observe=nothing, every=1, orth_tol=nothing)
    stats, interval = _evolution_recorders(return_stats, observe, every; detailed_observation=true)
    if isempty(mpos) && isnothing(observe)
        return isnothing(stats) ? ψ : (ψ, _evolution_report(stats, true))
    end
    detail = return_stats === true || (return_stats === false && !isnothing(observe))
    apply_one!(state, W, last, total, interval; snapshot=nothing) = begin
        # Intermediate truncations are only renormalized: the next application
        # recanonicalizes anyway. The final state is returned in canonical form.
        st, path = _apply_mpo!(state, W; maxdim, cutoff, truncerr, renormalize, recanonicalize=last,
                               normalize_cells=false, structured, snapshot, orth_tol)
        if !isnothing(total) || !isnothing(interval)
            update = detail ? _truncation_summary(st; path) : nothing
            _record_evolution!(total, st, maxdim, update, path === :controlled)
            _record_evolution!(interval, st, maxdim, update, path === :controlled)
        end
        return nothing
    end
    function advance!(k, s, final, due, interval)
        isnothing(k) && (k = length(mpos))
        iszero(k) && return k, due && !final ? deepcopy(ψ) : ψ
        body = isnothing(merged) || s == 1 ? view(mpos, 1:k-1) :
               Iterators.flatten(((merged,), view(mpos, 2:k-1)))
        for W in body
            apply_one!(ψ, W, false, stats, interval)
        end
        sample = ψ
        if due && !final
            # Complete an isolated sample at time s·dt.
            sample = _stage_imps(ψ)
            if isnothing(merged)
                apply_one!(ψ, mpos[end], false, stats, interval; snapshot=sample)
            else
                apply_one!(sample, mpos[end], true, nothing, interval)
            end
        elseif isnothing(merged) || final
            apply_one!(ψ, mpos[end], final, stats, interval)
        end
        return k, sample
    end
    return _run_evolution_steps!(advance!, ψ, steps, stats, interval, observe, every; mpo=true)
end

#---------------------------------------------------------------------------------------------------
# Site-dependent energies and energy fixing
#---------------------------------------------------------------------------------------------------
"""
    energy_density(ψ, terms; n=ψ.n)

Energy per site of the site-dependent local terms `terms`, a list of
`(h, i, j)` that is repeated with period `n` (the support convention of
[`layer_mpo`](@ref): `i ≤ j` may span more than the cell).

`ψ.n` must be a multiple of `n`. The result is
`(1 / ψ.n) · ∑_{translates within ψ's cell} ∑_terms ⟨h⟩`; for a two-site PXP
cell with `terms = [(h_A, 2, 4), (h_B, 1, 3)]` this is `(⟨h_A⟩ + ⟨h_B⟩) / 2`.
`ψ` must be in canonical form (as returned by `canonical!`, `apply!`,
`truncate!`, …).

This complements `energy_density(ψ, h)`, which averages one density `h` over
all sites.
"""
function energy_density(ψ::iMPS, terms::AbstractVector; n::Integer=ψ.n)
    return _mean_local_expectation(ψ, _energy_observables(ψ, terms, n))
end

function _energy_observables(ψ, terms, n)
    n > 0 || throw(ArgumentError("term period must be positive"))
    ψ.n % n == 0 || throw(ArgumentError("ψ.n = $(ψ.n) must be a multiple of the term period n = $n"))
    return Iterators.flatten(_term_observables(ψ, h, i, j, n) for (h, i, j) in terms)
end

function _term_observables(ψ, h, i, j, n)
    a, b = _term_support(i, j, n)
    return Iterators.map(0:n:(ψ.n - 1)) do shift
        inds = [mod1(k + shift, ψ.n) for k in a:b]
        O = _operator_to_internal(h, Int[size(ψ.Γ[k], 2) for k in inds])
        return (O, inds)
    end
end

# A list of layers or a flat list of terms → (layers, terms).
function _layers_and_terms(x, n, d)
    items = collect(x)
    isempty(items) && throw(ArgumentError("no Hamiltonian terms given"))
    if first(items) isa Tuple
        terms = items
        return _auto_layers(terms, n, d), terms
    end
    layers = [collect(l) for l in items]
    return layers, reduce(vcat, layers)
end

# Greedy split of terms into layers that satisfy the layer_mpo precondition.
function _auto_layers(terms, n, d)
    layers = Vector{Any}[]
    for t in terms
        placed = false
        for layer in layers
            candidate = vcat(layer, [t])
            ok = try
                supports, dd = _layer_supports(candidate, n, d)
                isnothing(_crossing_conflict(supports, n)) && _check_commuting(candidate, supports, n, dd)
            catch err
                err isa ArgumentError || rethrow()
                false
            end
            if ok
                push!(layer, t)
                placed = true
                break
            end
        end
        placed || push!(layers, Any[t])
    end
    return layers
end

# Validate the layers and compute spectral bounds before modifying the state.
struct _ImagPrep
    layers::Vector{Vector{Any}}
    terms::Vector{Any}
    n::Int
    d::Int
    spectra::IdDict{Any,Tuple{Float64,Float64}}
end

function _prepare_imaginary(terms_or_layers; n::Integer, d::Integer, validate_only::Bool=false)
    layers, terms = _layers_and_terms(terms_or_layers, n, d)
    for (h, _, _) in terms
        ishermitian(h) || throw(ArgumentError("energy_fix! requires Hermitian terms"))
        all(isfinite, h) || throw(ArgumentError("energy_fix! requires finite terms"))
    end
    for layer in layers
        supports, dd = _layer_supports(layer, n, d)
        isnothing(_crossing_conflict(supports, n)) || throw(ArgumentError(
            "a layer has two gates (or two translates of one gate) crossing the same bond of " *
            "the $n-site cell; split it into separate layers"))
        _check_commuting(layer, supports, n, dd)
    end
    validate_only && return nothing
    spectra = IdDict{Any,Tuple{Float64,Float64}}()
    for (h, _, _) in terms
        get!(spectra, h) do
            v = eigvals(Hermitian(Matrix(h)))
            (Float64(first(v)), Float64(last(v)))
        end
    end
    return _ImagPrep(layers, terms, Int(n), Int(d), spectra)
end

function _validate_energy_fix_args(ψ, χ, prep::_ImagPrep; target, tol, alpha, maxstep, cutoff)
    isfinite(target) || throw(ArgumentError("target must be finite"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    isfinite(alpha) && alpha >= 0 || throw(ArgumentError("alpha must be finite and nonnegative"))
    maxstep >= 0 || throw(ArgumentError("maxstep must be nonnegative"))
    _validate_mpo_truncation(χ, cutoff, 0.0)
    ψ.n % prep.n == 0 || throw(ArgumentError("ψ.n = $(ψ.n) must be a multiple of the term period n = $(prep.n)"))
    all(A -> size(A, 2) == prep.d, ψ.Γ) || throw(DimensionMismatch(
        "the terms act on local dimension $(prep.d), the state has $(size.(ψ.Γ, 2))"))
    return nothing
end

function _imaginary_trial_mpos(prep::_ImagPrep, dτ)
    # Preserve term identity across translates so the exponentials can be shared.
    shifted_term = IdDict(h => h - bounds[dτ > 0 ? 1 : 2] * I for (h, bounds) in prep.spectra)
    shifted = [[(shifted_term[h], i, j) for (h, i, j) in layer] for layer in prep.layers]
    return trotter_mpos(shifted, dτ; evolution=:imaginary, n=prep.n, check=false, d=prep.d)
end

function _energy_fix_core!(ψ, prep::_ImagPrep, χ; target, tol, alpha, maxstep, cutoff,
                           structured=true, orth_tol=nothing)
    observables = collect(_energy_observables(ψ, prep.terms, prep.n))
    measure(state) = _mean_local_expectation(state, observables)
    residual = measure(ψ) - target
    steps = 0
    if abs(residual) <= tol || maxstep == 0 || iszero(alpha)
        return (converged=abs(residual) <= tol, residual, steps)
    end
    eltype(ψ) <: Real && throw(ArgumentError("energy_fix! needs a complex iMPS; use mps_promote_type"))
    trial = deepcopy(ψ)
    dτ = alpha * residual
    while steps < maxstep && isfinite(dτ) && !iszero(dτ)
        Ws = _imaginary_trial_mpos(prep, dτ)
        evolved = try
            _evolve_sequence!(trial, Ws, nothing, 1; maxdim=χ, cutoff, truncerr=0.0,
                              renormalize=true, return_stats=false, structured, orth_tol)
            true
        catch err
            # A large imaginary step can turn successive filters into
            # mutually annihilating projections at working precision.
            err isa MPOAnnihilationError || rethrow()
            false
        end
        attempted = evolved ? measure(trial) - target : Inf
        steps += 1
        if abs(attempted) < abs(residual)
            _copy_imps_state!(ψ, trial)
            abs(attempted) <= tol && return (converged=true, residual=attempted, steps)
            dτ *= clamp(attempted / (residual - attempted), -2, 2)
            residual = attempted
        else
            _copy_imps_state!(trial, ψ)          # restart from the last accepted state
            dτ /= 2
        end
    end
    return (converged=false, residual, steps)
end

"""
    energy_fix!(ψ, terms_or_layers, χ; target, tol=1e-6, alpha=0.1, maxstep=50, n=ψ.n, cutoff=SVDTOL, structured=true, orth_tol=nothing)

Move the energy per site of `ψ` toward `target` with short imaginary-time
steps built as layer MPOs from site-dependent terms.

`terms_or_layers` is either a list of commuting layers (as for
[`trotter_mpos`](@ref)) or a flat list of terms `(h, i, j)`, which is split
greedily into layers that satisfy the [`layer_mpo`](@ref) precondition. The
terms are repeated with period `n`, and the energy is measured with
`energy_density(ψ, terms; n)`.

Start with `dτ = alpha · (E − target)`; each trial applies a second-order imaginary-time
step `trotter_mpos(layers, dτ; evolution=:imaginary)` truncated to `χ`.
A trial that reduces `|E − target|` is accepted and the next `dτ` is predicted
from the measured slope (growth clamped to a factor 2). A trial that fails to
reduce the residual or annihilates the trial state is rejected. The trial
restarts from the last accepted state and `dτ` is halved. `ψ` always holds
the last accepted state. Each term is shifted by a constant before
exponentiation, which changes nothing after normalization but keeps the gates
bounded.

Returns `(converged, residual, steps)`. The residual is `E − target` for
the state left in `ψ`, and `steps` counts the trials.
`orth_tol` controls orthonormalization during each trial as in
[`truncate!`](@ref), and `tol` controls the energy residual.
"""
function energy_fix!(ψ::iMPS, terms_or_layers, χ::Integer; target::Real, tol::Real=1e-6,
                     alpha::Real=0.1, maxstep::Integer=50, n::Integer=ψ.n,
                     cutoff::Real=SVDTOL, d::Union{Nothing,Integer}=nothing,
                     structured::Bool=true, orth_tol::Union{Nothing,Real}=nothing)
    _validate_orth_tol(orth_tol)
    dd = isnothing(d) ? size(ψ.Γ[1], 2) : d
    n > 0 || throw(ArgumentError("unit-cell length must be positive"))
    prep = _prepare_imaginary(terms_or_layers; n, d=dd)
    _validate_energy_fix_args(ψ, χ, prep; target, tol, alpha, maxstep, cutoff)
    return _energy_fix_core!(ψ, prep, χ; target, tol, alpha, maxstep, cutoff, structured, orth_tol)
end

#---------------------------------------------------------------------------------------------------
# Per-site fidelity
#---------------------------------------------------------------------------------------------------
"""
    per_site_fidelity(ψ1, ψ2; normalize=false, kwargs...)

`|⟨ψ1|ψ2⟩|^(1/n)` per site for two normalized iMPS with the same cell length
`n`, from the dominant eigenvalue of the mixed cell transfer matrix.
Pass `normalize=true` to account for the two self-transfer radii of dense
states, with the options of [`log_per_site_fidelity`](@ref). Square the result
for the squared fidelity per site.
"""
function per_site_fidelity(ψ1::iMPS, ψ2::iMPS; normalize::Bool=false, kwargs...)
    normalize && return exp(log_per_site_fidelity(ψ1, ψ2; kwargs...))
    ψ1.n == ψ2.n || throw(ArgumentError("per_site_fidelity needs equal cell lengths"))
    return inner_product(ψ1, ψ2; tol=1e-14, kwargs...)^(1 / ψ1.n)
end

function per_site_fidelity(ψ1::DenseIMPS, ψ2::DenseIMPS; normalize::Bool=false, kwargs...)
    normalize && return exp(log_per_site_fidelity(ψ1, ψ2; kwargs...))
    ψ1.n == ψ2.n || throw(ArgumentError("per_site_fidelity needs equal cell lengths"))
    logradius = _dominant_chain_eigenvalue(ψ1.Γ, ψ2.Γ; tol=1e-14, kwargs..., logabs=true)
    return exp(logradius / ψ1.n)
end
export per_site_fidelity

"""
    constraint_leakage(ψ, P::iMPO)

Per-site leakage of `ψ` out of the subspace of the projector MPO `P`:
`−log F_P` with `F_P = |⟨ψ|φ⟩|^(1/n)` the per-site fidelity between `ψ` and its
normalized projection `φ = P|ψ⟩/‖P|ψ⟩‖`. For a projector this is
`−log(⟨ψ|P|ψ⟩) / (2n)` per cell of `n` sites, the same normalization as the
ScarFinder `loss`, so the two can be compared directly. Returns `Inf` if `P`
annihilates `ψ`. `ψ` is not modified.

An unresolved output at the roundoff scale raises [`CanonicalFormError`](@ref).
`P` must be a projector (e.g. the blockade `∏(1 − n_j n_{j+1})` built with
[`layer_mpo`](@ref)); the formula is not meaningful for other operators. The
projection is computed without truncation. For the nearest-neighbour
blockade prefer `constraint_leakage(ψ, Blockade())`, which needs no projection and
keeps small weights accurate; see [`Blockade`](@ref).
"""
function constraint_leakage(ψ::iMPS, P::iMPO)
    _check_mpo_state(ψ, P)
    φ = _contract_mpo(ψ, P)
    lognorm = try
        last(_right_canonical_with_norm(φ.Γ))
    catch err
        err isa MPOAnnihilationError || rethrow()
        return Inf
    end
    _annihilated(lognorm, ψ, P; contracted=φ.Γ) && return Inf
    lognorm_in = _dominant_chain_eigenvalue(ψ.Γ, ψ.Γ; logabs=true) / 2
    return max(-(lognorm - lognorm_in) / ψ.n, 0.0)
end

export release_recorder
"""
    observe, record = release_recorder(ψ0; dt, site_ops=(;), fidelity=true)

This helper returns an observer for [`evolve!`](@ref) and a named tuple of
vectors with one entry per sample. Use dense, canonical states for `ψ0` and
the sampled local expectations and Schmidt entropies.

- `step`, `t = step · dt` (physical time of the sampled state);
- `entropy[k][b]`: entanglement entropy of bond `b` (`ent_S`, natural log);
- `dims[k][b]`: retained bond dimension (`length(λ[b])`);
- `sum_discarded`, `max_discarded`, `num_saturated` (requested dimension exceeded
  `maxdim`), `num_at_cap` (retained dimension equal to `maxdim`), and
  `num_target_unmet`: over the applications since the previous sample (zero at
  `t = 0`). `max_kept_dim` gives the largest retained bond over the interval
  or the initial largest bond at `t = 0`;
- `ops[name][k][j]`: `⟨O⟩` on site `j` of the cell for each `name => O` in
  `site_ops` (e.g. `(; n = [0 0; 0 1])` gives `n_A`, `n_B` on a two-site cell);
- `return_fidelity[k]`: `per_site_fidelity(ψ0, ψ(t))` (amplitude per site; the
  squared overlap per site is its square).

It only reads the state. The project decides how to score entropies (maximum or
mean over bonds, time window) and what counts as saturation; the record keeps
the separate measurements "retained dimension reached the cap", "requested
dimension exceeded the cap" and the entropies themselves.

```julia
obs, rec = release_recorder(ψ0; dt=0.05, site_ops=(; n=N))
evolve!(deepcopy(ψ0), U, 400; maxdim=32, observe=obs, every=5)
```
"""
function release_recorder(ψ0::iMPS; dt::Real, site_ops=(;), fidelity::Bool=true)
    ref = deepcopy(ψ0)
    names = collect(keys(site_ops))
    record = (step=Int[], t=Float64[], entropy=Vector{Float64}[], dims=Vector{Int}[],
              sum_discarded=Float64[], max_discarded=Float64[], num_saturated=Int[],
              num_at_cap=Int[], max_kept_dim=Int[], num_target_unmet=Int[],
              ops=Dict{Symbol,Vector{Vector{Float64}}}(k => Vector{Float64}[] for k in names),
              return_fidelity=Float64[])
    observe = function (φ, k, stats)
        push!(record.step, k)
        push!(record.t, k * dt)
        push!(record.entropy, [ent_S(φ, b) for b in 1:φ.n])
        push!(record.dims, length.(φ.λ))
        push!(record.sum_discarded, isnothing(stats) ? 0.0 : stats.sum_discarded_weight)
        push!(record.max_discarded, isnothing(stats) ? 0.0 : stats.max_discarded_weight)
        push!(record.num_saturated, isnothing(stats) ? 0 : stats.num_saturated)
        push!(record.num_at_cap, isnothing(stats) ? 0 : stats.num_at_cap)
        push!(record.max_kept_dim, isnothing(stats) ? maximum(length, φ.λ) : stats.max_kept_dim)
        push!(record.num_target_unmet, isnothing(stats) ? 0 : stats.num_target_unmet)
        for name in names
            O = site_ops[name]
            push!(record.ops[name], [real(expect(φ, O, j, j)) for j in 1:φ.n])
        end
        fidelity && push!(record.return_fidelity, per_site_fidelity(ref, φ))
        return nothing
    end
    return observe, record
end
