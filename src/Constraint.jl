#---------------------------------------------------------------------------------------------------
# Constraint diagnostics: nearest-neighbour blockade
#---------------------------------------------------------------------------------------------------
export Blockade

"""
    Blockade(; occupied=2)

The nearest-neighbour blockade projector `P = ∏_j (1 − n_j n_{j+1})` on a chain,
with `n = |occupied⟩⟨occupied|` (basis index `occupied`, `2` = `|1⟩` for spin-½).
It forbids two adjacent sites from both being in state `occupied`; any local
dimension is allowed.

[`constraint_leakage`](@ref) computes the blockade probability from a positive
transfer on two environments labelled by the previous site's occupation.
This sum of non-negative terms retains the relative accuracy of small weights.

`iMPO(b, n; d=2)` stores the same projector as a bond-dimension-two MPO
with exact zero and one entries.
"""
struct Blockade
    occupied::Int
    function Blockade(occupied::Integer)
        occupied >= 1 || throw(ArgumentError("Blockade: occupied must be a positive basis index"))
        return new(Int(occupied))
    end
end
Blockade(; occupied::Integer=2) = Blockade(occupied)

function iMPO(b::Blockade, n::Integer; d::Integer=2)
    b.occupied <= d || throw(ArgumentError("Blockade: occupied = $(b.occupied) exceeds d = $d"))
    W = zeros(ComplexF64, 2, d, d, 2)
    for s in 1:d
        # The right bond records the current occupation. The left bond
        # records the previous one, so (occupied, occupied) is forbidden.
        if s == b.occupied
            W[1, s, s, 2] = 1
        else
            W[:, s, s, 1] .= 1
        end
    end
    return iMPO([copy(W) for _ in 1:n], n)
end

function _check_constraint(ψ::iMPS, b::Blockade)
    ψ isa DenseIMPS || throw(ArgumentError("Blockade diagnostics support dense iMPS states"))
    for i in 1:ψ.n
        d = size(ψ.Γ[i], 2)
        b.occupied <= d || throw(DimensionMismatch(
            "site $i: Blockade occupied index $(b.occupied) exceeds the physical dimension $d"))
    end
    return nothing
end

# --- positive transfer -----------------------------------------------------------------------

# Spectral radius of the cell map `x ↦ sites[n](⋯ sites[1](x))`, a product of linear site
# maps that preserve positive semidefinite matrices, started from the positive definite
# `x0`. Returns its log (`-Inf` when the map annihilates `x0`, i.e. the radius is exactly 0).
#
# Each site map is divided by a fixed scale σᵢ taken from per-site-normalized power
# iterations, so the scaled cell map has radius ~1 for any cell length (no underflow when a
# small weight per site is repeated over a long cell) and the eigensolver tolerance is
# relative. log ρ = Σᵢ log σᵢ + log ρ(scaled). Small maps use a dense, balanced eigenvalue
# computation.
const _POSITIVE_DENSE_MAX = 64
const _POSITIVE_WARMUP = 4

# A very small warmup scale can overflow when the eigensolver applies the
# scaled map to a different direction. Retry with a wider exponent range.
struct _ConstraintTransferRangeError <: Exception end

_log_positive_radius(f, x0::AbstractVector) = _log_positive_radius([f], x0)

function _log_positive_radius(sites::AbstractVector, x0::AbstractVector)
    x = x0 ./ norm(x0)
    logσ = zeros(length(sites))
    for _ in 1:_POSITIVE_WARMUP, (i, f) in enumerate(sites)
        y = f(x)
        s = norm(y)
        iszero(s) && return -Inf
        isfinite(s) && s >= floatmin(typeof(s)) || throw(_ConstraintTransferRangeError())
        x = y ./ s
        logσ[i] = log(s)
    end
    σ = exp.(logσ)
    cell(v) = foldl((u, (f, c)) -> f(u) ./ c, zip(sites, σ); init=v)
    m = length(x0)
    if m <= _POSITIVE_DENSE_MAX
        M = _materialize_linear_map(cell, eltype(x), (m,))
        all(isfinite, M) || throw(_ConstraintTransferRangeError())
        r = maximum(abs, eigvals!(M); init=0.0)
    else
        vals, _, info = eigsolve(cell, x, 1, :LM; ishermitian=false, tol=1e-13,
                                 krylovdim=min(m, 30), maxiter=200)
        # Plain power iteration on the Perron vector if Arnoldi does not converge.
        r = info.converged < 1 ? _positive_power(cell, x) : abs(vals[1])
    end
    isfinite(r) || throw(_ConstraintTransferRangeError())
    iszero(r) && return -Inf
    return sum(logσ) + log(r)
end

# For a one-dimensional seam the transfer is scalar or a nonnegative 2×2
# matrix, even if intermediate virtual bonds are larger. Compute its Perron
# root directly, scaling each prefix in the wider arithmetic.
function _wide_log_positive_radius(sites, x0, χ)
    m = length(x0)
    if m <= 2
        M = Matrix{eltype(x0)}(I, m, m)
        logscale = zero(real(eltype(x0)))
        for f in sites
            M = hcat(map(f, eachcol(M))...)
            s = maximum(abs, M)
            iszero(s) && return -Inf
            M ./= s
            logscale += log(s)
        end
        a = real(M[1, 1])
        if m == 1
            r = a
        else
            d = real(M[2, 2])
            offdiag = sqrt(real(M[1, 2]) * real(M[2, 1]))
            r = (a + d + hypot(a - d, 2offdiag)) / 2
        end
        return logscale + log(r)
    end

    # BigFloat has a wider exponent range, but the usual nonsymmetric
    # eigensolvers here do not support it. Iterate the squared positive
    # transfer (the blockade can be almost period two). Accept the ratio
    # only if the two positive-matrix inequalities bound its Perron root.
    x = x0 ./ norm(x0)
    tol = 1e-12
    for _ in 1:128
        y = x
        logscale = zero(real(eltype(x0)))
        for _ in 1:2, f in sites
            y = f(y)
            s = norm(y)
            iszero(s) && return -Inf
            y ./= s
            logscale += log(s)
        end
        if norm(y - x) <= tol && _positive_transfer_bounds(x, y, χ, tol)
            return logscale / 2
        end
        # Mixing in the previous vector damps oscillatory subleading modes
        # and keeps it positive definite for the bound check.
        x = x + y
        x ./= norm(x)
    end
    throw(ArgumentError("constraint transfer: could not resolve the positive radius in widened arithmetic"))
end

function _positive_transfer_bounds(x, y, χ, tol)
    for i in 1:χ^2:length(x)
        indices = i:(i + χ^2 - 1)
        X = reshape(view(x, indices), χ, χ)
        Y = reshape(view(y, indices), χ, χ)
        isposdef(Hermitian(Y - (1 - tol) * X)) &&
            isposdef(Hermitian((1 + tol) * X - Y)) || return false
    end
    return true
end

# Power iteration with two-step ratios (robust to a period-2 peripheral spectrum).
function _positive_power(f, x; maxiter=10_000, tol=1e-13)
    prev = NaN
    for _ in 1:maxiter
        y = f(f(x))
        s = norm(y)
        iszero(s) && return 0.0
        r = sqrt(s)
        abs(r - prev) <= tol * r && return r
        prev = r
        x = y ./ s
    end
    @warn "constraint transfer: power iteration did not converge" prev
    return prev
end

function _blockade_log_weight(ψ::DenseIMPS{T}, b::Blockade) where {T}
    R = real(float(T))
    minrelative = sqrt(floatmin(R))
    unsafe = any(ψ.Γ) do A
        floor = maximum(abs, A) * minrelative
        any(a -> 0 < abs(a) < floor, A)
    end
    if !unsafe
        try
            return _blockade_log_weight(ψ, b, T)
        catch err
            err isa _ConstraintTransferRangeError || rethrow()
        end
    end

    χmax = maximum(A -> size(A, 3), ψ.Γ)
    2χmax^2 <= _POSITIVE_DENSE_MAX || throw(ArgumentError(
        "constraint transfer: wider arithmetic required for this tensor range, but bond space is too large"))
    wide = T <: Real ? BigFloat : Complex{BigFloat}
    return Float64(_blockade_log_weight(ψ, b, wide; widened=true))
end

# log ⟨ψ|P|ψ⟩ per cell for the blockade, relative to log ⟨ψ|ψ⟩ per cell (≤ 0; -Inf if P
# annihilates ψ). Left environments L₀/L₁ are labelled by whether the previous site is
# occupied: L₀′ = Σ_{s≠occ} B_s†(L₀+L₁)B_s, L₁′ = B_occ† L₀ B_occ. The vector holds
# (vec L₀, vec L₁).
function _blockade_log_weight(ψ::DenseIMPS, b::Blockade, ::Type{T}; widened=false) where {T}
    blocks = [[Matrix{T}(view(A, :, s, :)) for s in 1:size(A, 2)] for A in ψ.Γ]
    canonical = _right_canonical(blocks)
    if !canonical
        # Both transfer radii carry the same site scales. Cancel them before
        # squaring any tensor entries to avoid underflowing or overflowing
        # an otherwise representable normalized probability.
        for Bs in blocks
            scale = maximum(B -> maximum(abs, B), Bs)
            isfinite(scale) && scale > 0 || throw(ArgumentError(
                "constraint_leakage: invalid tensor scale"))
            for B in Bs
                B ./= scale
            end
        end
    end
    occ = b.occupied
    function site_map(Bs, from_scale=one(real(T)), to_scale=one(real(T)))
        l, r = size(Bs[1])
        S = zeros(T, l, l)
        tmp = zeros(T, r, l)
        return function (v)
            L0 = reshape(view(v, 1:l^2), l, l)
            L1 = reshape(view(v, l^2+1:2l^2), l, l)
            out = zeros(T, 2r^2)
            N0 = reshape(view(out, 1:r^2), r, r)
            N1 = reshape(view(out, r^2+1:2r^2), r, r)
            if widened
                S .= from_scale .* L0 .+ L1
            else
                S .= L0 .+ L1
            end
            for s in eachindex(Bs)
                if s == occ
                    mul!(tmp, Bs[s]', L0)
                    mul!(N1, tmp, Bs[s])
                else
                    mul!(tmp, Bs[s]', S)
                    mul!(N0, tmp, Bs[s], true, true)
                end
            end
            if widened
                N0 ./= to_scale
                N1 .*= from_scale
            end
            return out
        end
    end
    self_map(Bs) = v -> begin
        l, r = size(Bs[1])
        L = reshape(v, l, l)
        vec(sum(B' * L * B for B in Bs))
    end
    χ = size(ψ.Γ[1], 1)
    Id = vec(Matrix{T}(I, χ, χ))
    radius(sites, x0) = widened ? _wide_log_positive_radius(sites, x0, χ) : _log_positive_radius(sites, x0)
    lognorm = canonical ? 0.0 : radius(self_map.(blocks), Id)
    isfinite(lognorm) || throw(ArgumentError("constraint_leakage: the state has zero norm"))
    # Balance the occupation sectors in the widened solve. Near full
    # packing, the empty→filled and filled→empty blocks differ by δ².
    # A site-dependent change of coordinates on the empty environments
    # cancels around the cell and brings both blocks onto similar scales.
    maps = if widened
        scales = map(blocks) do Bs
            legal = maximum((norm(Bs[s]) for s in eachindex(Bs) if s != occ); init=zero(real(T)))
            filled = norm(Bs[occ])
            0 < legal < filled ? legal / filled : one(real(T))
        end
        [site_map(blocks[i], scales[mod1(i - 1, ψ.n)], scales[i]) for i in 1:ψ.n]
    else
        site_map.(blocks)
    end
    logw = radius(maps, vcat(Id, Id))
    return min(logw - lognorm, 0.0)
end

# Σ_s B_s B_s† = 1 on every site: the cell transfer has the identity as right fixed point with
# eigenvalue 1, so the norm per cell is exactly 1 (states returned by `canonical!`,
# `apply!`, `truncate!` with renormalization).
const _RIGHT_CANONICAL_TOL = 1e-13
function _right_canonical(blocks)
    for Bs in blocks
        G = sum(B * B' for B in Bs)
        size(G, 1) == size(G, 2) || return false
        norm(G - I, Inf) <= _RIGHT_CANONICAL_TOL || return false
    end
    return true
end

"""
    constraint_leakage(ψ, b::Blockade)

Per-site leakage `−log⟨ψ|P|ψ⟩ / (2n)` out of the blockade subspace, computed from
the positive transfer of [`Blockade`](@ref) (same value as
`constraint_leakage(ψ, iMPO(b, ψ.n))`, without building `P|ψ⟩`). Invariant under
rescaling `ψ` and under repeating its unit cell. Returns `Inf` only when the
projection is exactly zero for the stored tensors. Very small amplitudes
can require a wider exponent range. Small bond spaces use a widened fallback
and report an error if the radius cannot be resolved there.
"""
function constraint_leakage(ψ::iMPS, b::Blockade)
    _check_constraint(ψ, b)
    logw = _blockade_log_weight(ψ, b)
    return isfinite(logw) ? max(-logw / (2ψ.n), 0.0) : Inf
end
