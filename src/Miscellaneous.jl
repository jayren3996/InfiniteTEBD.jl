#---------------------------------------------------------------------------------------------------
# Entropy
#---------------------------------------------------------------------------------------------------
export entanglement_entropy

"""
    entanglement_entropy(p; cutoff=1e-10)

Compute the von Neumann entropy `-sum(p .* log.(p))` of a probability vector
or Schmidt spectrum `p`, ignoring entries smaller than `cutoff`.

Parameters:
- `p`
  Probability vector or Schmidt-weight vector. The function normalizes `p` by
  `sum(p)` before applying the entropy formula.

Keyword arguments:
- `cutoff=1e-10`
  Entries not exceeding `cutoff` are ignored to avoid spurious contributions
  from numerical noise.

Returns:
- The scalar von Neumann entropy.

Example:
```julia
S = entanglement_entropy([0.5, 0.5])
```
"""
function entanglement_entropy(
    S::AbstractVector;
    cutoff::AbstractFloat=1e-10
)
    EE = 0.0
    total = sum(S)
    if total > 0 && isfinite(total)
        for si in S
            p = si / total
            if p > cutoff
                EE -= p * log(p)
            end
        end
    end
    EE
end

#---------------------------------------------------------------------------------------------------
# Inner Product
#---------------------------------------------------------------------------------------------------
export inner_product, mixed_logoverlap, log_per_site_fidelity
"""
    inner_product(T; tol=nothing, maxiter=nothing, strict=false)
    inner_product(T1, T2; tol=nothing, maxiter=nothing, strict=false)

Return the overlap per unit cell defined by the dominant eigenvalue of a
transfer matrix.

For two translationally invariant tensor networks or `iMPS` objects with the
same unit cell, this routine first constructs the mixed unit-cell transfer
matrix

`E_cell(T1, T2)`,

and then returns

`|λ_max(E_cell(T1, T2))|`,

the magnitude of its dominant eigenvalue. For the one-argument form
`inner_product(T)`, this reduces to the corresponding norm per unit cell,
obtained from the dominant eigenvalue of the self-transfer matrix.

Keyword arguments:
- `tol=nothing`
  Convergence tolerance forwarded to `KrylovKit.eigsolve`. `nothing` keeps the
  KrylovKit default. Tighten (e.g. `1e-14`) for high-precision overlaps,
  loosen (e.g. `1e-6`) for cheap probes.
- `maxiter=nothing`
  Maximum number of Krylov restarts forwarded to `eigsolve`. `nothing` keeps
  the default. Raise it if the warning "Krylov solver did not converge" fires
  on a state whose dominant eigenvalue is close to the next one.
- `strict=false`
  Apply the Krylov tolerance after scaling the transfer action by the size
  of its first response, and raise if the solve fails to converge. With the
  default policy it can fall back to a bounded dense solve.

Returns:
- A scalar overlap or norm per unit cell extracted from the dominant
  transfer-matrix eigenvalue.

Notes:
- This is not the ordinary finite-system inner product obtained by contracting a
  finite chain.
- Instead, it is the infinite-system quantity associated with one periodic unit
  cell of the transfer matrix.
- For `iMPS` inputs, the relevant transfer matrix is the product over the whole
  unit cell, not a single local tensor.
- The implementation returns the absolute value of the dominant eigenvalue.
- Below `dense_threshold` (default 8), the dense `gtrm + eigen` path is used
  and `tol`/`maxiter` only affect the Krylov fallback path (large transfers).
"""
inner_product(T::iMPS; kwargs...) = inner_product(T, T; kwargs...)
inner_product(mps1::iMPS, mps2::iMPS; kwargs...) =
    inner_product(mps1.Γ, mps2.Γ; kwargs...)
#---------------------------------------------------------------------------------------------------
inner_product(T::AbstractArray{<:Number, 3}; kwargs...) = inner_product(T, T; kwargs...)
function inner_product(
    T1::AbstractArray{<:Number, 3},
    T2::AbstractArray{<:Number, 3};
    kwargs...
)
    inner_product([T1], [T2]; kwargs...)
end
#---------------------------------------------------------------------------------------------------
function inner_product(Ts::AbstractVector{<:AbstractArray{<:Number, 3}}; kwargs...)
    inner_product(Ts, Ts; kwargs...)
end
function inner_product(
    T1s::AbstractVector{<:AbstractArray{<:Number, 3}},
    T2s::AbstractVector{<:AbstractArray{<:Number, 3}};
    kwargs...
)
    abs(_dominant_chain_eigenvalue(T1s, T2s; kwargs...))
end

# A common-period contraction reuses both cells without copying their tensors.
struct _PeriodicTensorCell{T,V<:AbstractVector{T}} <: AbstractVector{T}
    tensors::V
    n::Int
    offset::Int
end
_PeriodicTensorCell(tensors, n) = _PeriodicTensorCell(tensors, n, 0)
Base.size(cell::_PeriodicTensorCell) = (cell.n,)
Base.IndexStyle(::Type{<:_PeriodicTensorCell}) = IndexLinear()
function Base.getindex(cell::_PeriodicTensorCell, i::Int)
    @boundscheck checkbounds(cell, i)
    return cell.tensors[mod1(i + cell.offset, length(cell.tensors))]
end

_rotate_tensor_cell(tensors, seam) = _PeriodicTensorCell(tensors, length(tensors), seam)
_rotate_tensor_cell(cell::_PeriodicTensorCell, seam) =
    _PeriodicTensorCell(cell.tensors, cell.n, cell.offset + seam)

"""
    log_per_site_fidelity(a, b; period=nothing, tol=nothing, maxiter=nothing,
                         strict=true, self_overlaps=(nothing, nothing))

Log of the normalized overlap amplitude **per physical site** of two dense
iMPS or two vectors of stored local tensors. Neither input is mutated or
canonicalized. If `ρₐᵦ` is the mixed transfer radius over the common cell,
and `ρₐₐ` and `ρᵦᵦ` are self-transfer radii, then the result is
`log(ρₐᵦ)/nₐᵦ - (log(ρₐₐ)/nₐ + log(ρᵦᵦ)/nᵦ)/2`. The squared fidelity per
site is the exponential of twice the result. Orthogonal states return
`-Inf`. The transfer contraction tracks its scale before multiplying
across the cell, so the cell radii themselves can lie outside the
floating-point range. Small dense products also use a bounded wider-exponent
fallback when prefix scaling would discard weak channels.

For different unit-cell lengths, pass `period` as a positive common multiple.
The cells are compared at the given site registration. Only their least
common cell must be contracted.

`self_overlaps` may supply either one-argument `inner_product` value over
its own native cell, for example `(inner_product(a; strict=true), nothing)`
when repeatedly measuring against a fixed `a`. A supplied value must match
the current tensors and be positive and finite. The default solves for both.

`strict=true` raises on Krylov nonconvergence without dense fallback. A
small transfer can still use a direct dense eigensolve. The default
`tol` is `1e-14` or ten machine epsilons for lower-precision tensors.
A positive log fidelity consistent with roundoff is rounded to zero. A
larger violation indicates insufficient transfer accuracy or inconsistent
supplied overlaps.
"""
log_per_site_fidelity(a::DenseIMPS, b::DenseIMPS; kwargs...) =
    log_per_site_fidelity(a.Γ, b.Γ; kwargs...)

function log_per_site_fidelity(
    a::AbstractVector{<:AbstractArray{<:Number,3}},
    b::AbstractVector{<:AbstractArray{<:Number,3}};
    period::Union{Nothing,Integer}=nothing, tol::Union{Nothing,Real}=nothing,
    maxiter::Union{Nothing,Integer}=nothing, strict::Bool=true,
    self_overlaps::Tuple{Union{Nothing,Real},Union{Nothing,Real}}=(nothing, nothing),
)
    na, nb = length(a), length(b)
    min(na, nb) > 0 || throw(ArgumentError("the fidelity needs nonempty tensor cells"))
    ϵ = max(eps(real(float(eltype(first(a))))), eps(real(float(eltype(first(b))))))
    isnothing(tol) && (tol = max(1e-14, 10ϵ))
    n = if isnothing(period)
        na == nb || throw(ArgumentError("supply period to compare unequal cell lengths"))
        na
    else
        period > 0 && iszero(rem(period, na)) && iszero(rem(period, nb)) ||
            throw(ArgumentError("period must be a positive multiple of both cell lengths"))
        lcm(na, nb)
    end
    ca = na == n ? a : _PeriodicTensorCell(a, n)
    cb = nb == n ? b : _PeriodicTensorCell(b, n)
    logmixed = _dominant_chain_eigenvalue(ca, cb; tol, maxiter, strict, logabs=true)
    norm_a, norm_b = self_overlaps
    function logself(tensors, cached, label)
        if !isnothing(cached)
            isfinite(cached) && cached > 0 ||
                throw(DomainError(cached, "the $label self-transfer radius must be positive and finite"))
            return log(cached)
        end
        value = a === b ? logmixed :
                _dominant_chain_eigenvalue(tensors, tensors; tol, maxiter, strict, logabs=true)
        isfinite(value) ||
            throw(DomainError(value, "the $label log self-transfer radius must be finite"))
        return value
    end
    la = logself(a, norm_a, "first") / na
    lb = logself(b, norm_b, "second") / nb
    logmixed < Inf || throw(DomainError(logmixed, "the mixed transfer radius must be finite"))
    lab = logmixed / n
    logf = lab - (la + lb) / 2
    if logf > 0
        roundoff = 64 * ϵ * max(1, abs(la), abs(lb), abs(lab))
        logf <= roundoff || throw(DomainError(logf, "the normalized overlap exceeds one"))
        return zero(logf)
    end
    return logf
end

"""
    mixed_logoverlap(bra, ket; derivatives=nothing)

Return the logarithmic overlap amplitude per unit cell of two raw tensor
cells. The result contains `logabs = log(abs(λ))` for the dominant mixed
transfer eigenvalue and `gap_ratio`, the second-largest modulus divided by
the largest (zero when there is only one nonzero eigenvalue, one for a zero
transfer). No state is canonicalized or normalized.

For derivatives with respect to real parameters, pass `derivatives(j)`,
which returns a tuple or vector of directional derivatives of `bra[j]`.
`gradient[j][k]` is the contribution of the site's kth direction to
`logabs`. Add the site contributions for parameters shared across the cell.
`gradient` is `nothing` when omitted, when the leading modulus is zero or
tied within square-root machine precision, or when the left and right
eigenvectors have numerically zero pairing. An unrepresentable gradient is
also returned as `nothing`.

This routine uses a dense eigensolve for small mixed transfers, as in fits to
low-bond-dimension analytic iMPS. The dense product tracks its scale as it
is contracted. The ket is held fixed. When a candidate's
norm varies, subtract half its log self-overlap from the objective and
differentiate that term as well.
"""
function mixed_logoverlap(
    bra::AbstractVector{<:AbstractArray{<:Number,3}},
    ket::AbstractVector{<:AbstractArray{<:Number,3}};
    derivatives=nothing,
)
    n = length(bra)
    n > 0 || throw(ArgumentError("the mixed transfer needs a nonempty cell"))
    n == length(ket) || throw(DimensionMismatch("bra and ket cell lengths must agree"))
    transfers = [float(gtrm(bra[j], ket[j])) for j in 1:n]
    Rscale = mapreduce(M -> real(eltype(M)), promote_type, transfers)
    scales = isnothing(derivatives) ? nothing : Vector{Rscale}(undef, n)
    lost_site = any(1:n) do j
        M = transfers[j]
        return isone(length(M)) && _weak_scalar_overlap(bra[j], ket[j], abs(only(M)))
    end
    product = lost_site ? nothing : _scaled_dense_transfer_product(
        j -> j == 1 ? copy(transfers[j]) : transfers[j], n, scales)
    widened = isnothing(product)
    wide_transfers = nothing
    if widened
        W = _wide_transfer_type(bra, ket)
        scales = isnothing(derivatives) ? nothing : Vector{BigFloat}(undef, n)
        wide_transfers = [_wide_site_transfer(bra[j], ket[j], W) for j in 1:n]
        product = _scaled_dense_transfer_product(j -> j == 1 ? copy(wide_transfers[j]) : wide_transfers[j],
                                                 n, scales)
    end
    cell, logscale = product
    # Keep the transfer product in the wider exponent range until after
    # scaling. LAPACK only sees the normalized matrix.
    problem = widened ? _narrow_transfer_problem(cell) : cell
    vals, L, R = isnothing(derivatives) ? (eigvals!(problem), nothing, nothing) :
                 _mixed_eigenvectors!(problem)
    radii = abs.(vals)
    i = argmax(radii)
    ρ = radii[i]
    ρnext = maximum((radii[k] for k in eachindex(radii) if k != i); init=zero(ρ))
    gap_ratio = iszero(ρ) ? one(ρ) : ρnext / ρ
    result = (; logabs=Rscale(logscale + log(ρ)), gap_ratio, gradient=nothing)
    isnothing(derivatives) && return result
    gap_ratio >= 1 - sqrt(eps(typeof(ρ))) && return result

    # A simple leading eigenvalue of a real transfer must itself be real.
    # Thus LAPACK's real eigenvector columns need no complex-pair decoding.
    l, r = L[:, i], R[:, i]
    pairing = dot(l, r)
    abs(pairing) > eps(typeof(ρ)) || return result
    # A prefix normalization need not bound a suffix environment. Use
    # widened exponents if the scaled site norms permit large transient
    # growth, even when the product and its eigenvalues are well scaled.
    if !widened && _gradient_range_risk(transfers, scales, typeof(ρ))
        W = _wide_transfer_type(bra, ket)
        wide_transfers = [_wide_site_transfer(bra[j], ket[j], W) for j in 1:n]
    end
    if isnothing(wide_transfers)
        site_derivative(j, dA) = gtrm(dA, ket[j])
        gradient = _mixed_overlap_gradient(transfers, scales, l, r, pairing, vals[i],
                                           derivatives, site_derivative)
    else
        W = eltype(first(wide_transfers))
        wide_derivative(j, dA) = _wide_site_transfer(dA, ket[j], promote_type(W, eltype(dA)))
        gradient = _mixed_overlap_gradient(wide_transfers, scales, W.(l), W.(r),
                                           pairing, vals[i], derivatives, wide_derivative)
        gradient = map(g -> map(typeof(ρ), g), gradient)
    end
    all(g -> all(isfinite, g), gradient) || return result
    return (; result..., gradient)
end

function _mixed_overlap_gradient(transfers, scales, l, r, pairing, λ, derivatives, site_derivative)
    # Freeze the positive scale factors at the point of differentiation.
    # Both the primal transfer and its derivative carry the same factor.
    scaled_transfers = [M ./ s for (M, s) in zip(transfers, scales)]
    n = length(transfers)
    right = Vector{typeof(r)}(undef, n)
    right[n] = r
    for j in n:-1:2
        right[j-1] = scaled_transfers[j] * right[j]
    end
    left = l'
    return map(1:n) do j
        local_grad = map(derivatives(j)) do dA
            dtransfer = site_derivative(j, dA) ./ scales[j]
            real(left * dtransfer * right[j] / pairing / λ)
        end
        j < n && (left = left * scaled_transfers[j])
        return local_grad
    end
end

function _gradient_range_risk(transfers, scales, ::Type{R}) where {R}
    budget = sum(max(zero(R), log(norm(M)) - log(s)) for (M, s) in zip(transfers, scales))
    return budget > log(floatmax(R)) / 2
end

function _mixed_eigenvectors!(cell::Matrix{<:Real})
    re, im, L, R = LAPACK.geev!('V', 'V', cell)
    return complex.(re, im), L, R
end

_mixed_eigenvectors!(cell::Matrix{<:Complex}) = LAPACK.geev!('V', 'V', cell)

# `_krylov_opts` lives in src/Krylov.jl (loaded earlier in the include chain).

# Threshold below which the dense `gtrm + eigen` path is competitive with the
# matrix-free Krylov sweep. For χ ≤ 8 the Arnoldi startup overhead matches or
# exceeds the cost of a full χ²×χ² eigendecomposition; above that, the
# matrix-free path is asymptotically better by O(χ³).
const _CHAIN_EIG_DENSE_THRESHOLD = 8
const _DENSE_TRANSFER_LIMIT = 4096

# Keep the bilinear contraction itself in range before applying log scaling
# to transfer products. Ordinary tensor scales do not require copying.
function _bounded_transfer_cell(tensors, ::Type{R}) where {R<:AbstractFloat}
    bound = sqrt(sqrt(floatmax(R)))
    scales = map(tensors) do A
        s = maximum(abs, A)
        isfinite(s) || throw(DomainError(s, "transfer tensors must be finite"))
        return 0 < s < inv(bound) || s > bound ? s : one(s)
    end
    all(isone, scales) && return tensors, zero(R)
    return [isone(s) ? A : A ./ s for (A, s) in zip(tensors, scales)], sum(log, scales)
end

function _log_chain_radius_dense(T1s, T2s)
    if all(A -> size(A, 1) == size(A, 3) == 1, T1s) &&
       all(A -> size(A, 1) == size(A, 3) == 1, T2s)
        return sum(i -> _scalar_log_overlap(T1s[i], T2s[i]), eachindex(T1s))
    end
    site(j) = float(gtrm(T1s[j], T2s[j]))
    product = _scaled_dense_transfer_product(site, length(T1s))
    if isnothing(product)
        W = _wide_transfer_type(T1s, T2s)
        wide_site(j) = _wide_site_transfer(T1s[j], T2s[j], W)
        cell, logscale = _scaled_dense_transfer_product(wide_site, length(T1s))
        radius = abs(_dominant_eigenvalue_dense(_narrow_transfer_problem(cell); overwrite=true))
        return Float64(logscale + log(radius))
    end
    cell, logscale = product
    return logscale + log(abs(_dominant_eigenvalue_dense(cell; overwrite=true)))
end

function _scalar_log_overlap(bra, ket)
    value = dot(vec(bra), vec(ket))
    magnitude = abs(value)
    if _weak_scalar_overlap(bra, ket, magnitude)
        W = value isa Real ? BigFloat : Complex{BigFloat}
        return Float64(log(abs(dot(W.(vec(bra)), W.(vec(ket))))))
    end
    return log(magnitude)
end

# A scalar site can lose all its overlapping support during the local dot,
# before a prefix product has any chance to detect a weak nonzero entry.
# Disjoint support is still an exact zero and needs no wider arithmetic.
function _weak_scalar_overlap(bra, ket, magnitude::R) where {R}
    R <: Union{Float32, Float64} || return false
    floor = sqrt(floatmin(R))
    magnitude < floor || return false
    return any(zip(bra, ket)) do (a, b)
        return !iszero(a) && !iszero(b) && min(_max_component(a), _max_component(b)) < floor
    end
end

function _scaled_dense_transfer_product(site, n, scales=nothing)
    matrix = site(1)
    R = real(eltype(matrix))
    native = R <: Union{Float32, Float64}
    floor = native ? sqrt(floatmin(R)) : zero(R)
    logscale = 0.0
    for i in 1:n
        if i > 1
            local_transfer = site(i)
            native && _weak_transfer_entries(local_transfer, floor) && return nothing
            matrix *= local_transfer
        end
        scale = maximum(abs, matrix)
        native && (!isfinite(scale) || 0 < scale < floor) && return nothing
        # A later transfer can eliminate the dominant entries. Detect weak
        # entries before normalization or another product can erase them.
        native && _weak_transfer_entries(matrix, max(floor, floor * scale)) && return nothing
        logscale += log(scale)
        iszero(scale) || (matrix ./= scale)
        isnothing(scales) || (scales[i] = iszero(scale) ? one(scale) : scale)
    end
    return matrix, logscale
end

_max_component(x::Real) = abs(x)
_max_component(x::Complex) = max(abs(real(x)), abs(imag(x)))
_weak_transfer_entries(M, floor) = any(x -> 0 < _max_component(x) < floor, M)

function _wide_transfer_type(bra, ket)
    dim = maximum(size(A, 1) * size(B, 1) for (A, B) in zip(bra, ket))
    dim <= 32 && length(bra) <= div(2^20, dim^3) || throw(ArgumentError(
        "the mixed transfer exceeds the work budget for widened-exponent contraction"))
    T = promote_type(mapreduce(eltype, promote_type, bra), mapreduce(eltype, promote_type, ket))
    return T <: Real ? BigFloat : Complex{BigFloat}
end

function _wide_site_transfer(bra, ket, ::Type{W}) where {W}
    l1, d, r1 = size(bra)
    l2, d2, r2 = size(ket)
    d == d2 || throw(DimensionMismatch("mixed transfer physical dimensions must match"))
    A, B = W.(bra), W.(ket)
    matrix = zeros(W, l2, l1, r2, r1)
    @inbounds for j1 in 1:r1, j2 in 1:r2, i1 in 1:l1, i2 in 1:l2, s in 1:d
        matrix[i2, i1, j2, j1] += conj(A[i1, s, j1]) * B[i2, s, j2]
    end
    return reshape(matrix, l1 * l2, r1 * r2)
end

function _narrow_transfer_problem(cell)
    narrow = (eltype(cell) <: Real ? Float64 : ComplexF64).(cell)
    # Rounding a subnormal entry can change the leading root even when some
    # eigenvalues are finite. Never silently discard that channel.
    lost = any(zip(cell, narrow)) do (wide, value)
        return (!iszero(real(wide)) && abs(real(value)) < floatmin(Float64)) ||
               (!iszero(imag(wide)) && abs(imag(value)) < floatmin(Float64))
    end
    lost && throw(ArgumentError(
        "the scaled mixed transfer matrix is outside the dense eigensolver's exponent range"))
    return narrow
end

# Choose the scaling once using a warmup sweep. Applying the same positive
# factors to every Krylov vector keeps the eigensolver's map linear.
function _scaled_chain_transfer_action(T1s, T2s, seed; dir)
    R = real(eltype(seed))
    scales = Vector{R}(undef, length(T1s))
    current = seed / norm(seed)
    sites = dir === :r ? reverse(eachindex(T1s)) : eachindex(T1s)
    for i in sites
        current = apply_transfer(T1s[i], T2s[i], current; dir)
        s = maximum(abs, current)
        scales[i] = iszero(s) ? one(R) : s
        current ./= scales[i]
    end
    # Fold the fixed positive scale into both tensors once so that each
    # Krylov action can reuse the ordinary workspace contraction.
    roots = sqrt.(scales)
    rescale(tensors) = [isone(r) ? A : A ./ r for (A, r) in zip(tensors, roots)]
    a = rescale(T1s)
    b = T1s === T2s ? a : rescale(T2s)
    return _chain_transfer_action(a, b; dir), sum(log, scales)
end

# Retain the phase for callers that must restore the scale of a tensor network.
_dominant_chain_eigenvalue(T1s, T2s; logabs::Bool=false, kwargs...) =
    _dominant_chain_eigenvalue(Val(logabs), T1s, T2s; kwargs...)

function _dominant_chain_eigenvalue(
    ::Val{logabs},
    T1s::AbstractVector{<:AbstractArray{<:Number, 3}},
    T2s::AbstractVector{<:AbstractArray{<:Number, 3}};
    dense_threshold::Integer=_CHAIN_EIG_DENSE_THRESHOLD,
    dense_size::Integer=0,
    tol::Union{Nothing,Real}=nothing,
    maxiter::Union{Nothing,Integer}=nothing,
    strict::Bool=false,
) where {logabs}
    n = length(T1s)
    n == length(T2s) || throw(ArgumentError(
        "T1s and T2s have different lengths: $n vs $(length(T2s))"
    ))
    n > 0 || throw(ArgumentError("T1s and T2s must be non-empty"))

    χL_T1 = size(T1s[1], 1)
    χR_T1 = size(T1s[end], 3)
    χL_T2 = size(T2s[1], 1)
    χR_T2 = size(T2s[end], 3)
    χL_T1 == χR_T1 && χL_T2 == χR_T2 || throw(DimensionMismatch(
        "chain transfer not square: T1 has left=$χL_T1 right=$χR_T1, " *
        "T2 has left=$χL_T2 right=$χR_T2"
    ))

    T = promote_type(eltype(T1s[1]), eltype(T2s[1]))
    R = real(float(T))
    same_cell = T1s === T2s
    bra, ket, logsite = if logabs
        a, la = _bounded_transfer_cell(T1s, R)
        b, lb = same_cell ? (a, la) : _bounded_transfer_cell(T2s, R)
        a, b, la + lb
    else
        T1s, T2s, zero(R)
    end
    # The dense path builds interior transfer matrices as well as the seam.
    dense_allowed() = all(size(A, 1) * size(B, 1) <= _DENSE_TRANSFER_LIMIT
                          for (A, B) in zip(bra, ket))
    dense_value(a, b) = logabs ? logsite + _log_chain_radius_dense(a, b) :
                                _dominant_eigenvalue_dense(gtrm(a, b); overwrite=true)
    if (max(χL_T1, χL_T2) <= dense_threshold || χL_T1 * χL_T2 <= dense_size) && dense_allowed()
        return dense_value(bra, ket)
    end

    # Rotate both cells together to use the smallest virtual product space.
    # Keep the existing seam on ties and preserve the workspace precision.
    seam = n
    for j in 1:n-1
        d1, d2 = size(bra[j], 3), size(ket[j], 3)
        if d1 * d2 < χR_T1 * χR_T2 &&
           promote_type(eltype(bra[j+1]), eltype(ket[j+1])) === T
            seam = j
            χR_T1, χR_T2 = d1, d2
        end
    end
    cell1 = seam == n ? bra : _rotate_tensor_cell(bra, seam)
    cell2 = seam == n ? ket : _rotate_tensor_cell(ket, seam)

    seed = zeros(T, χR_T2, χR_T1)
    @inbounds for i in 1:min(χR_T2, χR_T1)
        seed[i, i] = one(T)
    end
    if !same_cell
        # For two different states the (rectangular) identity can lie in an invariant
        # subspace of the mixed transfer that excludes its dominant eigenvector, e.g. when
        # the states differ by a sign gauge on the virtual bond; Arnoldi then converges,
        # with a small residual, to the wrong eigenvalue. A fixed, reproducible
        # unstructured component removes that structure. The self-transfer keeps the
        # identity, which is its fixed point in canonical form.
        _add_unstructured_seed!(seed)
    end

    # An absolute residual test alone can accept an arbitrary Ritz value
    # if raw tensors have an overall small scalar. Long log-overlap
    # contractions scale at each site instead of probing a raw cell product.
    apply_cell, scale, logsweep = if logabs && n >= 16
        f, logfactor = _scaled_chain_transfer_action(cell1, cell2, seed; dir=:r)
        f, one(R), logfactor
    else
        f = _chain_transfer_action(cell1, cell2; dir=:r)
        s = strict || logabs ? norm(f(seed)) / norm(seed) : one(R)
        if logabs && !(sqrt(floatmin(R)) <= s <= sqrt(floatmax(R)))
            scaled, logfactor = _scaled_chain_transfer_action(cell1, cell2, seed; dir=:r)
            scaled, one(R), logfactor
        else
            (strict || logabs) && isfinite(s) && s > 0 || (s = one(s))
            f, s, zero(R)
        end
    end
    strict && isnothing(tol) && (tol = max(1e-14, 10 * eps(real(float(T)))))
    opts = _krylov_opts(; tol, maxiter)
    vals, _, info = _chain_eigsolve(apply_cell, seed, scale, opts)
    if info.converged < 1
        strict && error("dominant chain eigenvalue Krylov solver did not converge")
        if !dense_allowed()
            @warn "Dominant chain eigenvalue Krylov solver did not converge; returning NaN" info
            return NaN
        end
        @warn "Dominant chain eigenvalue Krylov solver did not converge; " *
              "falling back to dense path" info
        return dense_value(cell1, cell2)
    end
    logabs && return logsite + logsweep + log(scale) + log(abs(vals[1]))
    return scale * vals[1]
end

function _chain_eigsolve(apply_cell::F, seed, scale, opts) where {F}
    dims = size(seed)
    f = v -> vec(apply_cell(reshape(v, dims)))
    action = isone(scale) ? f : (v -> (y = f(v); y ./= scale))
    return eigsolve(action, vec(seed), 1, :LM; ishermitian=false, opts...)
end

# Deterministic quasi-random entries (no RNG state), same magnitude as the identity part.
function _add_unstructured_seed!(seed::AbstractMatrix{T}) where {T}
    m, n = size(seed)
    @inbounds for j in 1:n, i in 1:m
        x = sin(1.0 + 1.6180339887 * i + 2.7182818285 * j + 0.5772156649 * i * j)
        if T <: Complex
            y = cos(0.5 + 2.2360679775 * i + 1.4142135624 * j + 0.3183098862 * i * j)
            seed[i, j] += T(x, y) / 2
        else
            seed[i, j] += T(x) / 2
        end
    end
    return seed
end

function _dominant_eigenvalue_dense(trmat::AbstractMatrix; overwrite=false)
    values = overwrite && trmat isa StridedMatrix{<:LinearAlgebra.BlasFloat} ?
             eigvals!(trmat) : eigvals(trmat)
    return argmax(abs, values)
end
