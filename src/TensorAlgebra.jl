#---------------------------------------------------------------------------------------------------
# Basic Tensor Multiplication
#---------------------------------------------------------------------------------------------------
"""
    tensor_lmul!(λ, Γ)

Multiply a tensor by a diagonal matrix built from `λ` on its leftmost bond.

Parameters:
- `λ`
  Vector of coefficients to apply on the leftmost virtual leg.
- `Γ`
  Tensor whose first dimension must have length `length(λ)`.

Returns:
- The mutated tensor `Γ`.

Notes:
- This is an in-place helper used throughout the package.
- The tensor is reshaped internally into matrix form, multiplied, and then left
  in its original array storage.
"""
function tensor_lmul!(λ::AbstractVector{<:Number}, Γ::AbstractArray)
    α = size(Γ, 1)
    Γ_reshaped = reshape(Γ, α, :)
    Γ_reshaped .= λ .* Γ_reshaped
end
#---------------------------------------------------------------------------------------------------
"""
    tensor_rmul!(Γ, λ)

Multiply a tensor by a diagonal matrix built from `λ` on its rightmost bond.

Parameters:
- `Γ`
  Tensor whose last dimension must have length `length(λ)`.
- `λ`
  Vector of coefficients to apply on the rightmost virtual leg.

Returns:
- The mutated tensor `Γ`.

Notes:
- This is the right-bond companion of [`tensor_lmul!`](@ref).
- The operation is in place.
"""
function tensor_rmul!(Γ::AbstractArray, λ::AbstractVector{<:Number})
    β = size(Γ)[end]
    Γ_reshaped = reshape(Γ, :, β)
    Γ_reshaped .= Γ_reshaped .* reshape(λ, 1, :)
end

function _finite_entries(x, name::AbstractString)
    all(isfinite, x) || throw(ArgumentError("$name must contain only finite values"))
    return nothing
end

function _support_tol(vals::AbstractVector{<:Number}; atol::Real=ZEROTOL, rtol::Real=sqrt(eps(Float64)))
    mags = Float64.(abs.(vals))
    scale = isempty(mags) ? 0.0 : maximum(mags)
    return max(Float64(atol), Float64(rtol) * scale)
end

"""
    BondStat

Concrete struct holding truncation statistics for a single bond.
"""
struct BondStat
    bond::Int
    chi_req::Int
    chi_keep::Int
    discarded_weight::Float64
    saturated::Bool
    target_met::Bool
    smallest_kept_sv::Float64
    largest_discarded_sv::Float64
end

function _safe_reciprocal(
    vals::AbstractVector{<:Number};
    atol::Real=ZEROTOL,
    rtol::Real=eps(Float64),
)
    _finite_entries(vals, "Schmidt values")
    T = promote_type(eltype(vals), Float64)
    invvals = Vector{T}(undef, length(vals))
    tol = _support_tol(vals; atol, rtol)
    for i in eachindex(vals)
        invvals[i] = abs(vals[i]) > tol ? inv(T(vals[i])) : zero(T)
    end
    return invvals
end

function _renormalize_singular_values!(S::AbstractVector)
    isempty(S) && throw(ArgumentError("cannot renormalize empty singular-value vector"))
    nrm = norm(S)
    isfinite(nrm) && nrm > 0 || throw(ArgumentError("cannot renormalize singular values with zero or non-finite norm"))
    S ./= nrm
    return S
end
#---------------------------------------------------------------------------------------------------
function _physical_leg_blas(umat, Γ)
    T = eltype(Γ)
    Dl = size(Γ, 1)
    # Wide physical legs and skinny slabs benefit from TensorOperations'
    # packed multiply. Use the slab kernel for small, reasonably shaped maps.
    Dl >= 4 && max(size(umat)...) <= min(128, 8Dl) || return false
    return T <: LinearAlgebra.BlasFloat && umat isa StridedMatrix{T} &&
           Γ isa StridedArray{T,3} && stride(umat, 1) == stride(Γ, 1) == 1
end

function _physical_leg_dims(umat, Γ)
    Dl, d, Dr = size(Γ)
    size(umat, 2) == d || throw(DimensionMismatch(
        "umat is $(size(umat)) but Γ has physical dim $d"))
    return (Dl, size(umat, 1), Dr)
end

# The destination must not alias either input. Each slice can have its own leading
# dimension, for example when writing into an endpoint channel block.
function _physical_leg_slabs!(dest, umat, Γ)
    umat_t = transpose(umat)
    for r in axes(Γ, 3)
        mul!(view(dest, :, :, r), view(Γ, :, :, r), umat_t)
    end
    return dest
end

function _physical_leg_mul!(dest, umat, Γ)
    dims = _physical_leg_dims(umat, Γ)
    size(dest) == dims || throw(DimensionMismatch(
        "destination is $(size(dest)) but the physical contraction has shape $dims"))
    if umat isa Diagonal
        dest .= Γ .* reshape(umat.diag, 1, :, 1)
        return dest
    end
    if _physical_leg_blas(umat, Γ) && dest isa StridedArray{eltype(Γ),3} && stride(dest, 1) == 1
        return _physical_leg_slabs!(dest, umat, Γ)
    end
    dest .= tensor_umul(umat, Γ)
    return dest
end

"""
    tensor_umul(umat, Γ) 

Apply a dense operator `umat` to the physical leg of a local three-leg tensor.

Parameters:
- `umat`
  Dense operator acting on the physical Hilbert space.
- `Γ`
  Local tensor with shape `(Dl, d, Dr)`, where the second index is the physical
  leg acted on by `umat`.

Returns:
- A new tensor of shape `(Dl, size(umat, 1), Dr)`.

Notes:
- This is not in-place.
- The number of columns of `umat` must match the physical dimension `d`.
"""
function tensor_umul(umat::AbstractMatrix, Γ::AbstractArray{<:Number, 3})
    if _physical_leg_blas(umat, Γ)
        dest = Array{eltype(Γ)}(undef, _physical_leg_dims(umat, Γ))
        return _physical_leg_slabs!(dest, umat, Γ)
    end
    @tensor Γ_new[:] := umat[-2,1] * Γ[-1,1,-3]
    Γ_new
end

function tensor_umul(umat::Diagonal, Γ::AbstractArray{<:Number,3})
    _physical_leg_dims(umat, Γ)
    return Γ .* reshape(umat.diag, 1, :, 1)
end

"""
    tensor_umul!(umat, Γ)

Apply a dense operator `umat` to the physical leg of a local three-leg tensor
in place.

Parameters:
- `umat`
  Dense operator acting on the physical Hilbert space.
- `Γ`
  Local tensor with shape `(Dl, d, Dr)`, which is mutated in place.

Returns:
- The mutated tensor `Γ`.

Notes:
- This uses a pre-allocated temporary buffer and copies the result back into
  `Γ`, avoiding replacement of the array reference in the parent `iMPS`.
"""
function tensor_umul!(umat::AbstractMatrix, Γ::AbstractArray{<:Number, 3})
    Dl, d, Dr = size(Γ)
    size(umat) == (d, d) ||
        throw(DimensionMismatch("umat is $(size(umat)) but Γ has physical dim $d"))
    # The previous @tensor implementation allocated a full (Dl, d, Dr)
    # temporary on every call — the iTEBD hot path. Loop over the rightmost
    # axis instead and use mul! into a single (Dl, d) buffer, dropping the
    # per-call allocation from O(Dl·d·Dr) to O(Dl·d).
    Γ_new_slice = Array{eltype(Γ)}(undef, Dl, d)
    umat_t = transpose(umat)
    @inbounds for β in 1:Dr
        Γ_slice = view(Γ, :, :, β)
        mul!(Γ_new_slice, Γ_slice, umat_t)
        copyto!(Γ_slice, Γ_new_slice)
    end
    return Γ
end

#---------------------------------------------------------------------------------------------------
# Tensor Grouping
#---------------------------------------------------------------------------------------------------
"""
    tensor_group_2(ΓA, ΓB) 

Group two neighboring local tensors into a single three-leg block tensor.

Parameters:
- `ΓA`, `ΓB`
  Neighboring local tensors with matching internal bond dimensions.

Returns:
- A grouped tensor with shape `(Dl, dA * dB, Dr)`.

Notes:
- The two physical dimensions are fused into a single composite physical leg.
"""
function tensor_group_2(ΓA::AbstractArray{<:Number, 3}, ΓB::AbstractArray{<:Number, 3})
    α, d1, χ = size(ΓA)
    d2 = size(ΓB, 2)
    β = size(ΓB, 3)
    tensor = reshape(ΓA, α*d1, χ) * reshape(ΓB, χ, d2*β)
    reshape(tensor, α, d1*d2, β)
end
#---------------------------------------------------------------------------------------------------
"""
    tensor_group_3(ΓA, ΓB, ΓC) 

Group three neighboring local tensors into one three-leg block tensor.

Parameters:
- `ΓA`, `ΓB`, `ΓC`
  Consecutive local tensors with compatible internal bond dimensions.

Returns:
- A grouped tensor whose physical leg is the product of the three local
  physical dimensions.
"""
function tensor_group_3(ΓA::AbstractArray, ΓB::AbstractArray, ΓC::AbstractArray)
    α, β = size(ΓA, 1), size(ΓC, 3)
    χ1, χ2 = size(ΓA, 3), size(ΓB, 3)
    tensor = reshape(ΓA, :, χ1) * reshape(ΓB, χ1, :)
    tensor = reshape(tensor, :, χ2) * reshape(ΓC, χ2, :)
    reshape(tensor, α, :, β)
end
#---------------------------------------------------------------------------------------------------
"""
    tensor_group(Γs) 

Group a contiguous list of local tensors into a single three-leg block tensor.

Parameters:
- `Γs`
  Vector of local three-leg tensors with compatible neighboring bond
  dimensions.

Returns:
- A grouped tensor with the same left and right bond dimensions as the first and
  last tensors, and with a fused physical leg.

Notes:
- This is the basic grouping primitive used before block SVDs and gate
  application.
- For `length(Γs) == 1`, a copy of the input tensor is returned.
"""
function tensor_group(Γs::AbstractVector{<:AbstractArray{<:Number, 3}})
    @inbounds tensor = Γs[1]
    n = length(Γs) 
    isone(n) && return copy(tensor)
    @inbounds for i in 2:n
        χ = size(Γs[i], 1) 
        tensor = reshape(tensor, :, χ) * reshape(Γs[i], χ, :)
    end
    @inbounds α, β = size(Γs[1], 1), size(Γs[n], 3)
    reshape(tensor, α, :, β)
end

#---------------------------------------------------------------------------------------------------
# Tensor Decomposition
#---------------------------------------------------------------------------------------------------
function _svd_with_fallback(mat::AbstractMatrix)
    try
        svd(mat)
    catch e
        if e isa LAPACKException
            ϵ = SVDTOL * max(norm(mat), 1.0)
            perturbed = copy(mat)
            for i in 1:min(size(mat)...)
                perturbed[i, i] += ϵ
            end
            svd(perturbed; alg=LinearAlgebra.DivideAndConquer())
        else
            rethrow(e)
        end
    end
end

_svd_retained_count(vals, maxdim, svd_min) =
    isempty(vals) ? 0 : max(1, min(maxdim, count(>=(svd_min), vals)))

function _retained_svd_factors(res, len, renormalize)
    S = res.S[1:len]
    renormalize && _renormalize_singular_values!(S)
    return res.U[:, 1:len], S, res.Vt[1:len, :]
end

function _iterative_svd_trim(
    mat::AbstractMatrix;
    maxdim::Integer=MAXDIM,
    svd_min::Real=SVDTOL,
    renormalize::Bool=false,
)
    m, n = size(mat)
    k = min(maxdim, min(m, n))
    T = eltype(mat)
    SType = typeof(sqrt(float(real(zero(T)))))

    # Gram eigenvalues are the squared singular values. Work on the smaller
    # side, applying the Gram operator without forming it.
    maxabs = maximum(abs, mat)
    if maxabs > 0 && minimum(abs, mat) / maxabs < sqrt(eps(Float64))
        @warn "iterative SVD path used on a potentially ill-conditioned matrix; " *
              "the Gram-matrix approach squares condition numbers and may lose accuracy"
    end

    factor = m <= n ? mat : mat'
    f = x -> factor * (factor' * x)
    v0 = randn(T, size(factor, 1))
    # Scale the tolerance for σ², with machine precision as its floor.
    eig_tol = max(svd_min^2, eps(real(SType)))
    # KrylovKit needs krylovdim ≥ k, including for maxdim above its default 30.
    kdim = min(max(30, k + 5), length(v0))
    vals, vecs, info = eigsolve(f, v0, k, :LM; ishermitian=true, tol=eig_tol, krylovdim=kdim)
    if info.converged < min(k, length(vals))
        @warn "Iterative SVD eigsolve did not fully converge" info=info wanted=k
    end

    # Clip negative eigenvalues from numerical noise, but keep at least the
    # leading Ritz value to match the dense path when every singular value is
    # below svd_min.
    svals = SType[sqrt(max(real(val), 0.0)) for val in vals]
    len = _svd_retained_count(svals, maxdim, svd_min)
    kept = sortperm(svals; rev=true)[1:len]
    S = svals[kept]
    if any(s -> 0 < s <= ZEROTOL, S)
        return svd_trim(mat; maxdim, svd_min, renormalize)
    end

    Q = hcat(vecs[kept]...)
    if m <= n
        # Vt = S⁻¹ * U' * mat
        U_mat = Q
        V_mat = similar(mat, len, n)
        for i in 1:len
            if S[i] > 0
                V_mat[i, :] = (U_mat[:, i]' * mat) / S[i]
            else
                V_mat[i, :] .= zero(T)
            end
        end
    else
        # U = mat * V * S⁻¹
        U_mat = similar(mat, m, len)
        for i in 1:len
            if S[i] > 0
                U_mat[:, i] = (mat * Q[:, i]) / S[i]
            else
                U_mat[:, i] .= zero(T)
            end
        end
        V_mat = Q'
    end

    renormalize && _renormalize_singular_values!(S)
    return U_mat, S, V_mat
end

"""
    svd_trim(mat; maxdim, svd_min, renormalize, use_iterative)

Compute an SVD of `mat` and truncate the spectrum.

Parameters:
- `mat`
  Dense matrix to decompose.

Keyword arguments:
- `maxdim`
  Maximum number of singular values to keep.
- `svd_min`
  Singular-value threshold. Singular values below this threshold are discarded.
- `renormalize`
  If `true`, renormalize the retained singular values after truncation.
- `use_iterative`
  If `true`, use an iterative Krylov-based SVD instead of dense LAPACK.
  This is beneficial when `maxdim` is much smaller than the matrix dimensions.
  If `nothing`, the method is chosen automatically based on matrix size and
  `maxdim`. The default is `false`.

Returns:
- `(U, S, V)` where `U * Diagonal(S) * V` is the truncated decomposition.

Notes:
- The routine first tries Julia's default `svd`.
- If LAPACK throws an exception, a small diagonal perturbation is added and the
  decomposition is retried with divide-and-conquer.
- The truncation rule is "keep values until hitting either `svd_min` or
  `maxdim`".
- Iterative SVD uses KrylovKit's `eigsolve` on the Gram matrix and is most
  efficient when only a few leading singular values are needed from a large
  matrix.
"""
function svd_trim(
    mat::AbstractMatrix;
    maxdim::Integer=MAXDIM,
    svd_min::Real=SVDTOL,
    renormalize::Bool=false,
    use_iterative::Union{Bool,Nothing}=false,
)
    maxdim > 0 || throw(ArgumentError("maxdim must be positive"))
    isfinite(svd_min) && svd_min >= 0 || throw(ArgumentError("svd_min must be finite and non-negative"))
    _finite_entries(mat, "SVD input matrix")

    m, n = size(mat)
    # Auto-select iterative only when maxdim is extremely small relative to matrix dimensions
    if isnothing(use_iterative)
        use_iterative = maxdim < min(m, n) ÷ 10 && min(m, n) > 200
    end

    if use_iterative
        return _iterative_svd_trim(mat; maxdim, svd_min, renormalize)
    end

    res = _svd_with_fallback(mat)
    return _retained_svd_factors(res, _svd_retained_count(res.S, maxdim, svd_min), renormalize)
end
#---------------------------------------------------------------------------------------------------
"""
    _discarded_weight_choice(s; mindim=1, maxdim=MAXDIM, truncerr=0.0, svd_min=0.0)

Choose the kept bond dimension directly from a singular-value spectrum `s`.

This internal helper normalizes the weights `abs2.(s)`, finds the smallest
`χ_req` with discarded weight at most `truncerr`, and then applies the requested
bounds. The optional `svd_min` acts as an additional absolute floor on kept
singular values after the discarded-weight target is evaluated.
"""
function _discarded_weight_choice(
    s::AbstractVector;
    mindim::Integer=1,
    maxdim::Integer=MAXDIM,
    truncerr::Real=0.0,
    svd_min::Real=0.0
)
    mindim > 0 || throw(ArgumentError("mindim must be positive"))
    maxdim > 0 || throw(ArgumentError("maxdim must be positive"))
    maxdim >= mindim || throw(ArgumentError("maxdim must be at least mindim"))
    truncerr >= 0 || throw(ArgumentError("truncerr must be non-negative"))
    svd_min >= 0 || throw(ArgumentError("svd_min must be non-negative"))
    mindim_i = Int(mindim)
    maxdim_i = Int(maxdim)
    truncerr_f = Float64(truncerr)
    svd_min_f = Float64(svd_min)
    target = truncerr_f * (1 + eps(Float64))

    n = length(s)
    n == 0 && return (
        chi_req=0,
        chi_keep=0,
        weights=Float64[],
        discarded_weight=0.0,
        saturated=false,
        target_met=true,
        smallest_kept_sv=0.0,
        largest_discarded_sv=0.0,
    )

    scale = Float64(maximum(abs, s))
    isfinite(scale) || throw(ArgumentError("singular values must be finite"))
    scale > 0 || return (
        chi_req=1,
        chi_keep=1,
        weights=zeros(Float64, n),
        discarded_weight=0.0,
        saturated=false,
        target_met=true,
        smallest_kept_sv=Float64(abs(s[1])),
        largest_discarded_sv=n > 1 ? Float64(abs(s[2])) : 0.0,
    )

    probs = Vector{Float64}(undef, n)
    chi_by_floor = 0
    use_floor = svd_min_f > 0
    total_weight = 0.0
    @inbounds for i in 1:n
        value = abs(s[i])
        probs[i] = abs2(Float64(value) / scale)
        total_weight += probs[i]
        if use_floor && value >= svd_min_f
            chi_by_floor += 1
        end
    end
    probs ./= total_weight

    # Sum from the smallest values so a tiny physical tail is still visible
    # when the kept weight rounds to one.
    chi_req = n
    tail = 0.0
    @inbounds for i in n:-1:2
        candidate = tail + probs[i]
        candidate <= target || break
        tail = candidate
        chi_req = i - 1
    end

    chi_keep = min(n, clamp(chi_req, mindim_i, maxdim_i))
    if use_floor
        chi_keep = min(chi_keep, max(chi_by_floor, min(mindim_i, n)))
    end

    discarded_weight = 0.0
    @inbounds for i in n:-1:chi_keep+1
        discarded_weight += probs[i]
    end
    (
        chi_req=chi_req,
        chi_keep=chi_keep,
        weights=probs,
        discarded_weight=discarded_weight,
        saturated=chi_req > maxdim_i,
        target_met=discarded_weight <= target,
        smallest_kept_sv=Float64(abs(s[chi_keep])),
        largest_discarded_sv=chi_keep < n ? Float64(abs(s[chi_keep + 1])) : 0.0,
    )
end

function _svd_rank_choice(mat; maxdim, mindim, truncerr, svd_min)
    _finite_entries(mat, "SVD input matrix")
    result = _svd_with_fallback(mat)
    return result, _discarded_weight_choice(result.S; mindim, maxdim, truncerr, svd_min)
end

function _svd_truncate_by_error(
    mat::AbstractMatrix;
    maxdim::Integer=MAXDIM,
    mindim::Integer=1,
    truncerr::Real=0.0,
    svd_min::Real=0.0,
    renormalize::Bool=false
)
    res, choice = _svd_rank_choice(mat; maxdim, mindim, truncerr, svd_min)
    U, S, V = _retained_svd_factors(res, choice.chi_keep, renormalize)
    return U, S, V, choice
end
#---------------------------------------------------------------------------------------------------
"""
    tensor_svd(T; maxdim, mindim, truncerr, svd_min, renormalize, return_stats)

Perform an SVD of a four-leg block tensor by fusing its left and right halves.

Parameters:
- `T`
  Four-leg tensor with shape `(Dl, d1, d2, Dr)`.

Keyword arguments:
- `maxdim`, `mindim`, `truncerr`, `svd_min`, `renormalize`
  Passed through to the relevant internal SVD truncation rule.

Returns:
- `(U, S, V)` where:
  `U` has shape `(Dl, d1, χ)`,
  `S` is the retained singular-value vector,
  `V` has shape `(χ, d2, Dr)`.

Notes:
- This is the core two-site decomposition primitive used after local gate
  application.
"""
function tensor_svd(
    T::AbstractArray{<:Number, 4};
    maxdim::Integer=MAXDIM,
    mindim::Integer=1,
    truncerr::Union{Nothing,Real}=nothing,
    svd_min::Real=SVDTOL,
    renormalize::Bool=false,
    return_stats::Bool=false
)
    α, d1, d2, β = size(T)
    mat = reshape(T, α*d1, :)
    if isnothing(truncerr)
        u, S, v = svd_trim(mat; maxdim, svd_min, renormalize)
        stats = nothing
    else
        u, S, v, stats = _svd_truncate_by_error(
            mat;
            maxdim,
            mindim,
            truncerr,
            svd_min,
            renormalize,
        )
    end
    U = reshape(u, α, d1, :)
    V = reshape(v, :, d2, β)
    return_stats ? (U, S, V, stats) : (U, S, V)
end
#---------------------------------------------------------------------------------------------------
"""
    tensor_decomp!(Γ, λl, n; maxdim, mindim, truncerr, svd_min, renormalize)

Decompose a grouped block tensor back into `n` site-local stored tensors.

Parameters:
- `Γ`
  Grouped three-leg tensor representing `n` consecutive sites.
- `λl`
  Schmidt values on the left bond entering that block.
- `n`
  Number of sites into which the grouped tensor should be decomposed.

Keyword arguments:
- `maxdim`, `mindim`, `truncerr`, `svd_min`, `renormalize`
  Truncation and normalization controls forwarded to the internal SVD steps.

Returns:
- `(Γs, λs)` where `Γs` is a vector of `n` stored local tensors and `λs` is the
  vector of Schmidt spectra on the `n - 1` internal bonds.

Notes:
- The local physical dimension is inferred by assuming the fused physical leg of
  `Γ` has size `d^n`.
- The returned local tensors follow the package storage convention with absorbed
  right Schmidt values.
"""
function tensor_decomp!(
    Γ::AbstractArray{<:Number, 3},
    λl::AbstractVector{<:Real},
    n::Integer; kwargs...
)
    n > 0 || throw(ArgumentError("tensor_decomp! requires n > 0 (got $n)"))
    d = round(Int, size(Γ, 2)^(1/n))
    d^n == size(Γ, 2) || throw(ArgumentError(
        "inferred physical dimension d=$d does not satisfy d^$n == $(size(Γ, 2)); " *
        "grouped tensor has malformed physical leg size"
    ))
    return _tensor_decomp!(Γ, λl, fill(d, n); kwargs...)
end

function _tensor_decomp!(
    Γ::AbstractArray{<:Number, 3},
    λl::AbstractVector{<:Real},
    dims::AbstractVector{<:Integer};
    maxdim::Integer=MAXDIM,
    mindim::Integer=1,
    truncerr::Union{Nothing,Real}=nothing,
    svd_min::Real=SVDTOL,
    renormalize::Bool=false,
    return_stats::Bool=false,
    bond_indices::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    atol::Real=ZEROTOL,
    rtol::Real=eps(Float64),
)
    n = length(dims)
    β = size(Γ, 3)
    if n == 1
        # Single-site unit cell: no internal bonds to decompose. Return Γ as
        # the only site tensor with an empty λ vector (n - 1 = 0 bonds).
        Γs = [copy(Γ)]
        λs = Vector{Vector{eltype(λl)}}()
        return return_stats ? (Γs, λs, BondStat[]) : (Γs, λs)
    end
    Γs = Vector{Array{eltype(Γ), 3}}(undef, n)
    λs = Vector{Vector{eltype(λl)}}(undef, n-1)
    bond_stats = return_stats ? BondStat[] : nothing
    Ti, λi = Γ, λl
    for i in 1:n-1
        split = tensor_svd(reshape(Ti, size(Ti, 1), dims[i], :, β);
                           maxdim, mindim, truncerr, svd_min, renormalize, return_stats)
        Ai, Λ, Ti = split
        if return_stats && !isnothing(split[4])
            stats = split[4]
            bond = isnothing(bond_indices) ? i : bond_indices[i]
            push!(bond_stats, BondStat(
                bond,
                stats.chi_req,
                stats.chi_keep,
                stats.discarded_weight,
                stats.saturated,
                stats.target_met,
                stats.smallest_kept_sv,
                stats.largest_discarded_sv,
            ))
        end
        tensor_lmul!(_safe_reciprocal(λi; atol, rtol), Ai)
        tensor_rmul!(Ai, Λ)
        # The next cut needs the weighted right block. The final stored site
        # is already in the required convention and keeps the unweighted block.
        i < n - 1 && tensor_lmul!(Λ, Ti)
        Γs[i] = Ai
        λs[i] = Λ
        λi = Λ
    end
    Γs[n] = Ti
    return_stats ? (Γs, λs, bond_stats) : (Γs, λs)
end



#---------------------------------------------------------------------------------------------------
# General transfer matrix
#---------------------------------------------------------------------------------------------------
"""
    kraus_mat(KL, KU; dir=:r)

Matrix representation of the bilinear map defined by `kraus(KL, KU, ρ; dir)`.
The operator acts on the column-major vectorization of `ρ`.
"""
function kraus_mat(KL::AbstractArray{<:Number, 3}, KU::AbstractArray{<:Number, 3}; dir::Symbol=:r)
    if dir === :r
        @tensor out[:] := KU[-2, 1, -4] * KL[-1, 1, -3]
    elseif dir === :l
        @tensor out[:] := KU[-3, 1, -1] * KL[-4, 1, -2]
    else
        error("Illegal direction: $dir.")
    end
    a, b, c, d = size(out)
    return reshape(out, a*b, c*d)
end

"""
    gtrm(T1, T2)

Build the mixed transfer matrix between two local tensors.

If `T1` and `T2` are local three-leg tensors with virtual indices
`(α_{i-1}, α_i)` and `(β_{i-1}, β_i)`, this routine builds the dense matrix
representation of the mixed transfer operator

`E(T1, T2)_{(β_{i-1}, α_{i-1}), (β_i, α_i)} =
    sum_s conj(T1[α_{i-1}, s, α_i]) * T2[β_{i-1}, s, β_i]`.

Parameters:
- `T1`, `T2`
  Local three-leg tensors with compatible physical dimensions.

Returns:
- Dense matrix representation of the mixed transfer operator.

Notes:
- `gtrm(T, T)` is the ordinary transfer matrix of `T`.
- This matrix is the one-site building block used in overlap and fixed-point
  computations.
"""
function gtrm(T1::AbstractArray{<:Number, 3}, T2::AbstractArray{<:Number, 3})
    return kraus_mat(T2, conj(T1))
end
#---------------------------------------------------------------------------------------------------
"""
    gtrm(T1s, T2s)

Build the mixed transfer matrix for two full unit cells.

For unit cells `T1s = [T1^(1), ..., T1^(n)]` and `T2s = [T2^(1), ..., T2^(n)]`,
the returned matrix is the ordered product

`E_cell(T1s, T2s) = E(T1^(1), T2^(1)) * ... * E(T1^(n), T2^(n))`.

Parameters:
- `T1s`, `T2s`
  Vectors of local tensors representing two unit cells of the same length.

Returns:
- Dense matrix representation of the mixed transfer operator for the full unit
  cell.

Notes:
- This is the transfer matrix whose dominant eigenvalue is used by
  [`inner_product`](@ref) to define the overlap per unit cell.
"""
function gtrm(
    T1s::AbstractVector{<:AbstractArray{<:Number, 3}},
    T2s::AbstractVector{<:AbstractArray{<:Number, 3}}
)
    n = length(T1s)
    M = gtrm(T1s[1], T2s[1])
    for i in 2:n
        M = M * gtrm(T1s[i], T2s[i])
    end
    M
end

#---------------------------------------------------------------------------------------------------
# Matrix-free transfer-map application
#---------------------------------------------------------------------------------------------------
export apply_transfer, apply_chain_transfer

@inline _transfer_mul!(::Nothing, A, B) = A * B
@inline _transfer_mul!(dest, A, B) = mul!(dest, A, B)

@inline function _transfer_site_right(T1, T2, ρ, tmp, out, dual=adjoint)
    l1, d, r1 = size(T1)
    l2, _, r2 = size(T2)
    middle = _transfer_mul!(tmp, reshape(T2, l2*d, r2), ρ)
    return _transfer_mul!(out, reshape(middle, l2, d*r1),
                          dual(reshape(T1, l1, d*r1)))
end

@inline function _transfer_site_left(T1, T2, ρ, tmp, out, dual=adjoint)
    l1, d, r1 = size(T1)
    l2, _, r2 = size(T2)
    middle = _transfer_mul!(tmp, transpose(ρ), reshape(T2, l2, d*r2))
    # With a conjugated bra, conjugating the smaller result avoids a copy of
    # the full site tensor.
    result = _transfer_mul!(out, dual(reshape(middle, l1*d, r2)), reshape(T1, l1*d, r1))
    return dual === adjoint ? conj!(result) : result
end

"""
    apply_transfer(T1, T2, ρ; dir=:r)

Apply the single-site mixed transfer map E(T1, T2) to a matrix `ρ` without
materializing the dense transfer matrix `M` produced by `gtrm(T1, T2)`.

With `T1` of shape `(χL1, d, χR1)` and `T2` of shape `(χL2, d, χR2)`:

* `dir=:r` takes `ρ` of shape `(χR2, χR1)` to a matrix of shape `(χL2, χL1)`:

  `ρ'[a, b] = ∑_{a',b',s} T2[a, s, a'] * ρ[a', b'] * conj(T1[b, s, b'])`

* `dir=:l` takes `ρ` of shape `(χL2, χL1)` to a matrix of shape `(χR2, χR1)`
  via the left sweep, with `vec(result) = transpose(M) * vec(ρ)`. This
  preserves the bilinear pairing with the right sweep, including for complex
  mixed transfers.

Each call costs `O(d·χ³)` and is the matrix-free building block underlying the
fast `inner_product` Krylov path.
"""
function apply_transfer(
    T1::AbstractArray{<:Number, 3},
    T2::AbstractArray{<:Number, 3},
    ρ::AbstractMatrix;
    dir::Symbol=:r,
)
    return _apply_site_transfer(T1, T2, ρ, dir, adjoint)
end

function _apply_site_transfer(T1, T2, ρ, dir, dual)
    χL1, d, χR1 = size(T1)
    χL2, d2, χR2 = size(T2)
    d == d2 || throw(DimensionMismatch(
        "physical dimensions of T1 ($d) and T2 ($d2) must match"
    ))
    if dir === :r
        size(ρ) == (χR2, χR1) || throw(DimensionMismatch(
            "ρ has size $(size(ρ)); expected ($χR2, $χR1) for dir=:r"
        ))
        return _transfer_site_right(T1, T2, ρ, nothing, nothing, dual)
    elseif dir === :l
        size(ρ) == (χL2, χL1) || throw(DimensionMismatch(
            "ρ has size $(size(ρ)); expected ($χL2, $χL1) for dir=:l"
        ))
        return _transfer_site_left(T1, T2, ρ, nothing, nothing, dual)
    else
        throw(ArgumentError("Illegal direction: $dir."))
    end
end

"""
    apply_chain_transfer(T1s, T2s, ρ; dir=:r)
    apply_chain_transfer(ψ1, ψ2, ρ; dir=:r)
    apply_chain_transfer(ψ, ρ; dir=:r)

Apply the n-site unit-cell mixed transfer
`E_cell = E_1 · E_2 · … · E_n` to a matrix `ρ` via a site-by-site sweep,
without materializing any χ²×χ² intermediate.

`T1s` supplies the conjugated tensors and `T2s` supplies the unconjugated
tensors. The tensor lists must have equal nonzero length and matching
physical dimensions at every site. The dense iMPS methods use the stored
unit-cell tensors, with `apply_chain_transfer(ψ, ρ)` giving the self transfer.
For these periodic states, the input and result of either sweep have shape
`(χ₂, χ₁)`, where `χᵢ` is the wraparound bond dimension of `ψᵢ`.

Cost is `O(n·d·χ³)` per call versus `O(n·χ⁶)` for the dense product, with
identical numerical result up to roundoff. For `dir=:r` the sweep applies
`E_n` first, then `E_{n-1}`, …, then `E_1`, matching the matrix-product
ordering returned by `gtrm`. `dir=:l` sweeps from the first site to the last
and applies the transpose of that dense matrix in vectorized form. Both
sweeps leave `ρ` and the tensors intact and return a new matrix.
"""
function apply_chain_transfer(
    T1s::AbstractVector{<:AbstractArray{<:Number, 3}},
    T2s::AbstractVector{<:AbstractArray{<:Number, 3}},
    ρ::AbstractMatrix;
    dir::Symbol=:r,
)
    n = length(T1s)
    n == length(T2s) || throw(ArgumentError(
        "T1s and T2s have different lengths: $n vs $(length(T2s))"
    ))
    n > 0 || throw(ArgumentError("T1s and T2s must be non-empty"))
    current = ρ
    dir in (:r, :l) || throw(ArgumentError("Illegal direction: $dir."))
    for i in (dir === :r ? (n:-1:1) : (1:n))
        current = apply_transfer(T1s[i], T2s[i], current; dir)
    end
    return current
end

# Workspace used by the in-place transfer-chain sweep. Buffers are sized to the
# maximum intermediate needed across all sites, so a single workspace suffices
# even when bond dimensions vary inside the unit cell.
struct ChainTransferWorkspace{T<:Number}
    tmp::Vector{T}
    buf_a::Vector{T}      # ping-pong buffers for the running ρ
    buf_b::Vector{T}
end

function ChainTransferWorkspace(T::Type, T1s, T2s)
    n = length(T1s)
    n == length(T2s) > 0 || throw(ArgumentError("expected equally long nonempty tensor lists"))
    tmp_cap = 0
    rho_cap = 0
    for i in 1:n
        χL1, d, χR1 = size(T1s[i])
        χL2, _, χR2 = size(T2s[i])
        tmp_cap = max(tmp_cap, χL2 * d * χR1, χL1 * d * χR2)
        rho_cap = max(rho_cap, χR2 * χR1, χL2 * χL1)
    end
    ChainTransferWorkspace{T}(
        Vector{T}(undef, tmp_cap),
        Vector{T}(undef, rho_cap),
        Vector{T}(undef, rho_cap),
    )
end

# Convenience constructor: infer the element type from the input tensors.
ChainTransferWorkspace(T1s, T2s) = ChainTransferWorkspace(
    promote_type(eltype(T1s[1]), eltype(T2s[1])), T1s, T2s,
)

"""
    apply_chain_transfer!(ws, T1s, T2s, ρ; dir=:r)

In-place version of [`apply_chain_transfer`](@ref) that reuses the buffers
stored in `ws::ChainTransferWorkspace`. Returns a reshape view into one of the
workspace's ping-pong buffers; the returned matrix aliases workspace memory and
is invalidated on the next call.

The two directions have the same convention as `apply_chain_transfer`.
Both reuse the matrix multiplication buffers over all sites.
"""
function apply_chain_transfer!(
    ws::ChainTransferWorkspace{T},
    T1s::AbstractVector{<:AbstractArray{<:Number, 3}},
    T2s::AbstractVector{<:AbstractArray{<:Number, 3}},
    ρ::AbstractMatrix;
    dir::Symbol=:r,
) where {T}
    dir in (:r, :l) || throw(ArgumentError("Illegal direction: $dir."))
    n = length(T1s)
    n == length(T2s) || throw(ArgumentError(
        "T1s and T2s have different lengths: $n vs $(length(T2s))"
    ))
    n > 0 || throw(ArgumentError("T1s and T2s must be non-empty"))

    cur_rows, cur_cols = size(ρ)
    copyto!(view(ws.buf_a, 1:length(ρ)), vec(ρ))
    in_buf = ws.buf_a
    out_buf = ws.buf_b

    sites = dir === :r ? (n:-1:1) : (1:1:n)
    for i in sites
        χL1, d, χR1 = size(T1s[i])
        χL2, d2, χR2 = size(T2s[i])
        d == d2 || throw(DimensionMismatch(
            "physical dimensions of T1[$i] ($d) and T2[$i] ($d2) must match"
        ))
        expected = dir === :r ? (χR2, χR1) : (χL2, χL1)
        (cur_rows, cur_cols) == expected || throw(DimensionMismatch(
            "ρ shape mismatch at site $i: have ($cur_rows, $cur_cols), expected $expected"
        ))
        ρ_view = reshape(view(in_buf, 1:(cur_rows * cur_cols)), cur_rows, cur_cols)
        if dir === :r
            tmp = reshape(view(ws.tmp, 1:(χL2 * d * χR1)), χL2 * d, χR1)
            out = reshape(view(out_buf, 1:(χL2 * χL1)), χL2, χL1)
            _transfer_site_right(T1s[i], T2s[i], ρ_view, tmp, out)
            cur_rows, cur_cols = χL2, χL1
        else
            tmp = reshape(view(ws.tmp, 1:(χL1 * d * χR2)), χL1, d * χR2)
            out = reshape(view(out_buf, 1:(χR2 * χR1)), χR2, χR1)
            _transfer_site_left(T1s[i], T2s[i], ρ_view, tmp, out)
            cur_rows, cur_cols = χR2, χR1
        end
        in_buf, out_buf = out_buf, in_buf
    end
    return reshape(view(in_buf, 1:(cur_rows * cur_cols)), cur_rows, cur_cols)
end

function _chain_transfer_action(T1s, T2s; dir)
    workspace = ChainTransferWorkspace(T1s, T2s)
    # Krylov retains its iterates, so every call must return an owning array.
    return ρ -> copy(apply_chain_transfer!(workspace, T1s, T2s, ρ; dir))
end

# Materialize a square action in the column-major basis of its input.
function _materialize_linear_map(action, ::Type{T}, shape::Tuple) where {T}
    basis = zeros(T, shape)
    matrix = Matrix{T}(undef, length(basis), length(basis))
    for j in eachindex(basis)
        basis[j] = one(T)
        matrix[:, j] = vec(action(basis))
        basis[j] = zero(T)
    end
    return matrix
end

# In the center equation the carry is ordered as T1 × T2, while the library's
# left transfer uses T2 × T1. Transpose both sides to compute ∑ T1† X T2.
function _left_chain_transfer_action(T1s, T2s)
    workspace = ChainTransferWorkspace(T1s, T2s)
    # Materialize the transpose directly as the owning Krylov output.
    return X -> Matrix(transpose(apply_chain_transfer!(workspace, T1s, T2s, transpose(X); dir=:l)))
end

#---------------------------------------------------------------------------------------------------
# Normalization
#---------------------------------------------------------------------------------------------------
"""
    tensor_renormalize!(Γ)

Normalize a local tensor using the square root of its self-overlap.

Parameters:
- `Γ`
  Local three-leg tensor to normalize in place.

Returns:
- The mutated tensor `Γ`.

Notes:
- This helper uses [`inner_product`](@ref) on the single-tensor transfer matrix.
- It is primarily useful for low-level normalization workflows.
"""
function tensor_renormalize!(Γ::Array{<:Number, 3})
    Γ_norm = sqrt(inner_product(Γ))
    Γ ./= Γ_norm
end
