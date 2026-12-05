if !isdefined(@__MODULE__, :ExperimentalQRTEBD)
    include("ExperimentalQRTEBD.jl")
end

module ExperimentalGradedQRTEBD

using InfiniteTEBD: SVDTOL, _validate_truncation_args
using TensorKit: AbstractTensorMap, ComplexSpace, Trivial, Vect, block, blocks,
                 codomain, domain, norm, sectortype, svd_trunc!, truncrank, trunctol, ←
using ..ExperimentalQRTEBD: _projected_right_basis

# Experimental graded cut factorization. The reduced space retains sectors;
# final rank selection is a single TensorKit SVD across the projected blocks.
function _symmetric_qr_split(M::AbstractTensorMap, seed::AbstractTensorMap;
                             maxdim::Integer, cutoff::Real=SVDTOL,
                             projection_tol::Real, expansion::Integer=2)
    _validate_truncation_args(maxdim, 1, 0.0, cutoff)
    isfinite(projection_tol) && 0 <= projection_tol <= 1 ||
        throw(ArgumentError("projection_tol must be in [0, 1]"))
    expansion >= 0 || throw(ArgumentError("expansion must be nonnegative"))
    codomain(seed) == domain(M) || throw(DimensionMismatch("seed must span the right leg of the graded cut"))
    weight = norm(M)^2
    isfinite(weight) && weight > 0 || throw(ArgumentError("invalid graded cut norm"))
    tolerance = 100 * eps(typeof(weight))
    strategy = truncrank(Int(maxdim)) & trunctol(; atol=Float64(cutoff))
    sizes = [sector => min(min(size(A)...), max(1, size(block(seed, sector), 2) + expansion))
             for (sector, A) in blocks(M)]
    if any(width < min(size(block(M, sector))...) for (sector, width) in sizes)
        I = sectortype(M)
        reduced = I === Trivial ? ComplexSpace(only(sizes).second) : Vect[I](sizes...)
        Q = zeros(eltype(M), domain(M) ← reduced)
        for (sector, width) in sizes
            width == 0 && continue
            A = Matrix(block(M, sector))
            previous = Matrix(block(seed, sector))
            copyto!(block(Q, sector), _projected_right_basis(A, previous, width))
        end
        U, S, Vt, _ = svd_trunc!(M * Q; trunc=strategy)
        Vt = Vt * Q'
        discarded = max(0, 1 - norm(S)^2 / weight)
        if discarded <= tolerance || abs(discarded - projection_tol) <= tolerance
            discarded = norm(M - U*S*Vt)^2 / weight
        end
        if discarded <= projection_tol
            return U, S, Vt, (used_qr=true, projection_error=discarded, target_met=true)
        end
    end
    U, S, Vt, _ = svd_trunc!(copy(M); trunc=strategy)
    discarded = max(0, 1 - norm(S)^2 / weight)
    if discarded <= tolerance || abs(discarded - projection_tol) <= tolerance
        discarded = norm(M - U*S*Vt)^2 / weight
    end
    return U, S, Vt, (used_qr=false, projection_error=discarded, target_met=discarded <= projection_tol)
end

end
