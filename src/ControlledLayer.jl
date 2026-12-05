#---------------------------------------------------------------------------------------------------
# Sector-resolved update for controlled-center layers (two-site cell, PXP-type gates)
#---------------------------------------------------------------------------------------------------
# A layer of three-site gates on (control, center, control) that are diagonal in the two
# outer occupations, G = Σ_{ab} |a⟩⟨a| ⊗ M_ab ⊗ |b⟩⟨b|, leaves the control sites' occupations
# untouched. Writing each occupation block of the control tensor as a rank factorization
# B_c[:, a, :] = L_a R_a turns the control site into a block identity on the sector bond
# (dimension Σ_a rank_a ≤ 2χ, already free of the null directions an MPO contraction would
# create), and the center tensor into blocks R_a (Σ_s' M_ab[s, s'] B_t[:, s', :]) L_b. This is
# the same state as W·ψ for the layer MPO W.
#
# The canonical form is then found with the single-layer QR/LQ iteration used by the generic
# path (`_right_orthonormalize`, `_left_factors`), except that the factorization through the
# control site splits into independent blocks, one per occupation. The iteration is started
# from the input Schmidt data (exact for a layer acting as the identity) and stops on the same
# seam residual as the generic path. If it does not converge, or anything fails numerically,
# the update falls back to the generic path on the same input, so results never depend on the
# seed. Truncation is the shared per-bond truncation (`_truncate_canonical!`).

# Sweep budget per direction before falling back (a Ref so tests can force the fallback).
const _CONTROLLED_MAXITER = Ref(100)
const _CONTROLLED_DETECT_TOL = 1e-14

# Recognize a controlled-center layer: one three-site gate on a two-site cell, local
# dimension 2, diagonal (to `_CONTROLLED_DETECT_TOL` relative) in its outer sites.
function _detect_controlled_center(G, a0; tolerance=_CONTROLLED_DETECT_TOL)
    Gm = Matrix{ComplexF64}(G)
    scale = maximum(abs, Gm; init=0.0)
    scale > 0 || return nothing
    threshold = tolerance * scale
    T = reshape(Gm, 2, 2, 2, 2, 2, 2)          # kron convention: (o3, o2, o1, i3, i2, i1)
    M = zeros(ComplexF64, 2, 2, 2, 2)
    for i1 in 1:2, i2 in 1:2, i3 in 1:2, o1 in 1:2, o2 in 1:2, o3 in 1:2
        v = T[o3, o2, o1, i3, i2, i1]
        if o1 == i1 && o3 == i3
            M[o2, i2, o1, o3] = v
        elseif abs(v) > threshold
            return nothing
        end
    end
    return ControlledCenter(mod1(a0, 2), mod1(a0 + 1, 2), M)
end

# Product of two controlled layers on the same sites (`first` acts after `last`).
function _merged_structure(first::ControlledCenter, last::ControlledCenter)
    (first.control == last.control && first.center == last.center) || return nothing
    M = similar(first.M)
    for a in 1:2, b in 1:2
        M[:, :, a, b] = first.M[:, :, a, b] * last.M[:, :, a, b]
    end
    return ControlledCenter(first.control, first.center, M)
end
_merged_structure(::Any, ::Any) = nothing

function _applicable_controlled_structure(ψ, W::iMPO, renormalize::Bool)
    renormalize && ψ isa DenseIMPS{ComplexF64} && ψ.n == 2 && W.n == 2 &&
        all(A -> size(A, 2) == 2, ψ.Γ) || return nothing
    return _valid_structure(W)
end

# Sector representation of W·ψ: block-identity control tensor and the center tensor AT.
function _controlled_tensors(ψ::DenseIMPS, S::ControlledCenter; rtol=_NULL_RTOL)
    BC, BT = ψ.Γ[S.control], ψ.Γ[S.center]
    L = Vector{Matrix{ComplexF64}}(undef, 2)
    R = similar(L)
    sv = Vector{Vector{Float64}}(undef, 2)
    d = zeros(Int, 2)
    for a in 1:2
        F = svd(BC[:, a, :])
        d[a] = isempty(F.S) || !(F.S[1] > 0) ? 0 : count(>(rtol * F.S[1]), F.S)
        sv[a] = F.S[1:d[a]]
        s = sqrt.(sv[a])
        L[a] = F.U[:, 1:d[a]] .* transpose(s)
        R[a] = s .* F.Vt[1:d[a], :]
    end
    D = sum(d)
    D == 0 && return nothing
    ids = (1:d[1], d[1]+1:D)
    AT = zeros(ComplexF64, D, 2, D)
    B0, B1 = BT[:, 1, :], BT[:, 2, :]
    for a in 1:2, b in 1:2
        (d[a] == 0 || d[b] == 0) && continue
        for s in 1:2
            m1, m2 = S.M[s, 1, a, b], S.M[s, 2, a, b]
            (iszero(m1) && iszero(m2)) && continue
            AT[ids[a], s, ids[b]] = R[a] * (m1 .* B0 .+ m2 .* B1) * L[b]
        end
    end
    return (; AT, D, ids, sv, L)
end

# Seeds from the input Schmidt data: right factor √S per sector (right of the center),
# left factor from λ_left · L_a per sector (right of the control).
function _controlled_seeds(ψ, S, ct)
    D, ids = ct.D, ct.ids
    C0 = zeros(ComplexF64, D, D)
    D0 = zeros(ComplexF64, D, D)
    λl = ψ.λ[mod1(S.control - 1, 2)]
    for a in 1:2
        isempty(ids[a]) && continue
        C0[ids[a], ids[a]] = Diagonal(sqrt.(ct.sv[a]))
        D0[ids[a], ids[a]], _ = _phased_qr!(λl .* ct.L[a])
    end
    return C0 ./ norm(C0), D0 ./ norm(D0)
end

function _controlled_seam_proposal(action, carry, δ, factorize!, blocks, ids)
    X = _accelerate(action, carry, δ)
    proposed = zeros(eltype(carry), size(carry))
    for a in blocks
        proposed[ids[a], ids[a]] = first(factorize!(X[ids[a], ids[a]]))
    end
    scale = norm(proposed)
    return isfinite(scale) && scale > 0 ? proposed ./ scale : carry
end

# Each sweep traverses the dense center and then the block-diagonal control.
# Return nothing on nonconvergence so the caller can retry the generic MPO path.
function _controlled_canonical(ψ, S, ct; orth_tol=nothing, maxiter=_CONTROLLED_MAXITER[])
    maxiter >= 1 || return nothing
    AT, D, ids = ct.AT, ct.D, ct.ids
    Cseed, Dseed = _controlled_seeds(ψ, S, ct)
    AT2 = reshape(AT, 2D, D)
    ATr = reshape(AT, D, 2D)
    ATs = (AT[:, 1, :], AT[:, 2, :])
    blocks = [a for a in 1:2 if !isempty(ids[a])]

    Lc = zeros(ComplexF64, D, D)
    function sweep_right!(C)
        Lt, middle = _phased_lq!(reshape(AT2 * C, D, 2D))
        nt = _checked_norm(Lt)
        CT = Lt ./ nt
        sectors = map(blocks) do a
            L, factor = _phased_lq!(CT[ids[a], :])
            Lc[ids[a], ids[a]] = L
            return factor
        end
        nc = _checked_norm(Lc)
        return Lc ./ nc, (; CT, middle, sectors, logc=log(nt) + log(nc))
    end

    function propose_right(C, factors, δ)
        RT = reshape(_lq_isometry(factors.middle), D, 2, D)
        Rs = (RT[:, 1, :], RT[:, 2, :])
        Qs = map(_lq_isometry, factors.sectors)
        function action(X)
            Y = ATs[1] * X * Rs[1]' .+ ATs[2] * X * Rs[2]'
            Z = zeros(eltype(Y), D, D)
            for (a, Q) in zip(blocks, Qs)
                Z[ids[a], ids[a]] = Y[ids[a], :] * Q'
            end
            return Z
        end
        return _controlled_seam_proposal(action, C, δ, _phased_lq!, blocks, ids)
    end

    right = _converge_mpo_sweeps(sweep_right!, propose_right, Cseed, orth_tol, maxiter)
    right.converged || return nothing
    C0 = right.carry
    CT, right_center, right_sectors, logc = right.factors

    Rc = zeros(ComplexF64, D, D)
    function sweep_left!(D0)
        Rt, middle = _phased_qr!(reshape(D0 * ATr, 2D, D))
        DT = Rt ./ _checked_norm(Rt)
        sectors = map(blocks) do a
            R, factor = _phased_qr!(DT[:, ids[a]])
            Rc[ids[a], ids[a]] = R
            return factor
        end
        return Rc ./ _checked_norm(Rc), (; DT, middle, sectors)
    end

    function propose_left(D0, factors, δ)
        Qt = _qr_isometry(factors.middle)
        Qts = (Qt[1:D, :], Qt[D+1:2D, :])
        Qc = map(_qr_isometry, factors.sectors)
        function action(X)
            Y = Qts[1]' * X * ATs[1] .+ Qts[2]' * X * ATs[2]
            Z = zeros(eltype(Y), D, D)
            for (a, Q) in zip(blocks, Qc)
                Z[ids[a], ids[a]] = Q' * Y[:, ids[a]]
            end
            return Z
        end
        return _controlled_seam_proposal(action, D0, δ, _phased_qr!, blocks, ids)
    end

    left = _converge_mpo_sweeps(sweep_left!, propose_left, Dseed, orth_tol, maxiter)
    left.converged || return nothing
    D0 = left.carry
    DT = left.factors.DT
    FC = svd(D0 * CT)        # bond control → center
    FT = svd(DT * C0)        # bond center → control
    RT = reshape(_lq_isometry(right_center), D, 2, D)
    RC = zeros(ComplexF64, D, 2, D)
    for (a, factor) in zip(blocks, right_sectors)
        RC[ids[a], a, :] = _lq_isometry(factor)
    end
    Bc = reshape(reshape(FT.Vt * reshape(RC, D, 2D), 2D, D) * FC.V, D, 2, D)
    Bt = reshape(reshape(FC.Vt * reshape(RT, D, 2D), 2D, D) * FT.V, D, 2, D)
    tensors = Vector{Array{ComplexF64,3}}(undef, 2)
    spectra = Vector{Vector{Float64}}(undef, 2)
    tensors[S.control], tensors[S.center] = Bc, Bt
    spectra[S.control], spectra[S.center] = FC.S ./ norm(FC.S), FT.S ./ norm(FT.S)
    return tensors, spectra, logc
end

# Structured W·ψ followed by the shared truncation; `nothing` means "use the generic path".
# ψ is not modified.
function _apply_controlled(ψ, S; maxdim, cutoff, truncerr, renormalize, recanonicalize, orth_tol,
                           min_log_norm)
    result = try
        ct = _controlled_tensors(ψ, S)
        isnothing(ct) ? nothing : _controlled_canonical(ψ, S, ct; orth_tol)
    catch err
        # Any numerical failure, including a zero norm, is left to the generic path, which
        # then decides (e.g. throws MPOAnnihilationError under its usual conditions).
        err isa Union{MPOAnnihilationError,LAPACKException,ArgumentError,DimensionMismatch} ||
            rethrow()
        nothing
    end
    isnothing(result) && return nothing
    tensors, spectra, lognorm = result
    # The structural tolerance is absolute relative to the operator. A weak
    # output can amplify discarded off-block roundoff upon normalization.
    lognorm >= min_log_norm || return nothing
    trial = iMPS(tensors, spectra, 2)
    stats, sliced = _truncate_canonical!(trial; maxdim, cutoff, truncerr, renormalize,
                                         recanonicalize, orth_tol)
    return trial, stats, lognorm, sliced
end
