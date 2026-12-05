using Test
using LinearAlgebra
using Random
using InfiniteTEBD

# Regressions for the v0.3.0-rc1 review: ScarFinder entry points, structure/tensor
# consistency of the fast path, annihilation versus small finite weights, retry safety.
module RBPXP
using LinearAlgebra
using InfiniteTEBD
const X = ComplexF64[0 1; 1 0]
const P = ComplexF64[1 0; 0 0]
const N = ComplexF64[0 0; 0 1]
const I2 = Matrix{ComplexF64}(I, 2, 2)
const P3 = Diagonal(ComplexF64[(k & (k >> 1)) == 0 for k in 0:7])
h(c) = kron(P, X, P) + c * kron(I2, N, I2)
layers() = [[(h(1.2), 2, 4)], [(h(0.6), 1, 3)]]
terms() = reduce(vcat, layers())
site(w) = iMPO([reshape(ComplexF64.(w), 1, size(w)..., 1)])
occ(ψ, j) = real(expect(ψ, N, j, j))
seed(φ) = apply!(product_iMPS(ComplexF64, [[cos(0.6), sin(0.6) * cis(t)] for t in (φ, π - φ)]),
                 iMPO(Blockade(), 2))
end
using .RBPXP: RBPXP

const _U = trotter_mpos(RBPXP.layers(), 0.05; n=2, gate_map=G -> RBPXP.P3 * G)

@testset "scarfinder! with MPOs matches an explicit scarfinder_step! loop" begin
    e = energy_density(RBPXP.seed(0.45), RBPXP.terms())
    options = [(; nstep=6, maxdim=12),
               (; nstep=6, maxdim=12, terms=RBPXP.terms()),
               (; nstep=6, maxdim=12, terms=RBPXP.terms(), target=e, tol=1e-10)]
    for kw in options
        a, b = RBPXP.seed(0.45), RBPXP.seed(0.45)
        hist = Any[]
        scarfinder!(a, _U, 2, 4; refine=false, history=hist, kw...)
        loop = [scarfinder_step!(b, _U, 2; kw...) for _ in 1:4]
        @test abs(per_site_fidelity(a, b) - 1) < 1e-14
        @test all(abs(RBPXP.occ(a, j) - RBPXP.occ(b, j)) < 1e-13 for j in 1:2)
        @test abs(energy_density(a, RBPXP.terms()) - energy_density(b, RBPXP.terms())) < 1e-13
        @test length(hist) == 4 && [r.loss for r in hist] == [r.loss for r in loop]
        @test length.(a.λ) == length.(b.λ) == [2, 2]
    end
    # refinement runs the same step
    ψ = RBPXP.seed(0.45)
    @test scarfinder!(ψ, _U, 2, 2; refine=true, refine_step=3, nstep=4, maxdim=12) === ψ
    # a matrix density h stands for the terms (h, i, i + 1) on every site of the cell
    hX = kron(RBPXP.X, RBPXP.X)
    a, b = RBPXP.seed(0.45), RBPXP.seed(0.45)
    t = energy_density(a, [(hX, 1, 2), (hX, 2, 3)]; n=2) + 0.01
    ra = scarfinder_step!(a, _U, hX, 2; nstep=4, maxdim=12, target=t)
    rb = scarfinder_step!(b, _U, 2; nstep=4, maxdim=12, target=t, terms=[(hX, 1, 2), (hX, 2, 3)], n=2)
    @test ra == rb && a.Γ == b.Γ
end

@testset "fast path describes the stored operator" begin
    zero2 = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
    same(W, ψ) = begin
        a, b = deepcopy(ψ), deepcopy(ψ)
        sa = apply!(a, W; return_stats=true)[2]
        sb = apply!(b, W; return_stats=true, structured=false)[2]
        (sa.path, abs(per_site_fidelity(a, b) - 1), maximum(abs(RBPXP.occ(a, j) - RBPXP.occ(b, j)) for j in 1:2))
    end
    # a coarse construction cutoff changes the stored operator; the structure follows it
    for cutoff in (0.0, 1e-14, 0.25, 0.9)
        W = layer_mpo([(exp(-0.7im * kron(RBPXP.P, RBPXP.X, RBPXP.P)), 1, 3)], 2; cutoff)
        path, δF, δn = same(W, zero2)
        @test δF < 1e-13 && δn < 1e-13
    end
    W = layer_mpo([(exp(-0.7im * kron(RBPXP.P, RBPXP.X, RBPXP.P)), 1, 3)], 2; cutoff=0.25)
    @test bonddims(W) == [1, 1]
    @test abs(RBPXP.occ(apply!(deepcopy(zero2), W), 2) - 0.0265276190940486) < 1e-12
    # in-place edit through W[i]: the fast path is disabled and the edit takes effect
    W = layer_mpo([(kron(RBPXP.I2, RBPXP.I2, RBPXP.I2), 1, 3)], 2)
    @test !isnothing(W.structure)
    W[2][:, :, :, :] .= reshape(RBPXP.X, 1, 2, 2, 1) .* W[2][1, 1, 1, 1]
    path, δF, δn = same(W, zero2)
    @test path === :generic && δF < 1e-14 && δn < 1e-14
    @test abs(RBPXP.occ(apply!(deepcopy(zero2), W), 2) - 1) < 1e-14
    @test isnothing(InfiniteTEBD._valid_structure(copy(W)))
    # replacing a tensor object is caught too
    W2 = copy(_U[1])
    @test !isnothing(InfiniteTEBD._valid_structure(W2))
    W2.W[1] = 2 .* W2.W[1]
    @test isnothing(InfiniteTEBD._valid_structure(W2))
    @test isnothing(InfiniteTEBD._merged_boundary(W2, _U[1]).structure)
    # ordinary PXP layers keep the fast path, including merged half steps
    _, st = evolve!(RBPXP.seed(0.45), _U, 5; maxdim=12, return_stats=true)
    @test st.num_structured == length(st.updates) == 11
end

@testset "annihilation versus small finite weights" begin
    # identity on long cells (the (√2)ⁿ bound used to reject n ≥ 78)
    for n in (2, 76, 78, 80, 120)
        ψ = product_iMPS(ComplexF64, [[1, 0] for _ in 1:n])
        @test abs(inner_product(apply!(deepcopy(ψ), RBPXP.site(RBPXP.I2))) - 1) < 1e-12
        @test constraint_leakage(ψ, RBPXP.site(RBPXP.I2)) == 0
    end
    # a rare but finite weight under a 0/1 projector, for any cell length
    for n in (1, 2, 8)
        ψ = product_iMPS(ComplexF64, [[1e-6, sqrt(1 - 1e-12)] for _ in 1:n])
        @test abs(constraint_leakage(ψ, RBPXP.site(RBPXP.P)) - 13.815510557964274) < 1e-9
    end
    # true annihilation is still detected (exact zero and a nilpotent cell)
    full = product_iMPS(ComplexF64, [[0, 1], [0, 1]])
    @test_throws MPOAnnihilationError apply!(deepcopy(full), RBPXP.site(RBPXP.P))
    @test_throws MPOAnnihilationError apply!(deepcopy(full), _U[2])
    @test_throws MPOAnnihilationError apply!(deepcopy(full), _U[2]; structured=false)
    @test constraint_leakage(full, iMPO(Blockade(), 2)) == Inf
    @test constraint_leakage(full, Blockade()) == Inf
    tiled = product_iMPS(ComplexF64, repeat([[0, 1], [0, 1]], 54))
    @test constraint_leakage(tiled, Blockade()) == Inf
    # analytic regression: |1⟩ ⊗ (δ|0⟩ + √(1-δ²)|1⟩), δ = 1e-3; P ψ ∝ |1 0 1 0 …⟩,
    # leakage −log(δ²)/4 per site; unchanged up to 120 sites
    δ = 1e-3
    exact = -log(δ^2) / 4
    @test exact ≈ 3.45387763949 atol = 1e-11
    for n in (2, 40, 100, 108, 112, 120)
        s = product_iMPS(ComplexF64, repeat([ComplexF64[0, 1], ComplexF64[δ, sqrt(1 - δ^2)]], n ÷ 2))
        @test abs(constraint_leakage(s, Blockade()) - exact) < 1e-13
    end
    factored = layer_mpo([(I - kron(RBPXP.N, RBPXP.N), i, i+1) for i in 1:2], 2)
    G = ComplexF64[2 1; 1 1]
    gauged = iMPO([reshape(reshape(factored[1], :, 2) * G, 2, 2, 2, 2),
                  reshape(G \ reshape(factored[2], 2, :), 2, 2, 2, 2)])
    cell = [ComplexF64[0, 1], ComplexF64[δ, sqrt(1 - δ^2)]]
    for n in (2, 12, 120)
        s = product_iMPS(ComplexF64, repeat(cell, n ÷ 2))
        for W in (iMPO(Blockade(), 1), factored, gauged)
            @test constraint_leakage(s, W) ≈ exact atol=1e-9
        end
        update = apply!(deepcopy(s), iMPO(Blockade(), 1))
        @test RBPXP.occ(update, 1) ≈ 1
        @test RBPXP.occ(update, 2) ≈ 0 atol=1e-14
    end
    update = apply!(product_iMPS(ComplexF64, repeat(cell, 6)), gauged)
    @test RBPXP.occ(update, 1) ≈ 1
    @test RBPXP.occ(update, 2) ≈ 0 atol=1e-12

    # An idle physical site that passes the MPO bond through makes the unit
    # cell irreducible while leaving the other 12 sites' projector unchanged.
    passthrough = zeros(ComplexF64, 2, 2, 2, 2)
    for a in 1:2, s in 1:2
        passthrough[a, s, s, a] = 1
    end
    padded = iMPO(vcat(repeat(factored.W, 6), [passthrough]))
    s = product_iMPS(ComplexF64, vcat(repeat(cell, 6), [ComplexF64[1, 0]]))
    @test constraint_leakage(s, padded) ≈ exact * 12 / 13 atol=1e-9

    # The norm computed after factorization can have an O(eps()) residue
    # for a signed transfer that is exactly nilpotent.
    nilpotent = zeros(2, 2, 2, 2)
    nilpotent[:, 1, 1, :] .= [1 -1; 1 -1]
    W = iMPO([nilpotent])
    s = product_iMPS(Float64, [[1, 0]])
    @test constraint_leakage(s, W) == Inf
    @test_throws MPOAnnihilationError apply!(s, W)
    # The smallest seam is on the second site. A wide first bond should
    # not keep this two-dimensional transfer out of the exact check.
    A, B = zeros(5, 2, 2, 2), zeros(2, 2, 2, 5)
    A[1:2, 1, 1, :] .= [1 0; 0 1]
    B[:, 1, 1, 1:2] .= [1 -1; 1 -1]
    s = product_iMPS(Float64, [[1, 0], [1, 0]])
    W = iMPO([A, B])
    @test InfiniteTEBD._nilpotent_mpo_transfer(InfiniteTEBD._contract_mpo(s, W).Γ) === true
    @test constraint_leakage(s, W) == Inf
    W[2][1, 1, 1, 1] += 2.0^-30
    @test InfiniteTEBD._nilpotent_mpo_transfer(InfiniteTEBD._contract_mpo(s, W).Γ) === false
    update = deepcopy(full)
    @test_throws MPOAnnihilationError apply!(update, iMPO(Blockade(), 1))
    @test update.Γ == full.Γ && update.λ == full.λ

    # A genuine local coefficient can be smaller than the structure detector's
    # tolerance. The source gate can distinguish it from a split residue.
    weight = 2.0^-48
    Gsmall = Diagonal(ComplexF64[1, 1, 1, 1, 1, 1, 1, weight])
    Wsmall = layer_mpo([(Gsmall, 1, 3)], 2; cutoff=0.0)
    @test isfinite(constraint_leakage(full, Wsmall))
    @test RBPXP.occ(apply!(deepcopy(full), Wsmall; structured=false), 1) ≈ 1
end

@testset "MPO zero support across a larger seam" begin
    u, v = [3, -4, 2, 0, 1], [2, 3, -3, 1, 12]
    A = u * v'
    @test iszero(A * A)
    W = zeros(6, 2, 2, 6)
    W[1, 1, 1, 1] = 1
    W[2:6, 2, 2, 2:6] .= A
    P = iMPO([W])
    ψ = product_iMPS(Float64, [[0, 1]])
    saved = deepcopy(ψ)
    @test constraint_leakage(ψ, P) == Inf
    @test_throws MPOAnnihilationError apply!(ψ, P)
    @test ψ.Γ == saved.Γ && ψ.λ == saved.λ

    # Perturb a factor, so the surviving transfer stays rank one.
    perturbed = Float64.(v)
    perturbed[1] += 2.0^-30
    P[1][2:6, 2, 2, 2:6] .= u * perturbed'
    @test isfinite(constraint_leakage(ψ, P))
    @test apply!(ψ, P) === ψ
end

@testset "long normalized MPO output has resolved local support" begin
    χ, n = 16, 50
    Iχ = Matrix{ComplexF64}(I, χ, χ)
    A = zeros(ComplexF64, χ, 3, χ)
    A[:, 1, :] .= Iχ ./ sqrt(3)
    A[:, 2, :] .= circshift(Iχ, (1, 0)) ./ sqrt(3)
    A[:, 3, :] .= Diagonal(cis.(2π .* (0:χ-1) ./ χ)) ./ sqrt(3)
    ψ = iMPS(fill(A, n), [fill(inv(sqrt(χ)), χ) for _ in 1:n], n)
    W = RBPXP.site(Matrix{ComplexF64}(I, 3, 3))
    @test InfiniteTEBD._nilpotent_mpo_transfer(ψ.Γ) === nothing
    @test constraint_leakage(ψ, W) ≈ 0 atol=1e-10
    @test apply!(ψ, W; maxdim=χ) === ψ

    # The redundant zero block of this identity MPO should not make the
    # certificate depend on repetition of the physical tensors.
    cell = [A .* reshape(ComplexF64[1, cis(i/n), 1], 1, 3, 1) for i in 1:n]
    ψ = iMPS(cell, [fill(inv(sqrt(χ)), χ) for _ in 1:n], n)
    doubled = zeros(ComplexF64, 2, 3, 3, 2)
    doubled[1, :, :, 1] .= W[1][1, :, :, 1]
    embedded_identity = iMPO([doubled])
    @test constraint_leakage(ψ, embedded_identity) ≈ 0 atol=1e-10
    @test apply!(ψ, embedded_identity; maxdim=χ) === ψ
end

@testset "Local cancellation bound retains a resolved projection" begin
    P = [1.0 -1; -1 1] ./ 2
    W = iMPO([reshape(P, 1, 2, 2, 1)])
    for δ in (2.0^-47, 2.0^-40)
        state = [1.0, 1 + δ]
        ψ = iMPS(Float64, [reshape(state, 1, 2, 1)]; renormalize=false)
        if δ == 2.0^-47
            @test constraint_leakage(ψ, W) == Inf
        else
            expected = -log(δ / (sqrt(2) * norm(state)))
            @test constraint_leakage(ψ, W) ≈ expected atol=1e-12
            @test apply!(ψ, W) === ψ
        end
    end
end

@testset "MPO unnormalized scale stays representable" begin
    for scale in (1e-160, 1e160)
        ψ = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
        apply!(ψ, RBPXP.site(scale .* RBPXP.X); renormalize=false)
        @test all(A -> isfinite(norm(A)) && norm(A) > 0, ψ.Γ)
        @test only(ψ.Γ[1][:, 2, :] ./ scale) * only(ψ.Γ[2][:, 2, :] ./ scale) ≈ 1
    end
end

@testset "scarfinder_step!: retry safety" begin
    # invalid term sizes are rejected before the state changes, with or without target
    for kw in ((;), (; target=0.1))
        ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
        saved = deepcopy(ψ)
        W = RBPXP.site(RBPXP.X)
        @test_throws ArgumentError scarfinder_step!(ψ, [W], 2; nstep=3, maxdim=4,
            terms=[(Matrix(1.0I, 3, 3), 1, 1)], kw...)
        @test ψ.Γ == saved.Γ && ψ.λ == saved.λ
    end
end

@testset "annihilating Schmidt slice leaves the input intact" begin
    B = zeros(ComplexF64, 3, 5, 3)
    transitions = ((1, 2, 0.5), (1, 3, 0.5), (2, 1, 0.9), (2, 2, 0.1), (3, 1, 1.0))
    for (s, (a, b, p)) in enumerate(transitions)
        B[a, s, b] = sqrt(p)
    end
    # B is right-isometric with Schmidt weights (18, 10, 9)/37. The leading
    # direction has no self-transition, so keeping it alone gives zero.
    ψ = iMPS([B], [sqrt.([18, 10, 9] ./ 37)], 1)
    saved = deepcopy(ψ)
    @test_throws MPOAnnihilationError InfiniteTEBD.truncate!(ψ, 1; cutoff=0)
    @test ψ.Γ == saved.Γ && ψ.λ == saved.λ
    @test_throws MPOAnnihilationError project!(ψ, 1; cutoff=0)
    @test ψ.Γ == saved.Γ && ψ.λ == saved.λ
end

@testset "projection loss is independent of input scale" begin
    ψ = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
    θ = 0.2
    applygate!(ψ, exp(-im * θ * kron(RBPXP.X, RBPXP.X)), 1, 2; maxdim=2)
    expected_loss = -log(cos(θ)) / 2
    for scale in (1, 0.25, 4, 0.25im)
        scaled = deepcopy(ψ)
        scaled.Γ[1] .*= scale
        @test project!(scaled, 1).loss ≈ expected_loss atol=1e-13
        @test length.(scaled.λ) == [1, 1]
    end
    # The mixed overlap per cell would underflow before taking its n-th root.
    long = product_iMPS(ComplexF64, fill([1, 0], 100))
    foreach(A -> A .*= 1e-4, long.Γ)
    @test project!(long, 1).loss ≈ 0 atol=1e-12
end

@testset "ScarFinder rechecks terms changed by an observer" begin
    ψ = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
    terms = [(RBPXP.I2, 1, 1)]
    history = NamedTuple[]
    function observe(_state, k, _result)
        k == 1 && (terms[1] = (2 * RBPXP.I2, 1, 1))
        return nothing
    end
    scarfinder!(ψ, [(RBPXP.I2, 1, 1)], 1, 2; terms, target=0.0, maxstep=0,
                nstep=2, refine=false, observe, history)
    @test [r.energy_error for r in history] ≈ [0.5, 1.0]
end
