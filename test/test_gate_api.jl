using Test
using LinearAlgebra
using Random
using InfiniteTEBD

Random.seed!(20260523)

if !isdefined(Main, :TestUtils)
    include(joinpath(@__DIR__, "test_utils.jl"))
end
using .TestUtils: bell_gate, pauli_matrices, right_canonical_error

@testset "Batched endpoint expectations" begin
    rng = MersenneTwister(806)
    bonds, dims = (3, 2, 4, 2), (2, 3, 2, 2)
    tensors = [randn(rng, ComplexF64, bonds[mod1(k - 1, 4)], dims[k], bonds[k]) for k in 1:4]
    ψ = iMPS(tensors, [fill(inv(sqrt(b)), b) for b in bonds], 4)
    restore_canonical!(ψ)
    original = deepcopy(ψ)
    left() = randn(rng, ComplexF64, 2, 2)
    right() = randn(rng, ComplexF64, 3, 3)
    shared_right = right()
    shared = [EndpointGate([left(), left()], [shared_right, shared_right]) for _ in 1:4]
    distinct = [EndpointGate([left()], [right()]) for _ in 1:10]

    for ops in (shared, distinct)
        # The wrapped interval is (4, 1, 2), with unequal endpoint dimensions.
        I2 = Matrix{ComplexF64}(I, 2, 2)
        dense = [sum(kron(L, I2, R) for (L, R) in zip(op.left, op.right)) for op in ops]
        @test expect(ψ, ops, 4, 2) ≈ [expect(ψ, M, 4, 2) for M in dense] atol=1e-11
        @test expect(ψ, ops, 1, 2) ≈ [expect(ψ, op, 1, 2) for op in ops] atol=1e-11
    end

    first_result = expect(ψ, shared, 4, 2)
    shared_right[2, 1] += 0.5
    second_result = expect(ψ, shared, 4, 2)
    @test !isapprox(first_result, second_result)
    @test second_result ≈ [expect(ψ, op, 4, 2) for op in shared] atol=1e-11
    @test ψ.Γ == original.Γ && ψ.λ == original.λ

    mixed_precision = mps_promote_type(ComplexF32, ψ)
    @test expect(mixed_precision, distinct, 4, 2) ==
          [expect(mixed_precision, op, 4, 2) for op in distinct]
    @test isempty(expect(ψ, EndpointGate[], 4, 2))
    @test_throws ArgumentError expect(ψ, shared, 1, 1)
    @test_throws DimensionMismatch expect(ψ, shared, 1, 3)
end

@testset "Dense gates preserve different local dimensions" begin
    function product_state(dims)
        tensors = [reshape([1.0; zeros(d - 1)], 1, d, 1) for d in dims]
        return iMPS(tensors, [[1.0] for _ in dims], length(dims))
    end
    for dims in ((2, 8), (2, 3))
        ψ = product_state(dims)
        dim = prod(dims)
        applygate!(ψ, Matrix{Float64}(I, dim, dim), 1, 2)
        @test Tuple(size.(ψ.Γ, 2)) == dims
        @test per_site_fidelity(ψ, product_state(dims)) ≈ 1
    end

    ψ = product_state((2, 3, 4))
    # Across the seam, the support has dimensions (4, 2, 3).
    G = kron(Matrix{Float64}(I, 4, 4), [0.0 1.0; 1.0 0.0], Matrix{Float64}(I, 3, 3))
    _, stats = applygate!(ψ, G, 3, 2; return_stats=true)
    @test size.(ψ.Γ, 2) == [2, 3, 4]
    @test expect(ψ, Diagonal([0.0, 1.0]), 1, 1) ≈ 1
    @test getfield.(stats.bond_stats, :bond) == [3, 1]
end

@testset "STRUCTURED PRODUCT AND CONTROLLED GATES" begin
    X = ComplexF64[0 1; 1 0]
    Y = ComplexF64[0 -im; im 0]
    P = Diagonal([1.0, 0.0])
    Q = Diagonal([0.0, 1.0])
    α = -0.27im
    product = EndpointGate(X + Y, Diagonal([0.2, -1.1, 0.7]), α)
    matrix = exp(α * kron(X + Y, Diagonal([0.2, -1.1, 0.7])))
    @test sum(kron.(product.left, product.right)) ≈ matrix atol=1e-13
    @test all(op -> op isa Diagonal, product.right)
    @test_throws ArgumentError EndpointGate([0 1; 0 0], X, α)

    H = kron(P, Y, Q)
    controlled = ControlledGate(P, exp(α * Y), Q)
    rng = MersenneTwister(391)
    input = iMPS(ComplexF64, [randn(rng, ComplexF64, 3, 2, 3) for _ in 1:5])
    for (start, stop) in ((1, 3), (4, 1)), cap in (2, 8)
        direct, prepared = deepcopy(input), deepcopy(input)
        _, reference = applygate!(direct, exp(α * H), start, stop; maxdim=cap, return_stats=true)
        _, stats = applygate!(prepared, controlled, start, stop; maxdim=cap, return_stats=true)
        overlap = inner_product(direct, prepared) /
            sqrt(inner_product(direct) * inner_product(prepared))
        @test overlap ≈ 1 atol=1e-10
        @test getfield.(stats.bond_stats, :discarded_weight) ≈
            getfield.(reference.bond_stats, :discarded_weight) atol=1e-13
    end
    @test_throws ArgumentError applygate!(deepcopy(input), controlled, 1, 2)
    @test_throws ArgumentError ControlledGate(Diagonal([1, 0.5]), X, Q)
end

@testset "FIXED_DIMENSION GATE_CHECKPOINT" begin
    rng = MersenneTwister(964)
    input = iMPS(ComplexF64, [randn(rng, ComplexF64, 3, 2, 3) for _ in 1:4])
    G = Diagonal(exp.(0.3 .* [1.0, -1, -1, 1]))
    prepared = EndpointGate(G, (2, 2))
    plain = deepcopy(input)
    _, stats = applygate!(plain, G, 2, 3; maxdim=2, return_stats=true)
    expected_dims = length.(plain.λ)
    restore_canonical!(plain; method=:auto)
    for gate in (G, prepared)
        updated = deepcopy(input)
        _, actual = applygate!(updated, gate, 2, 3; maxdim=2, gauge=:auto, return_stats=true)
        @test length.(updated.λ) == expected_dims
        @test actual.max_discarded_weight ≈ stats.max_discarded_weight atol=1e-13
        @test inner_product(updated, plain) ≈ 1 atol=1e-10
        @test InfiniteTEBD._check_restored_gauge(updated, 1e-10)
    end
    bad = deepcopy(input)
    @test_throws ArgumentError applygate!(bad, G, 2, 3; gauge=:auto, recanonicalize=true)
    @test bad.Γ == input.Γ
    @test bad.λ == input.λ
end

@testset "FACTORED CUTS HONOUR THE MINIMUM AVAILABLE DIMENSION" begin
    X = ComplexF64[0 1; 1 0]
    P = Diagonal([1.0, 0.0])
    G = Matrix{ComplexF64}(I, 8, 8)
    gates = (EndpointGate(Matrix{ComplexF64}(I, 4, 4), (2, 2)),
             ControlledGate(P, X, P))
    for gate in gates
        expected = product_iMPS(ComplexF64, [[0, 1], [1, 0], [1, 0]])
        actual = deepcopy(expected)
        # Both gates are the identity on this input.
        applygate!(expected, G, 1, 3; mindim=2, maxdim=2)
        _, stats = applygate!(actual, gate, 1, 3; mindim=2, maxdim=2, return_stats=true)
        @test length.(actual.λ) == length.(expected.λ) == [2, 2, 1]
        @test all(cut -> cut.chi_keep == 2 && cut.discarded_weight ≈ 0, stats.bond_stats)
        @test inner_product(actual, expected) ≈ 1 atol=1e-10
    end
end

@testset "TWO_SITE_RECONSTRUCTION_WITHOUT_SCHMIDT_INVERSION" begin
    A = reshape(ComplexF64[1, 2, 3], 3, 1, 1)
    B = ones(ComplexF64, 1, 1, 1)
    λ = [1.0, 1e-25, 0.0]
    tensors, spectra, stats = InfiniteTEBD.tensor_applygate!(
        ones(ComplexF64, 1, 1), [A, B], λ; maxdim=1, return_stats=true)
    # The supported tiny row remains present, and an exactly unrepresented
    # row keeps the zero convention. Signs of singular vectors are arbitrary.
    @test abs.(vec(first(tensors))) ≈ [1.0, 2.0, 0.0]
    @test only(spectra) ≈ [1.0]
    @test only(stats).discarded_weight == 0

    ψ = rand_iMPS(ComplexF64, 2, 2, 3)
    H = ComplexF64[0 0 0 1; 0 0 2 0; 0 2 0 0; 1 0 0 0]
    G = exp(-0.2im * H)
    A, B = ψ.Γ
    λ = ψ.λ[end]
    weighted = InfiniteTEBD.tensor_group_2(A, B)
    InfiniteTEBD.tensor_lmul!(λ, weighted)
    weighted = InfiniteTEBD.tensor_umul(G, weighted)
    for renormalize in (true, false)
        opts = (; maxdim=2, truncerr=1e-5, svd_min=1e-12, renormalize, return_stats=true)
        ref_B, ref_S, ref_stats = InfiniteTEBD.tensor_decomp!(copy(weighted), λ, 2; opts...)
        new_B, new_S, new_stats = InfiniteTEBD._apply_two_site_gate(G, A, B, λ, 1;
            mindim=1, opts...)
        @test only(ref_S) ≈ only(new_S) atol=1e-12
        @test InfiniteTEBD.tensor_group(ref_B) ≈ InfiniteTEBD.tensor_group(new_B) atol=1e-12
        @test only(ref_stats).chi_req == only(new_stats).chi_req
        @test only(ref_stats).discarded_weight ≈ only(new_stats).discarded_weight atol=1e-13
    end
end

@testset "Prepared identity preserves weak Schmidt directions" begin
    rng = MersenneTwister(17)
    weak = Float32[1, 1e-6]
    strong = Float32[sqrt(3f0) / 2, 1 / 2]
    tensors = map((strong, weak)) do λ
        A = zeros(Float32, 2, 4, 2)
        for a in 1:2, b in 1:2
            A[a, (a - 1) * 2 + b, b] = λ[b]
        end
        Q = Matrix(qr(randn(rng, Float32, 4, 4)).Q)
        return InfiniteTEBD.tensor_umul(Q, A)
    end
    initial = iMPS(collect(tensors), [strong, weak], 2)
    id = Matrix{Float32}(I, 4, 4)
    ψ, stats = applygate!(deepcopy(initial), EndpointGate([id], [id]), 1, 2;
                         maxdim=2, return_stats=true)
    @test stats.max_discarded_weight == 0
    @test right_canonical_error(ψ) < 2e-6
    @test ψ.λ[1] ≈ initial.λ[1]
    @test reduced_density(ψ, 1, 2) ≈ reduced_density(initial, 1, 2) atol=2e-6
end

@testset "ENDPOINT_GATES_MATCH_CONTIGUOUS_ORACLE" begin
    rng = MersenneTwister(156)
    X = ComplexF64[0 1; 1 0]
    Z = ComplexF64[1 0; 0 -1]
    pair = exp(-0.2im * (kron(X, Z) + 0.3 * kron(Z, X)))
    # Embed the same labelled endpoints in the four-site kron convention.
    dense = zeros(ComplexF64, 16, 16)
    for a in 0:1, b in 0:1, c in 0:1, e in 0:1, mid in 0:3
        dense[1+8a+2mid+b, 1+8c+2mid+e] = pair[1+2a+b, 1+2c+e]
    end
    template = iMPS([randn(rng, ComplexF64, 2, 2, 2) for _ in 1:6])
    prepared = EndpointGate(pair, (2, 2))
    for (i, j) in ((1, 4), (5, 2))
        @test expect(template, prepared, i, j) ≈ expect(template, dense, i, j) atol=1e-12
        reference = deepcopy(template)
        applygate!(reference, dense, i, j; maxdim=32)
        for method in (:mpo, :swap)
            ψ = deepcopy(template)
            apply_endpoint_gate!(ψ, pair, i, j; method, maxdim=32)
            @test inner_product(ψ, reference) / sqrt(inner_product(ψ)*inner_product(reference)) ≈ 1 atol=1e-10
            @test reduced_density(ψ, i, 1) ≈ reduced_density(reference, i, 1) atol=1e-10
        end

        # The MPO backend sweeps the same cuts and uses the same error
        # criterion. Agreement at a tight cap is stronger than exact action.
        a, b = deepcopy(template), deepcopy(template)
        _, expected = applygate!(a, dense, i, j; maxdim=2, truncerr=1e-6, return_stats=true)
        _, actual = apply_endpoint_gate!(b, pair, i, j; maxdim=2, truncerr=1e-6, return_stats=true)
        @test [x.bond for x in actual.bond_stats] == [x.bond for x in expected.bond_stats]
        @test [x.discarded_weight for x in actual.bond_stats] ≈
              [x.discarded_weight for x in expected.bond_stats] atol=1e-12
        @test inner_product(a, b) / sqrt(inner_product(a)*inner_product(b)) ≈ 1 atol=1e-10
        c = deepcopy(template)
        evolve!(c, [(prepared, i, j)], 1; maxdim=2, truncerr=1e-6)
        @test inner_product(c, b) / sqrt(inner_product(c)*inner_product(b)) ≈ 1 atol=1e-10
    end

    diagonal = Diagonal(exp.(-0.2im .* [1, -1, -1, 1]))
    @test length(first(InfiniteTEBD._endpoint_factors(diagonal, 2, 2, nothing))) == 2
    for j in (2, 3)
        a, b = deepcopy(template), deepcopy(template)
        embedded = j == 2 ? diagonal :
            Diagonal(exp.(-0.2im .* diag(kron(Z, Matrix{Int}(I, 2, 2), Z))))
        applygate!(a, Matrix(embedded), 1, j; maxdim=8)
        apply_endpoint_gate!(b, diagonal, 1, j; maxdim=8)
        @test inner_product(a, b) / sqrt(inner_product(a)*inner_product(b)) ≈ 1 atol=1e-10
    end
    @test_throws ArgumentError apply_endpoint_gate!(template, pair, 1, 7)
    @test_throws DimensionMismatch apply_endpoint_gate!(template, X, 1, 4)
end

@testset "PREPARED_GATE_APPLICATION" begin
    rng = MersenneTwister(422)
    ψ = rand_iMPS(rng, ComplexF64, 4, 2, 3)
    X = ComplexF64[0 1; 1 0]
    P = Diagonal([1.0, 0.0])
    pair = exp(-0.1im * kron(X, X))
    endpoint = EndpointGate(pair, (2, 2); op_rtol=1e-12)
    controlled = ControlledGate(P, exp(-0.1im * X), P)

    for (i, j) in ((1, 3), (3, 1))
        a, b = deepcopy(ψ), deepcopy(ψ)
        _, prepared_stats = applygate!(a, endpoint, i, j; maxdim=2, return_stats=true)
        _, legacy_stats = apply_endpoint_gate!(b, pair, i, j; op_rtol=1e-12, maxdim=2, return_stats=true)
        @test a.Γ == b.Γ && a.λ == b.λ
        @test prepared_stats == legacy_stats
        c = deepcopy(ψ)
        @test apply_endpoint_gate!(c, endpoint, i, j) === c

        for gate in (endpoint, controlled)
            actual = applygate!(deepcopy(ψ), gate, i, j; maxdim=2, recanonicalize=true)
            expected = applygate!(deepcopy(ψ), gate, i, j; maxdim=2)
            canonical!(expected; maxdim=2)
            @test actual.Γ == expected.Γ && actual.λ == expected.λ
        end
    end
    @test_throws MethodError applygate!(ψ, endpoint, 1, 3; op_rtol=1e-12)
    @test_throws MethodError applygate!(ψ, endpoint, 1, 3; method=:mpo)

    # A non-injective state passes the local update but fails the gauge check.
    A = zeros(ComplexF64, 2, 2, 2)
    A[1, 1, 1] = A[2, 2, 2] = 1
    state = iMPS([copy(A) for _ in 1:3], [fill(inv(sqrt(2.0)), 2) for _ in 1:3], 3)
    before = deepcopy(state)
    id_gate = EndpointGate(Matrix{ComplexF64}(I, 4, 4), (2, 2))
    @test_throws ArgumentError applygate!(state, id_gate, 1, 3; gauge=:auto)
    @test state.Γ == before.Γ && state.λ == before.λ
end

@testset "GATE_INDICES_NON_WRAPPING" begin
    psi = product_iMPS(ComplexF64, [[1,0], [0,1], [1,0]])
    inds = InfiniteTEBD._gate_indices(psi, 1, 2)
    @test inds == 1:2
    @test inds isa UnitRange
end

@testset "GATE_INDICES_WRAPPING" begin
    psi = product_iMPS(ComplexF64, [[1,0], [0,1], [1,0]])
    inds = InfiniteTEBD._gate_indices(psi, 2, 1)
    @test collect(inds) == [2, 3, 1]
end

@testset "GATE_INDICES_SINGLE_SITE" begin
    psi = product_iMPS(ComplexF64, [[1,0], [0,1]])
    inds = InfiniteTEBD._gate_indices(psi, 1, 1)
    @test collect(inds) == [1]
end

@testset "ONE_SITE_GATE_CORRECTNESS" begin
    X = [0.0 1.0; 1.0 0.0]
    psi = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    applygate!(psi, X, 1, 1)
    @test psi.Γ[1][1,:,1] ≈ [0, 1] atol=1e-12
    @test psi.Γ[2][1,:,1] ≈ [0, 1] atol=1e-12
end

@testset "TENSOR_UMUL_INPLACE_CORRECTNESS" begin
    G = ComplexF64[0 1; 1 0]
    Γ = rand(ComplexF64, 3, 2, 3)
    Γ_orig = copy(Γ)
    Γ_new = InfiniteTEBD.tensor_umul(G, Γ)
    InfiniteTEBD.tensor_umul!(G, Γ)
    @test Γ ≈ Γ_new atol=1e-12
    @test Γ ≈ InfiniteTEBD.tensor_umul(G, Γ_orig) atol=1e-12
end

@testset "APPLYGATE_ONE_SITE_PATH_RETURNS_EMPTY_STATS" begin
    P = pauli_matrices()
    ψ = product_iMPS(ComplexF64, [[1, 0]])

    ψ_after, stats = applygate!(ψ, P.X, 1, 1; return_stats=true)

    @test ψ_after === ψ
    @test InfiniteTEBD.expect(ψ, P.Z, 1, 1) ≈ -1.0 atol=1e-12
    @test stats.support == (1, 1)
    @test isempty(stats.bond_stats)
    @test stats.max_discarded_weight == 0.0
    @test stats.num_saturated == 0
end

@testset "EVOLVE_RETURN_STATS_AGGREGATES_BOND_UPDATES" begin
    # evolve! with return_stats=true should aggregate per-gate stats and
    # report max_discarded_weight, mean_discarded_weight, and max_kept_dim
    # consistent with the underlying gate updates. Previously these
    # aggregate fields had no direct test.
    P = pauli_matrices()
    G = exp(-0.1im * kron(P.X, P.X))
    ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])

    _, stats = evolve!(ψ, [(G, 1, 2), (G, 2, 1)], 3;
        maxdim=4, truncerr=1e-12, return_stats=true)

    @test stats.max_discarded_weight >= 0.0
    @test stats.mean_discarded_weight >= 0.0
    @test stats.max_discarded_weight >= stats.mean_discarded_weight
    @test stats.max_kept_dim <= 4
    @test stats.num_saturated >= 0
    @test !isempty(stats.gate_updates)
    # Per-gate stats should be the typed BondStat objects, not Any.
    @test eltype(first(stats.gate_updates).bond_stats) === InfiniteTEBD.BondStat
end

@testset "APPLYGATE_NORMALIZES_PERIODIC_SITE_INDICES" begin
    P = pauli_matrices()
    n = 3
    ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1], [1, 0]])

    ψ_after, stats = applygate!(ψ, P.X, n + 1, n + 1; return_stats=true)

    @test ψ_after === ψ
    @test InfiniteTEBD.expect(ψ, P.Z, 1, 1) ≈ -1.0 atol=1e-12
    @test stats.support == (1, 1)
    @test isempty(stats.bond_stats)
end

@testset "APPLYGATE_IDENTITY_PRESERVES_PRODUCT_STATE" begin
    ψ0 = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])

    applygate!(ψ, Matrix{ComplexF64}(I, 4, 4), 1, 2; maxdim=4)

    @test InfiniteTEBD.inner_product(ψ, ψ0) ≈ 1.0 atol=1e-12
    @test maximum(length.(ψ.λ)) == 1
end

@testset "APPLYGATE_WRAPAROUND_INVERSE_RESTORES_STATE" begin
    G = bell_gate()
    ψ0 = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
    ψ = product_iMPS(ComplexF64, [[1, 0], [1, 0]])

    applygate!(ψ, G, 2, 1; maxdim=4)
    applygate!(ψ, adjoint(G), 2, 1; maxdim=4)

    @test InfiniteTEBD.inner_product(ψ, ψ0) ≈ 1.0 atol=1e-12
    @test maximum(length.(ψ.λ)) == 1
end

@testset "APPLYGATE_NORMALIZES_WRAPPED_MULTI_SITE_INDICES" begin
    G = bell_gate()
    n = 3
    ψ_direct = product_iMPS(ComplexF64, [[1, 0], [1, 0], [0, 1]])
    ψ_wrapped = deepcopy(ψ_direct)

    applygate!(ψ_direct, G, 3, 1; maxdim=4)
    _, stats = applygate!(ψ_wrapped, G, 0, n + 1; maxdim=4, return_stats=true)

    @test stats.support == (3, 1)
    @test length.(ψ_wrapped.λ) == length.(ψ_direct.λ)
    @test InfiniteTEBD.inner_product(ψ_wrapped, ψ_direct) ≈ 1.0 atol=1e-12
end

@testset "APPLYGATE_WRAPAROUND_RESTORES_CANONICAL_FORM" begin
    # Wrap-around gates used to leave the iMPS non-canonical because the
    # local SVD inside tensor_applygate! only canonicalizes the affected
    # block, not the wraparound seam to the rest of the cell. Verify the
    # post-gate state passes the right-canonical invariant.
    Random.seed!(2026_05_25)
    ψ = rand_iMPS(ComplexF64, 4, 2, 4)
    canonical!(ψ)
    @test right_canonical_error(ψ) < 1e-10  # baseline

    Z = ComplexF64[1 0; 0 -1]
    X = ComplexF64[0 1; 1 0]
    G = exp(-0.1im * kron(Z, X))
    applygate!(ψ, G, 4, 1)  # j < i → wraparound

    @test right_canonical_error(ψ) < 1e-10
    @test InfiniteTEBD.inner_product(ψ) ≈ 1.0 atol=1e-10
end

@testset "APPLYGATE_SINGLE_SITE_RENORMALIZES_NON_UNITARY_GATE" begin
    # The single-site path used to silently ignore renormalize=true. A
    # non-unitary 1-site gate (e.g. an imaginary-time term exp(-dτ h))
    # would leave the per-cell norm drifted to exp(-2dτ⟨h⟩) instead of 1.
    P = pauli_matrices()
    ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])  # site 2 is |↓⟩
    G = exp(-0.5 * P.Z)  # |↓⟩ has Z=-1, so G|↓⟩ = exp(0.5)|↓⟩
    applygate!(ψ, G, 2, 2; renormalize=true)
    @test InfiniteTEBD.inner_product(ψ) ≈ 1.0 atol=1e-12

    # renormalize=false preserves the un-normalized magnitude so the caller
    # can rescale themselves; verify the documented opt-out works.
    ψ2 = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    applygate!(ψ2, G, 2, 2; renormalize=false)
    @test InfiniteTEBD.inner_product(ψ2) ≈ exp(1) atol=1e-12  # |exp(0.5)|² = e
end

@testset "Non-wrapping filters refresh Schmidt environments when requested" begin
    Z = Diagonal([1.0, -1.0])
    filter = Diagonal([1.0, 0.5])
    initial = product_iMPS(ComplexF64, fill([1, 0], 4))
    applygate!(initial, bell_gate(), 2, 3)
    for (gate, start, stop) in ((filter, 2, 2), (kron(I(2), filter), 1, 2))
        ψ = applygate!(deepcopy(initial), gate, start, stop; recanonicalize=true)
        @test expect(ψ, Z, 2, 2) ≈ 0.6 atol=1e-12
        @test expect(ψ, Z, 3, 3) ≈ 0.6 atol=1e-12
        @test ψ.λ[2].^2 ≈ [0.8, 0.2] atol=1e-12
        @test right_canonical_error(ψ) < 1e-10
    end

    ψ = product_iMPS(ComplexF64, [[0, 1]])
    applygate!(ψ, filter, 1, 1; recanonicalize=true, renormalize=false)
    @test inner_product(ψ) ≈ 0.25
end

@testset "Annihilating one-site gate preserves the normalized input" begin
    initial = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    for recanonicalize in (false, true)
        ψ = deepcopy(initial)
        @test_throws ArgumentError applygate!(ψ, Diagonal([0.0, 1.0]), 1, 1;
                                               recanonicalize)
        @test ψ.Γ == initial.Γ && ψ.λ == initial.λ
    end
end

@testset "LEGACY_CUTOFF_KEYWORD_IS_ACCEPTED" begin
    G = bell_gate()
    ψ = product_iMPS(ComplexF64, [[1, 0], [1, 0]])

    # Default behaviour: both nothing -> SVDTOL.
    @test InfiniteTEBD._resolve_svd_min(nothing, nothing) == InfiniteTEBD.SVDTOL
    # Explicit svd_min, no cutoff.
    @test InfiniteTEBD._resolve_svd_min(InfiniteTEBD.SVDTOL, nothing) == InfiniteTEBD.SVDTOL
    @test InfiniteTEBD._resolve_svd_min(1.5e-10, nothing) == 1.5e-10
    # Cutoff alone resolves to the cutoff value.
    @test InfiniteTEBD._resolve_svd_min(nothing, 0.0) == 0.0
    @test InfiniteTEBD._resolve_svd_min(nothing, 1.5e-10) == 1.5e-10
    # Passing both is always an error, even if svd_min equals the historical
    # default — the previous behaviour silently dropped svd_min, which made
    # it impossible to tell whether the caller intended SVDTOL or had a typo.
    @test_throws ArgumentError InfiniteTEBD._resolve_svd_min(InfiniteTEBD.SVDTOL, 0.0)
    @test_throws ArgumentError InfiniteTEBD._resolve_svd_min(1.5e-10, 2e-12)
    @test applygate!(ψ, G, 1, 2; maxdim=4, cutoff=0.0) === ψ
    @test maximum(length.(ψ.λ)) == 2
    @test_throws ArgumentError applygate!(ψ, G, 1, 2; cutoff=1e-12, svd_min=2e-12)
end

@testset "EVOLVE_ZERO_STEPS_IS_NOOP_WITH_EMPTY_STATS" begin
    ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    before_Γ = deepcopy(ψ.Γ)
    before_λ = deepcopy(ψ.λ)

    ψ_after, stats = evolve!(
        ψ,
        [(Matrix{ComplexF64}(I, 4, 4), 1, 2)],
        0;
        return_stats=true
    )

    @test ψ_after === ψ
    @test ψ.Γ == before_Γ
    @test ψ.λ == before_λ
    @test isempty(stats.gate_updates)
    @test stats.max_discarded_weight == 0.0
    @test stats.mean_discarded_weight == 0.0
    @test stats.max_kept_dim == 0
    @test stats.num_saturated == 0
end

@testset "Removed rank policy is rejected before evolution" begin
    initial = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
    gates = [(bell_gate(), 1, 2)]
    X = [0.0 1.0; 1.0 0.0]
    layers = [[(kron(X, X), 1, 2)]]
    for args in ((gates, 1), (layers, 0.1, 1))
        ψ = deepcopy(initial)
        samples = Int[]
        observe(ψ, k, stats) = push!(samples, k)
        @test_throws ArgumentError evolve!(ψ, args...; chi_policy=:adaptive, observe)
        @test isempty(samples)
        @test ψ.Γ == initial.Γ && ψ.λ == initial.λ
        @test_throws ArgumentError evolve!(ψ, args...; chi_policy=:unknown)
        reference = evolve!(deepcopy(initial), args...; maxdim=4)
        @test evolve!(ψ, args...; maxdim=4, chi_policy=:fixed) === ψ
        @test ψ.Γ == reference.Γ && ψ.λ == reference.λ
    end
end

@testset "PUBLIC_GATE_VALIDATION_ERRORS" begin
    ψ = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    G = Matrix{ComplexF64}(I, 4, 4)

    @test_throws ArgumentError applygate!(ψ, G, 1, 2; maxdim=0)
    @test_throws ArgumentError applygate!(ψ, G, 1, 2; mindim=0)
    @test_throws ArgumentError applygate!(ψ, G, 1, 2; maxdim=1, mindim=2)
    @test_throws ArgumentError applygate!(ψ, G, 1, 2; truncerr=-1e-3)
    @test_throws ArgumentError applygate!(ψ, G, 1, 2; svd_min=-1e-3)

    @test_throws ArgumentError evolve!(ψ, [(G, 1, 2)], -1)
    @test_throws ArgumentError evolve!(ψ, [(G, 1, 2)], 1; maxdim=0)
    @test_throws ArgumentError evolve!(ψ, [(G, 1, 2)], 1; mindim=0)
    @test_throws ArgumentError evolve!(ψ, [(G, 1, 2)], 1; maxdim=1, mindim=2)
    @test_throws ArgumentError evolve!(ψ, [(G, 1, 2)], 1; truncerr=-1e-3)
    @test_throws ArgumentError evolve!(ψ, [(G, 1, 2)], 1; svd_min=-1e-3)
end

@testset "CONVERT_OPERATOR_ORDERING" begin
    M = reshape(collect(1.0:16.0), 4, 4)
    I4 = Matrix{Float64}(I, 4, 4)
    C = InfiniteTEBD.convert_operator(M, 2, 2)

    @test size(C) == (4, 4)
    @test InfiniteTEBD.convert_operator(C, 2, 2) == M
    @test InfiniteTEBD.convert_operator([1.0 2.0; 3.0 4.0], 2, 1) == [1.0 2.0; 3.0 4.0]
end
