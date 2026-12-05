using Test
using LinearAlgebra
using Random
using InfiniteTEBD
using InfiniteTEBD: product_iMPS, applygate!, evolve!, trotter_gates

Random.seed!(20260526)

gate_product(gates) = begin
    dim = size(first(gates)[1], 1)
    U = Matrix{ComplexF64}(I, dim, dim)
    for (G, _, _) in gates
        U = Matrix{ComplexF64}(G) * U
    end
    U
end

schedule_layers(schedule) = first.(schedule)
schedule_coeffs(schedule) = last.(schedule)

@testset "STREAMED TROTTER SCHEDULE REUSES MERGED BOUNDARIES" begin
    X = ComplexF64[0 1; 1 0]
    Z = Diagonal(ComplexF64[1, -1])
    layers = [[(X, 1, 1)], [(Z, 1, 1)]]
    for (L, order) in ((layers[1:1], :second), (layers, :second), (layers, :fourth),
                       (layers, :fourth_opt), ([layers..., layers[1][1:0]], :fourth)),
        steps in (0, 1, 2, 5)
        compact = InfiniteTEBD._iterated_trotter_gates(L, 0.13, steps; trotter=order, evolution=:real)
        @test collect(compact) == trotter_gates(L, 0.13; trotter=order, steps)
    end
end

@testset "EVOLVE FIXED-DIMENSION CHECKPOINT AFTER MACRO STEP" begin
    h = kron(Diagonal([1.0, -1]), Diagonal([1.0, -1]))
    layers = [[(h, 1, 2)], [(h, 3, 4)]]
    rng = MersenneTwister(659)
    initial = iMPS(ComplexF64, [randn(rng, ComplexF64, 3, 2, 3) for _ in 1:4])
    manual, layered = deepcopy(initial), deepcopy(initial)
    gates = trotter_gates(layers, 0.2; evolution=:imaginary)
    for _ in 1:3
        evolve!(manual, gates, 1; maxdim=3)
        restore_canonical!(manual; method=:auto)
    end
    evolve!(layered, layers, 0.2, 3; maxdim=3, evolution=:imaginary, gauge=:auto)
    @test inner_product(manual, layered) ≈ 1 atol=1e-11
    @test InfiniteTEBD._check_restored_gauge(layered, 1e-10)

    untouched = deepcopy(initial)
    X = ComplexF64[0 1; 1 0]
    @test_throws DimensionMismatch evolve!(untouched,
        [(X, 1, 1), (zeros(ComplexF64, 3, 3), 2, 2)], 1; gauge=:auto)
    @test untouched.Γ == initial.Γ && untouched.λ == initial.λ
end

@testset "EVOLVE_LOCAL_TRUNCATION_GROWS_WHEN_NEEDED" begin
    H = 1 / sqrt(2) * [1.0 1.0; 1.0 -1.0]
    CNOT = [1.0 0 0 0;
            0 1 0 0;
            0 0 0 1;
            0 0 1 0]
    bell_gate = CNOT * kron(H, I(2))

    psi = product_iMPS(ComplexF64, [[1, 0], [1, 0]])
    @test maximum(length.(psi.λ)) == 1

    evolve!(psi, [(bell_gate, 1, 2)], 1; maxdim=4)

    @test maximum(length.(psi.λ)) == 2
end

@testset "TROTTER_LAYER_SECOND_ORDER_MATCHES_MANUAL" begin
    X = [0.0 1.0; 1.0 0.0]
    H = kron(X, X)
    dt = 0.1
    steps = 3

    Ghalf = exp(-0.5im * dt * H)
    Gfull = exp(-1im * dt * H)
    layers = [[(H, 1, 2)], [(H, 2, 1)]]

    psi_manual = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    psi_layer = product_iMPS(ComplexF64, [[1, 0], [0, 1]])

    for _ in 1:steps
        applygate!(psi_manual, Ghalf, 1, 2; maxdim=4)
        applygate!(psi_manual, Gfull, 2, 1; maxdim=4)
        applygate!(psi_manual, Ghalf, 1, 2; maxdim=4)
    end

    @test evolve!(psi_layer, layers, dt, steps; maxdim=4) === psi_layer
    @test psi_layer.λ[1] ≈ psi_manual.λ[1] atol=1e-12
    @test psi_layer.λ[2] ≈ psi_manual.λ[2] atol=1e-12
    @test InfiniteTEBD.inner_product(psi_layer, psi_manual) ≈ 1.0 atol=1e-12
end

@testset "TROTTER_STAGE_SCHEDULES" begin
    p = 1 / (4 - 4^(1 / 3))
    q = 1 - 4p
    a1 = 0.09584850274120368
    a2 = -0.07811115892163792
    a3 = 0.5 - (a1 + a2)
    b1 = 0.42652466131587616
    b2 = -0.12039526945509727
    b3 = 1 - 2 * (b1 + b2)

    fourth = InfiniteTEBD._trotter_stage_schedule(2, :fourth, 1)
    @test schedule_layers(fourth) == [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]
    @test schedule_coeffs(fourth) ≈ [p / 2, p, p, p, (1 - 3p) / 2, q, (1 - 3p) / 2, p, p, p, p / 2] atol=1e-15

    fourth_two = InfiniteTEBD._trotter_stage_schedule(2, :fourth, 2)
    @test length(fourth_two) == 21
    @test schedule_layers(fourth_two)[11] == 1
    @test schedule_coeffs(fourth_two)[11] ≈ p atol=1e-15

    fourth_opt_two = InfiniteTEBD._trotter_stage_schedule(2, :fourth_opt, 2)
    @test schedule_layers(fourth_opt_two) == [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]
    @test schedule_coeffs(fourth_opt_two) ≈ [
        a1, b1, a2, b2, a3, b3, a3, b2, a2, b1,
        2a1,
        b1, a2, b2, a3, b3, a3, b2, a2, b1, a1
    ] atol=1e-15
end

@testset "TROTTER_GATE_CACHE_REUSES_FOR_REPEATED_COEFFS" begin
    # _materialize_trotter_gates caches exp(coeff * h) by matrix identity and coefficient
    # so palindromic Trotter schemes can reuse the matrix exponential when the
    # same coefficient appears multiple times. A regression in the cache key
    # (e.g. coeff equality drift from float arithmetic) would show up here as
    # the gate list having all-distinct Matrix references.
    X = ComplexF64[0 1; 1 0]
    Z = ComplexF64[1 0; 0 -1]
    layers = [[(X, 1, 2)], [(Z, 1, 2)]]

    # :fourth_opt has 11 stages with palindromic coefficients
    # (A1, B1, A2, B2, A3, B3, A3, B2, A2, B1, A1). At most 3 unique values
    # per layer (A1/A2/A3 and B1/B2/B3) → at most 6 unique gate matrices
    # across the 11 stages. Multi-step calls also exercise the seam merging
    # in _push_trotter_stage!.
    gates = trotter_gates(layers, 0.1; trotter=:fourth_opt)
    @test length(gates) == 11
    @test length(unique(objectid(g) for (g, _, _) in gates)) <= 6

    # Stage 1 of step k+1 merges
    # with stage 11 of step k (both layer 1, coeff A1), so the per-step stage
    # count decreases.
    gates_3 = trotter_gates(layers, 0.1; trotter=:fourth_opt, steps=3)
    @test length(gates_3) < 33  # naive count would be 11 * 3 = 33
    # The cache should still produce a small number of unique matrices.
    @test length(unique(objectid(g) for (g, _, _) in gates_3)) <= 8

    # Repeated translations of the same density also share their exponent.
    translated = trotter_gates([[(X, 1, 2), (X, 3, 4)], [(X, 2, 3)]], 0.1)
    @test translated[1][1] === translated[2][1]
    @test translated[1][1] !== translated[3][1]
end

@testset "TROTTER_GATE_LIST_REPRODUCES_LAYERED_EVOLUTION" begin
    X = ComplexF64[0 1; 1 0]
    Z = ComplexF64[1 0; 0 -1]
    h = kron(X, X) + 0.2 * kron(Z, X)
    layers = [[(h, 1, 2)], [(h, 2, 1)]]
    dt = 0.5
    steps = 3
    options = (; maxdim=1, return_stats=true)
    @test isempty(trotter_gates(layers, dt; steps=0))
    @test_throws ArgumentError trotter_gates(layers, dt; steps=-1)
    @test length(trotter_gates(layers[1:1], dt; steps)) == steps

    for (trotter, evolution) in ((:second, :real), (:fourth, :real),
                                 (:fourth_opt, :real), (:second, :imaginary))
        ψ_layered = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
        ψ_prebuilt = deepcopy(ψ_layered)
        gates = trotter_gates(layers, dt; trotter, evolution, steps)
        one_step = trotter_gates(layers, dt; trotter, evolution)
        @test length(gates) == steps * length(one_step) - (steps - 1)

        _, layered_stats = evolve!(ψ_layered, layers, dt, steps; trotter, evolution, options...)
        _, prebuilt_stats = evolve!(ψ_prebuilt, gates, 1; options...)
        @test layered_stats == prebuilt_stats
        @test maximum(length, ψ_layered.λ) <= options.maxdim
        evolution === :real && (@test inner_product(ψ_layered) ≈ 1 atol=1e-6)
        @test layered_stats.max_discarded_weight > 0
        @test ψ_layered.Γ ≈ ψ_prebuilt.Γ
        @test ψ_layered.λ ≈ ψ_prebuilt.λ
    end
end

@testset "Evolution of a single-site cell preserves its bond dimension" begin
    Random.seed!(2026_05_26)
    X = ComplexF64[0 1; 1 0]
    Z = ComplexF64[1 0; 0 -1]
    G = exp(-0.05im * (X + 0.3 * Z))

    psi = rand_iMPS(ComplexF64, 1, 2, 1)
    canonical!(psi)
    initial_dim = length(only(psi.λ))
    for _ in 1:5
        evolve!(psi, [(G, 1, 1)], 3; maxdim=8)
        @test length(only(psi.λ)) == initial_dim
    end
    @test isapprox(InfiniteTEBD.inner_product(psi), 1.0; atol=1e-8)
end

@testset "EVOLVE_FLOAT32_IMAGINARY_TIME_PRESERVES_ELTYPE" begin
    # Most tests use ComplexF64. Verify the lower-precision path actually
    # runs end-to-end without silent upcasting in evolve!, preserves the
    # element type, and keeps the state normalized.
    Random.seed!(2026_05_26)
    H = ComplexF32[1 0 0 0; 0 -1 2 0; 0 2 -1 0; 0 0 0 1]  # tight-binding-like
    G = exp(-0.05f0 * H)
    @test eltype(G) === ComplexF32

    psi = rand_iMPS(ComplexF32, 2, 2, 2)
    canonical!(psi)
    evolve!(psi, [(G, 1, 2), (G, 2, 1)], 5; maxdim=4, recanonicalize=true)
    @test eltype(psi.Γ[1]) === ComplexF32
    @test eltype(psi.λ[1]) === Float32
    @test isapprox(InfiniteTEBD.inner_product(psi), 1.0; atol=1f-4)
end

@testset "Evolution recanonicalizes across the unit-cell seam" begin
    Random.seed!(2026_05_25)

    # Inline right-canonical check to avoid pulling TestUtils into this file.
    function right_canonical_err(ψ)
        errs = Float64[]
        for Γ in ψ.Γ
            Dl = size(Γ, 1)
            overlap = zeros(ComplexF64, Dl, Dl)
            for s in 1:size(Γ, 2)
                Bs = reshape(Γ[:, s, :], Dl, size(Γ, 3))
                overlap .+= Bs * Bs'
            end
            push!(errs, norm(overlap - Matrix{ComplexF64}(I, Dl, Dl)))
        end
        maximum(errs)
    end

    Z = ComplexF64[1 0; 0 -1]
    X = ComplexF64[0 1; 1 0]
    H = kron(Z, X) + 0.2 * kron(X, Z)
    G_wrap = exp(-0.1im * H)

    psi = rand_iMPS(ComplexF64, 4, 2, 4)
    canonical!(psi)
    # Sweep: include both interior gates and the wrap (4, 1) gate.
    gates = [(G_wrap, 1, 2), (G_wrap, 2, 3), (G_wrap, 3, 4), (G_wrap, 4, 1)]
    evolve!(psi, gates, 3; maxdim=8, recanonicalize=true)

    @test right_canonical_err(psi) < 1e-8
    @test isapprox(InfiniteTEBD.inner_product(psi), 1.0; atol=1e-8)
    @test maximum(length, psi.λ) <= 8
end

@testset "TROTTER_ORDER_FROM_DT_SCALING" begin
    # Verify per-macro-step error scaling matches each scheme's documented
    # order: for a p-th order Trotter, error ~ O(dt^(p+1)) per macro-step,
    # so halving dt should reduce error by 2^(p+1).
    #   :second     → p=2 → ratio ~8
    #   :fourth     → p=4 → ratio ~32
    #   :fourth_opt → p=4 → ratio ~32
    # We measure opnorm(U_trotter(dt) - exp(-i·dt·H_full)) at a sequence of
    # halving dt, against a Hamiltonian with non-commuting layers so the
    # error is non-zero and the order is genuinely exercised.
    X = ComplexF64[0 1; 1 0]
    Z = ComplexF64[1 0; 0 -1]
    layers = [[(X, 1, 1)], [(Z, 1, 1)]]
    H_full = X + Z

    # Halve dt three times and share the dense reference across schemes.
    dts = (0.4, 0.2, 0.1, 0.05)
    exact = map(dt -> exp(-1im * dt * H_full), dts)
    function step_error(scheme, dt, reference)
        U_trotter = gate_product(trotter_gates(layers, dt; trotter=scheme))
        return opnorm(U_trotter - reference)
    end
    second = map((dt, ref) -> step_error(:second, dt, ref), dts, exact)

    for (scheme, expected_ratio) in (
        (:second,     8.0),
        (:fourth,     32.0),
        (:fourth_opt, 32.0),
    )
        errs = scheme === :second ? second : map((dt, ref) -> step_error(scheme, dt, ref), dts, exact)
        scheme === :second || (@test all(errs .< second))
        # Sanity: errors should be strictly decreasing as dt shrinks (above
        # floating-point noise).
        @test all(errs[i] < errs[i-1] for i in 2:length(errs))
        @test all(e > 1e-14 for e in errs)

        # Consecutive halving ratios. Allow (expected/2, expected*2) to
        # absorb finite-dt corrections from higher-order commutators.
        for i in 2:length(errs)
            ratio = errs[i-1] / errs[i]
            @test expected_ratio / 2 < ratio < expected_ratio * 2
        end
    end
end

@testset "TROTTER_IMAGINARY_PROMOTES_ALL_LAYER_ELEMENT_TYPES" begin
    X = Float64[0 1; 1 0]
    Y = ComplexF64[0 -im; im 0]
    layers = [[(X, 1, 1)], [(Y, 1, 1)]]

    gates = trotter_gates(layers, 0.1; evolution=:imaginary)

    @test eltype(first(gates)[1]) <: Complex
    @test all(gate -> eltype(gate[1]) <: Complex, gates)
end

@testset "TROTTER_VALIDATION" begin
    X = [0.0 1.0; 1.0 0.0]
    layers1 = [[(X, 1, 1)]]
    layers2 = [[(X, 1, 1)], [(X, 1, 1)]]
    layers3 = [[(X, 1, 1)], [(X, 1, 1)], [(X, 1, 1)]]
    psi = product_iMPS(ComplexF64, [[1, 0]])

    @test_throws ArgumentError trotter_gates(layers3, 0.1; trotter=:fourth_opt)
    @test_throws ArgumentError trotter_gates(layers2, 0.1; trotter=:fourth, evolution=:imaginary)
    @test_throws ArgumentError evolve!(psi, layers3, 0.1, 1; trotter=:fourth_opt)
    @test_throws ArgumentError evolve!(psi, layers2, 0.1, 1; trotter=:fourth_opt, evolution=:imaginary)

    # Single-layer calls use :second, which already gives the exact layer
    # exponential before any bond truncation.
    @test_throws ArgumentError trotter_gates(layers1, 0.1; trotter=:fourth)
    @test_throws ArgumentError evolve!(psi, layers1, 0.1, 1; trotter=:fourth)
end

@testset "Evolution reports the discarded weight from local SVD cuts" begin
    for (n, span) in ((2, 2), (4, 3))
        d = 3^span
        weights = [0.8, 0.15, 0.05]
        # The Householder map takes |00…0⟩ to ∑ₛ √pₛ |ss…s⟩.
        v = zeros(d)
        v[1:div(d - 1, 2):d] .= -sqrt.(weights)
        v[1] += 1
        G = I - (2 / sum(abs2, v)) * (v * v')
        initial = product_iMPS(Float64, fill([1, 0, 0], n))
        gates = [(G, 1, span)]
        opts = (; maxdim=2, truncerr=1e-8)

        ψ, detail = evolve!(deepcopy(initial), gates, 1; opts..., return_stats=true)
        _, summary = evolve!(deepcopy(initial), gates, 1; opts..., return_stats=:summary)
        update = only(detail.gate_updates)
        @test getfield.(update.bond_stats, :bond) == collect(1:span-1)
        @test first(update.bond_stats).saturated
        @test !first(update.bond_stats).target_met
        @test detail.max_discarded_weight ≈ 0.05
        @test detail.sum_discarded_weight ≈ 0.05
        @test detail.num_target_unmet == 1
        @test all(key -> getproperty(detail, key) == getproperty(summary, key), keys(summary))
        @test all(s -> abs2.(s) ≈ weights[1:2] / 0.95, ψ.λ[1:span-1])
        @test inner_product(ψ) ≈ 1
    end
end

@testset "Layered gate evolution rejects non-finite timesteps" begin
    ψ = product_iMPS(ComplexF64, [[1, 0]])
    layers = [[(Diagonal([1.0, -1.0]), 1, 1)]]
    @test_throws ArgumentError trotter_gates(layers, Inf)
    @test_throws ArgumentError evolve!(ψ, layers, NaN, 1)
    @test ψ.Γ[1] == reshape([1, 0], 1, 2, 1)
end

@testset "One-site evolution leaves all bond dimensions intact" begin
    X = ComplexF64[0 1; 1 0]
    psi = InfiniteTEBD.rand_iMPS(ComplexF64, 3, 2, 3)
    before_lengths = length.(psi.λ)

    evolve!(psi, [(X, 1, 1)], 1; maxdim=1, cutoff=0.0)

    @test length.(psi.λ) == before_lengths
end

@testset "GATE_FUSION_SAME_BOND" begin
    X = [0.0 1.0; 1.0 0.0]
    G1 = kron(X, I(2))
    G2 = kron(I(2), X)
    G_fused = G2 * G1

    psi_seq = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    psi_fused = product_iMPS(ComplexF64, [[1, 0], [0, 1]])

    applygate!(psi_seq, G1, 1, 2; maxdim=4)
    applygate!(psi_seq, G2, 1, 2; maxdim=4)
    applygate!(psi_fused, G_fused, 1, 2; maxdim=4)

    @test psi_seq.λ[1] ≈ psi_fused.λ[1] atol=1e-12
    @test psi_seq.λ[2] ≈ psi_fused.λ[2] atol=1e-12
    @test psi_seq.Γ[1] ≈ psi_fused.Γ[1] atol=1e-12
    @test psi_seq.Γ[2] ≈ psi_fused.Γ[2] atol=1e-12
end

@testset "EVOLVE_SAME_SUPPORT_GATES_APPLY_SEQUENTIALLY" begin
    H = 1 / sqrt(2) * [1.0 1.0; 1.0 -1.0]
    CNOT = [1.0 0 0 0;
            0 1 0 0;
            0 0 0 1;
            0 0 1 0]
    bell_gate = CNOT * kron(H, I(2))
    inverse_bell_gate = adjoint(bell_gate)

    psi_manual = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    psi_evolve = product_iMPS(ComplexF64, [[1, 0], [0, 1]])

    applygate!(psi_manual, bell_gate, 1, 2; maxdim=1)
    applygate!(psi_manual, inverse_bell_gate, 1, 2; maxdim=1)
    evolve!(psi_evolve, [(bell_gate, 1, 2), (inverse_bell_gate, 1, 2)], 1; maxdim=1)

    @test abs(InfiniteTEBD.inner_product(psi_evolve, psi_manual)) ≈ 1.0 atol=1e-12
    @test psi_evolve.Γ[1] ≈ psi_manual.Γ[1] atol=1e-12
    @test psi_evolve.Γ[2] ≈ psi_manual.Γ[2] atol=1e-12
end

@testset "TROTTER_GATES_TYPED" begin
    X = ComplexF64[0 1; 1 0]
    layers = [[(X, 1, 1)], [(X, 1, 1)]]
    gates = trotter_gates(layers, 0.1; trotter=:second)

    @test gates isa Vector
    @test eltype(gates) <: Tuple{AbstractMatrix, Int, Int}
    @test eltype(first(gates)[1]) <: ComplexF64
end

@testset "TROTTER_DIAGONAL_STORAGE" begin
    H = Diagonal([0.1, 0.9, -0.3, 0.5])
    X = ComplexF64[0 1; 1 0]
    for evolution in (:real, :imaginary)
        gates = trotter_gates([[(H, 1, 2)]], 0.1; evolution)
        @test first(gates)[1] isa Diagonal
        scale = evolution === :real ? -0.1im : -0.1
        @test first(gates)[1].diag ≈ exp.(scale .* H.diag)
    end
    layers = [[(H, 1, 2)], [(kron(X, X), 2, 1)]]
    dense_layers = [[(Matrix(h), i, j) for (h, i, j) in layer] for layer in layers]
    gates = trotter_gates(layers, 0.1; trotter=:fourth)
    @test any(g -> g[1] isa Diagonal, gates)
    a = product_iMPS(ComplexF64, [[1, 0], [0, 1]])
    b = deepcopy(a)
    evolve!(a, layers, 0.1, 3; trotter=:fourth, maxdim=4)
    evolve!(b, dense_layers, 0.1, 3; trotter=:fourth, maxdim=4)
    @test inner_product(a, b) / sqrt(inner_product(a) * inner_product(b)) ≈ 1 atol=1e-10
end
