using Test
using InfiniteTEBD
# `diag` is used by the `_diag_inverse cutoff floor` testset below; import it
# explicitly so this file also passes when run standalone or in a subset
# (in full-suite runs earlier unit files leak `diag` into Main via their
# unqualified `using LinearAlgebra`, masking the missing import).
using LinearAlgebra: I, norm, tr, diag, Diagonal, eigen, Hermitian
using Random

# Explicit imports from TensorKit to avoid name conflicts with ITensors
# (both are test dependencies and share some exported names like `dim`, `space`).
using TensorKit: U1Irrep, Z2Irrep, ZNIrrep, SU2Irrep, Vect, dim, block, blocks, space, id,
                 ComplexSpace, sectortype, sectors, domain, codomain,
                 AbstractTensorMap, DiagonalTensorMap, TensorMap, ←, ⊗, @tensor,
                 numout, permute, svd_trunc!, truncrank, trunctol

# Symbol-table reach into the loaded extension for internal helpers.
const _TKExt = Base.get_extension(InfiniteTEBD, :InfiniteTEBDTensorKitExt)
schmidt_values_from_S(S::DiagonalTensorMap) = _TKExt._flatten_diagonal_blocks(S)

@testset "observing a non-Abelian fixed-cap gate list" begin
    P = Vect[SU2Irrep](0=>1)
    V = Vect[SU2Irrep](0=>1, 1//2=>1)
    rng = MersenneTwister(6019)
    ψ = iMPS([randn(rng, ComplexF64, V ⊗ P ← V) for _ in 1:2],
            [DiagonalTensorMap(ones(2), V) for _ in 1:2], 2)
    gates = [(id(P ⊗ P), 1, 2)]
    reference = evolve!(deepcopy(ψ), gates, 3)
    calls = Int[]
    function observe(_, k, stats)
        @test isnothing(stats)
        push!(calls, k)
    end
    before = deepcopy(ψ)
    @test_throws ArgumentError evolve!(ψ, gates, 3; return_stats=:summary, observe)
    @test_throws ArgumentError evolve!(ψ, gates, 3; return_stats=true)
    @test isempty(calls)
    @test ψ.Γ == before.Γ && ψ.λ == before.λ
    @test evolve!(ψ, gates, 3; observe, every=2) === ψ
    @test calls == [0, 2, 3]
    @test ψ.Γ == reference.Γ && ψ.λ == reference.λ
end

@testset "SU(2) Schmidt construction and entropy" begin
    P = Vect[SU2Irrep](1=>1)
    V = Vect[SU2Irrep](1//2=>1)
    random_state = rand_iMPS(P, V, 2)
    @test all(i -> schmidt_values(random_state, i) == [1.0], 1:2)
    @test dim(domain(random_state.λ[1])[1]) == 2

    # A normalized spin-1 AKLT tensor has one virtual spin-1/2
    # multiplet, with a physical Schmidt weight of 1/2 for each state.
    B = zeros(ComplexF64, V ⊗ P ← V)
    block(B, SU2Irrep(1//2))[1, 1] = 1
    ψ = iMPS([B], [DiagonalTensorMap([inv(sqrt(2.0))], V)], 1)
    @test expect(ψ, id(P), 1, 1) ≈ 1
    @test ent_S(ψ, 1) ≈ log(2)
end

@testset "fixed-space symmetric gauge restoration" begin
    Random.seed!(6017)
    cases = (
        (graded_space(:U1, -1=>1, 0=>1, 1=>1),
         [graded_space(:U1, 0=>2, 1=>1), graded_space(:U1, 0=>1, 1=>1)]),
        (graded_space(:Z2, 0=>1, 1=>1),
         [graded_space(:Z2, 0=>2, 1=>1), graded_space(:Z2, 0=>1, 1=>1)]),
        (graded_space(:U1xZ2, (0,0)=>1, (0,1)=>1, (1,0)=>1, (-1,0)=>1),
         [graded_space(:U1xZ2, (0,0)=>2, (0,1)=>1, (1,0)=>1),
          graded_space(:U1xZ2, (0,0)=>1, (0,1)=>1, (1,0)=>1)]),
    )
    for (physical, bonds) in cases
        ψ = _TKExt._rand_symmetric_iMPS(physical, repeat(bonds, 2))
        original = [convert(Array, B) for B in ψ.Γ]
        original_spaces = domain.(ψ.λ)
        @test restore_canonical!(ψ) === ψ
        @test domain.(ψ.λ) == original_spaces
        restored = [convert(Array, B) for B in ψ.Γ]
        @test inner_product(restored) ≈ 1 atol=1e-9
        @test inner_product(original, restored) / sqrt(inner_product(original)) ≈ 1 atol=1e-9
        for i in 1:ψ.n
            @test norm(ψ.λ[i]) ≈ 1 atol=1e-12
            B = ψ.Γ[i]
            @test norm(_TKExt._apply_site_transfer(B, id(domain(B)[1]), :r) -
                       id(codomain(B)[1])) < 1e-8
            l, r = ψ.λ[mod1(i-1, ψ.n)], ψ.λ[i]
            @test norm(_TKExt._apply_site_transfer(B, l * l, :l) - r * r) < 1e-8
        end
    end

    P, V = graded_space(:U1, -1=>1, 0=>1, 1=>1), graded_space(:U1, 0=>1)
    long = _TKExt._rand_symmetric_iMPS(P, fill(V, 32))
    @test restore_canonical!(long) === long
    @test all(i -> norm(long.λ[i]) ≈ 1, 1:long.n)
    before = deepcopy(long)
    @test_throws ArgumentError restore_canonical!(long; method=:qr)
    @test long.Γ == before.Γ && long.λ == before.λ

    P0, V2 = graded_space(:U1, 0=>1), graded_space(:U1, 0=>2)
    rank_one = _TKExt._rand_symmetric_iMPS(P0, [V2])
    entries = block(rank_one.Γ[1], U1Irrep(0))
    fill!(entries, 0)
    entries[1,1] = 1
    before = deepcopy(rank_one)
    @test_throws ArgumentError restore_canonical!(rank_one)
    @test rank_one.Γ == before.Γ && rank_one.λ == before.λ
end

# Form the whole physical block before the first SVD. This small-cell oracle
# exercises different contractions from the sitewise streaming split.
function grouped_split_reference!(ψ, Λwrap; maxdim, cutoff, renormalize)
    T = ψ.Γ[1]
    for G in ψ.Γ[2:end]
        M = T * permute(G, ((1,), (2, 3)))
        k = numout(M)
        T = permute(M, (ntuple(identity, k + 1), (k + 2,)))
    end
    trunc = truncrank(Int(maxdim)) & trunctol(; atol=Float64(cutoff))
    Λ = Λwrap
    for i in 1:(ψ.n - 1)
        k = numout(T)
        grouped = permute(T, ((1, 2), ntuple(j -> j + 2, k - 1)))
        U, S, Vt, _ = svd_trunc!(grouped; trunc)
        if renormalize
            bond_norm = norm(S)
            iszero(bond_norm) || (S = S / bond_norm)
        end
        ψ.Γ[i] = _TKExt._absorb_diag_left(U, _TKExt._diag_inverse(Λ; cutoff)) * S
        ψ.λ[i] = S
        if i < ψ.n - 1
            T = permute(S * Vt, (ntuple(identity, k - 1), (k,)))
            Λ = S
        else
            ψ.Γ[end] = permute(Vt, ((1, 2), (3,)))
        end
    end
    return ψ
end

@testset "streaming symmetric split matches the grouped reference" begin
    Random.seed!(6051)
    dense_tensors(ψ) = [convert(Array, A) for A in ψ.Γ]
    spaces = (
        (graded_space(:U1, -1=>1, 0=>1, 1=>1),
         [graded_space(:U1, -1=>1, 0=>2, 1=>1), graded_space(:U1, -1=>1, 0=>1, 1=>1)]),
        (graded_space(:Z2, 0=>1, 1=>2),
         [graded_space(:Z2, 0=>2, 1=>2), graded_space(:Z2, 0=>2, 1=>1)]),
        (graded_space(:U1xZ2, (0,0)=>1, (0,1)=>1, (1,0)=>1, (-1,0)=>1),
         [graded_space(:U1xZ2, (0,0)=>2, (0,1)=>1, (1,0)=>1),
          graded_space(:U1xZ2, (0,0)=>1, (0,1)=>1, (1,0)=>1)]),
    )
    for (physical, bonds) in spaces
        raw = _TKExt._rand_symmetric_iMPS(physical, repeat(bonds, 2))
        canonical!(raw; maxdim=4)
        for renormalize in (true, false), cutoff in (1e-12, 0.1)
            caps = (; maxdim=2, cutoff, renormalize)
            a, b = deepcopy(raw), deepcopy(raw)
            for ψ in (a, b)
                ψ.Γ[1] = _TKExt._absorb_diag_left(ψ.Γ[1], ψ.λ[end])
            end
            _TKExt._split_unit_cell!(a, a.λ[end]; caps...)
            grouped_split_reference!(b, b.λ[end]; caps...)
            @test domain.(a.λ) == domain.(b.λ)
            for i in eachindex(a.λ), (sector, values) in blocks(a.λ[i])
                @test diag(values) ≈ diag(block(b.λ[i], sector)) atol=1e-10
            end
            A, B = dense_tensors(a), dense_tensors(b)
            @test inner_product(A, B) / sqrt(inner_product(A) * inner_product(B)) ≈ 1 atol=1e-10
            @test inner_product(A) ≈ inner_product(B) rtol=1e-10
        end
    end

    P = graded_space(:U1, -1=>1, 0=>1, 1=>1)
    V = graded_space(:U1, 0=>1)
    long = _TKExt._rand_symmetric_iMPS(P, fill(V, 32))
    @test canonical!(long) === long
    @test all(i -> norm(long.λ[i]) ≈ 1, 1:long.n)
    before = deepcopy(long)
    @test_throws ArgumentError canonical!(long; cutoff=100.0)
    @test long.Γ == before.Γ && long.λ == before.λ
end

@testset "graded_space" begin
    P = graded_space(:U1, 0=>2, 1=>1, -1=>1)
    @test P isa Vect[U1Irrep]
    @test dim(P) == 4
    @test dim(P, U1Irrep(0)) == 2
    @test dim(P, U1Irrep(1)) == 1
end

@testset "graded_space Z2, ZN, Trivial" begin
    Pz = graded_space(:Z2, 0=>3, 1=>3)
    @test Pz isa Vect[Z2Irrep]
    @test dim(Pz) == 6

    P4 = graded_space(:ZN, 4, 0=>1, 1=>1, 2=>1, 3=>1)
    @test P4 isa Vect[ZNIrrep{4}]
    @test dim(P4) == 4

    Pt = graded_space(:Trivial, 0=>3)
    @test Pt isa ComplexSpace
    @test dim(Pt) == 3
end

@testset "graded_space products" begin
    P = graded_space(:U1xU1, (0,0)=>2, (1,-1)=>1, (-1,1)=>1)
    @test dim(P) == 4

    Q = graded_space(:U1xZ2, (0,0)=>2, (1,1)=>1)
    @test dim(Q) == 3
end

@testset "spin_half_ops" begin
    @testset "U(1) symmetric" begin
        Sz, SzSz, SpSm, SmSp = spin_half_ops(:U1)
        P = graded_space(:U1, 1=>1, -1=>1)

        # Sz is a one-site endomorphism of P with the correct sector values
        @test sectortype(space(Sz, 1)) == U1Irrep
        @test space(Sz, 1) == P
        @test isapprox(block(Sz, U1Irrep(1))[1, 1], 0.5; atol=1e-12)
        @test isapprox(block(Sz, U1Irrep(-1))[1, 1], -0.5; atol=1e-12)

        # Sz is hermitian and squares to (1/4) I
        @test isapprox(Sz, Sz'; atol=1e-12)
        @test isapprox(Sz * Sz, 0.25 * id(P); atol=1e-12)

        # All three two-site operators live on the SAME HomSpace, so they add.
        @test space(SzSz) == space(SpSm)
        @test space(SpSm) == space(SmSp)

        # SpSm and SmSp are mutual adjoints.
        @test isapprox(SpSm', SmSp; atol=1e-12)

        # The Heisenberg density assembles cleanly and matches the dense
        # 4×4 reference in the {|↑↑⟩, |↑↓⟩, |↓↑⟩, |↓↓⟩} basis. This is the
        # composition that the previous Chunk 3 implementation silently broke.
        h = SzSz + 0.5 * (SpSm + SmSp)
        @test isapprox(h, h'; atol=1e-12)

        h_dense = ComplexF64[
            0.25   0     0     0   ;
            0    -0.25  0.5    0   ;
            0     0.5  -0.25   0   ;
            0     0     0     0.25 ]
        @test isapprox(reshape(convert(Array, h), 4, 4), h_dense; atol=1e-12)
    end

    @testset "Trivial / dense fallback" begin
        Sx, Sy, Sz, Sp, Sm, Id = spin_half_ops(:Trivial)
        @test Sz isa AbstractMatrix
        @test isapprox(Sx*Sx + Sy*Sy + Sz*Sz, 0.75 * Id; atol=1e-12)
    end
end

@testset "rand_iMPS symmetric (raw spaces)" begin
    P = graded_space(:U1, 1=>1, -1=>1)
    # A uniform bond space must carry BOTH parities to connect to itself
    # through the ±1 physical charges. The previous pure-even choice
    # (0=>2, 2=>1, -2=>1) had a zero-dimensional site hom-space and silently
    # produced the zero state; such spaces are now rejected (tested in
    # test_symmetric_construction.jl).
    V = graded_space(:U1, 0=>2, 1=>1, -1=>1)
    ψ = rand_iMPS(P, V, 2)
    @test ψ.Γ[1] isa AbstractTensorMap
    @test ψ.λ[1] isa DiagonalTensorMap
    @test ψ.n == 2
    @test length(ψ.Γ) == 2 && length(ψ.λ) == 2
    # The state is actually nonzero (a zero-dim hom-space would have thrown).
    @test all(norm(ψ.Γ[i]) > 0 for i in 1:2)
    # Domain/codomain check: each Γ[i] should map V ⊗ P → V (rank-3 in MPS shape).
    for i in 1:2
        @test codomain(ψ.Γ[i])[1] == V
        @test codomain(ψ.Γ[i])[2] == P
        @test domain(ψ.Γ[i])[1] == V
    end
    # Wraparound: right-leg of Γ[end] equals left-leg of Γ[1] (trivially true here
    # because all Γ are constructed from the same V).
    @test domain(ψ.Γ[end])[1] == codomain(ψ.Γ[1])[1]
end

@testset "rand_iMPS(:U1, charges, χ)" begin
    ψ = rand_iMPS(:U1, [-1, 1]; χ=8, n=2, flux=0)
    @test ψ.Γ[1] isa AbstractTensorMap
    @test ψ.λ[1] isa DiagonalTensorMap
    @test ψ.n == 2
    # Total virtual dim should be ≤ χ (auto-distributor may round)
    @test dim(domain(ψ.Γ[1])[1]) ≤ 8
    @test dim(domain(ψ.Γ[1])[1]) ≥ 1
end

@testset "product_iMPS symmetric Néel state" begin
    ψ = product_iMPS(:U1, [-1, 1], [1, -1])
    @test ψ.Γ[1] isa AbstractTensorMap
    @test ψ.λ[1] isa DiagonalTensorMap
    @test ψ.n == 2
    # Each Γ[i] has bond dim 1 (product state) on both sides.
    for i in 1:2
        @test dim(codomain(ψ.Γ[i])[1]) == 1
        @test dim(domain(ψ.Γ[i])[1]) == 1
    end
    # Bond charges should be Sz=0 (cumulative before site 1) and Sz=+1 (after site 1)
    @test sectortype(codomain(ψ.Γ[1])[1]) == U1Irrep
    left_sectors_1  = collect(sectors(codomain(ψ.Γ[1])[1]))
    right_sectors_1 = collect(sectors(domain(ψ.Γ[1])[1]))
    @test left_sectors_1  == [U1Irrep(0)]
    @test right_sectors_1 == [U1Irrep(1)]
    left_sectors_2  = collect(sectors(codomain(ψ.Γ[2])[1]))
    right_sectors_2 = collect(sectors(domain(ψ.Γ[2])[1]))
    @test left_sectors_2  == [U1Irrep(1)]
    @test right_sectors_2 == [U1Irrep(0)]
end

@testset "product_iMPS :Z2 with modular flux closure" begin
    # Two occupied sites on a Z_2 chain: sum = 2 ≡ 0 (mod 2), should succeed.
    ψ = product_iMPS(:Z2, [0, 1], [1, 1])
    @test ψ.n == 2
    @test sectortype(codomain(ψ.Γ[1])[1]) == Z2Irrep
    # Three odd-charge sites: sum = 3 ≡ 1 (mod 2), should fail.
    @test_throws ArgumentError product_iMPS(:Z2, [0, 1], [1, 1, 1])
end

@testset "product_iMPS rejects :ZN symbol API" begin
    # :ZN cannot pass N through the symbol-based product_iMPS signature; the
    # error message must direct the user to the raw constructor.
    err = try
        product_iMPS(:Z3, [0, 1, 2], [0, 1, 2])
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("raw", err.msg) || occursin("ZN", err.msg)
end

@testset "rand_iMPS rejects :ZN symbol API" begin
    err = try
        rand_iMPS(:Z3, [0, 1, 2]; χ=4, n=2)
    catch e
        e
    end
    @test err isa ArgumentError
end

@testset "wraparound flux check rejects mismatched spaces" begin
    P  = graded_space(:U1, 1=>1, -1=>1)
    Va = graded_space(:U1, 0=>1)
    Vb = graded_space(:U1, 2=>1)
    # Build two tensors whose right→left bond spaces deliberately do not match
    # around the wraparound: Γ[1] left=Va right=Vb; Γ[2] left=Va right=Va. The
    # seam from Γ[2]'s right (Va) to Γ[1]'s left (Va) is fine, but Γ[1]'s right
    # (Vb) doesn't match Γ[2]'s left (Va) — bond 1 fails.
    Γ1 = zeros(ComplexF64, Va ⊗ P ← Vb)
    Γ2 = zeros(ComplexF64, Va ⊗ P ← Va)
    λ_dummy = [
        DiagonalTensorMap(ones(Float64, 1), Vb),
        DiagonalTensorMap(ones(Float64, 1), Va),
    ]
    @test_throws DimensionMismatch iMPS([Γ1, Γ2], λ_dummy, 2)
end

@testset "rand_iMPS(:Z2, charges, χ)" begin
    ψ = rand_iMPS(:Z2, [0, 1]; χ=4, n=2)
    @test ψ.Γ[1] isa AbstractTensorMap
    @test ψ.λ[1] isa DiagonalTensorMap
    @test ψ.n == 2
    @test dim(domain(ψ.Γ[1])[1]) ≤ 4
end

@testset "rand_iMPS(:Trivial, charges, χ)" begin
    # The :Trivial physical space is ungraded — charge labels are ignored,
    # only the total dimension matters. Previously
    # `graded_space(:Trivial, [c=>1 for c in charges]...)` was called with
    # multiple pairs and threw "takes exactly one charge=>dim pair", even
    # though :Trivial is advertised as supported by `rand_iMPS(symbol, …)`.
    ψ = rand_iMPS(:Trivial, [0, 0]; χ=4, n=2)
    @test ψ.Γ[1] isa AbstractTensorMap
    @test ψ.λ[1] isa DiagonalTensorMap
    @test ψ.n == 2
    @test dim(codomain(ψ.Γ[1])[2]) == 2   # physical leg has dim(charges)=2
    @test dim(domain(ψ.Γ[1])[1]) ≤ 4

    # Charge labels really are ignored for :Trivial — only `length(charges)`
    # determines the physical dimension.
    ψ2 = rand_iMPS(:Trivial, [7, -3, 11]; χ=4, n=1)
    @test dim(codomain(ψ2.Γ[1])[2]) == 3
end

@testset "wraparound seam (bond n→1) failure" begin
    P  = graded_space(:U1, 1=>1, -1=>1)
    Va = graded_space(:U1, 0=>1)
    Vb = graded_space(:U1, 2=>1)
    # Build two tensors where bonds 1..n-1 match but the seam from Γ[n] back
    # to Γ[1] is broken: Γ[1].left=Va, Γ[2].right=Vb (not Va), so the seam fails.
    Γ1 = zeros(ComplexF64, Va ⊗ P ← Va)
    Γ2 = zeros(ComplexF64, Va ⊗ P ← Vb)
    λ_dummy = [
        DiagonalTensorMap(ones(Float64, 1), Va),
        DiagonalTensorMap(ones(Float64, 1), Vb),
    ]
    @test_throws DimensionMismatch iMPS([Γ1, Γ2], λ_dummy, 2)
end

@testset "λ-space mismatch is rejected" begin
    P  = graded_space(:U1, 1=>1, -1=>1)
    Va = graded_space(:U1, 0=>1, 2=>1)
    Vb = graded_space(:U1, 1=>2)          # same total dim (2), different sectors
    Γ  = [zeros(ComplexF64, Va ⊗ P ← Va) for _ in 1:2]
    # λ[1] deliberately lives on Vb (wrong space) instead of Va.
    λ  = [
        DiagonalTensorMap(ones(Float64, 2), Vb),
        DiagonalTensorMap(ones(Float64, 2), Va),
    ]
    @test_throws DimensionMismatch iMPS(Γ, λ, 2)
end

@testset "symmetric λ value validation rejects NaN/Inf/negative/zero" begin
    # `_validate_iMPS_bonds` previously checked only graded-space matching, so a
    # state with NaN or Inf in a Schmidt block would construct silently and
    # then quietly poison every downstream contraction. Mirror the dense path's
    # finite / non-negative / non-zero-norm check on each block's diagonal.
    #
    # The bond spaces alternate parity (Néel-style cumulative charges 0 and 1)
    # so the site hom-spaces are nonzero — the inner constructor now rejects
    # charge-frustrated (structurally zero) site spaces with its own
    # ArgumentError, which would shadow the λ checks under test here.
    P  = graded_space(:U1, 1=>1, -1=>1)
    Va = graded_space(:U1, 0=>1)          # wraparound bond (left of site 1)
    Vb = graded_space(:U1, 1=>1)          # bond between sites 1 and 2
    Γ  = [zeros(ComplexF64, Va ⊗ P ← Vb), zeros(ComplexF64, Vb ⊗ P ← Va)]

    # NaN value
    λ_nan = [DiagonalTensorMap([NaN], Vb), DiagonalTensorMap([1.0], Va)]
    @test_throws ArgumentError iMPS(Γ, λ_nan, 2)

    # +Inf value
    λ_inf = [DiagonalTensorMap([Inf], Vb), DiagonalTensorMap([1.0], Va)]
    @test_throws ArgumentError iMPS(Γ, λ_inf, 2)

    # Negative value (Schmidt singular values must be ≥ 0)
    λ_neg = [DiagonalTensorMap([-1.0], Vb), DiagonalTensorMap([1.0], Va)]
    @test_throws ArgumentError iMPS(Γ, λ_neg, 2)

    # All-zero bond (degenerate, would produce 0/0 in pseudo-inverse)
    λ_zero = [DiagonalTensorMap([0.0], Vb), DiagonalTensorMap([1.0], Va)]
    @test_throws ArgumentError iMPS(Γ, λ_zero, 2)

    # Sanity: a valid bond still constructs.
    λ_ok = [DiagonalTensorMap([1.0], Vb), DiagonalTensorMap([1.0], Va)]
    @test iMPS(Γ, λ_ok, 2) isa iMPS
end

# ─────────────────────────────────────────────────────────────────────────────
# Chunk 5: Symmetric truncated SVD primitive and canonical!
# ─────────────────────────────────────────────────────────────────────────────

@testset "_symmetric_tsvd preserves blocks" begin
    # Two-site block: V_left ⊗ P_1 ⊗ P_2 ← V_right. With P = (±1) the combined
    # two-site charge shift is 0 or ±2, which matches the chosen V sectors.
    P = graded_space(:U1, 1=>1, -1=>1)
    V = graded_space(:U1, 0=>2, 2=>1, -2=>1)
    A = randn(ComplexF64, V ⊗ P ⊗ P ← V)
    U, S, Vt, info = _TKExt._symmetric_tsvd(A; maxdim=4, cutoff=1e-12)
    @test S isa DiagonalTensorMap
    # The middle bond should match between U and S, and between S and Vt.
    @test domain(U)[1] == domain(S)[1]
    @test codomain(S)[1] == codomain(Vt)[1]
    # The block should have nonzero values.
    @test sum(abs2, schmidt_values_from_S(S)) > 0
    # info is TensorKit's (MatrixAlgebraKit's) truncation diagnostic — a real
    # truncation-error scalar in TK 0.16.
    @test info isa Real
end

@testset "canonical! on symmetric iMPS" begin
    using Random
    # Seed pinning is load-bearing here. The v1 symmetric canonical! now THROWS
    # on non-injective inputs; we pin seed=2 here so the test exercises the
    # supported injective path. With this (P, V) choice, ~50% of random seeds
    # land in a non-injective regime where the algorithm raises ArgumentError.
    # A future release will add non-injective / multi-block canonical form to
    # remove the seed dependence.
    Random.seed!(2)
    P = graded_space(:U1, 1=>1, -1=>1)
    V = graded_space(:U1, 0=>1, 1=>1, -1=>1, 2=>1, -2=>1)
    ψ = rand_iMPS(P, V, 2)
    canonical!(ψ)
    # Schmidt values are sorted descending and normalised on each bond.
    for i in 1:2
        vals = schmidt_values(ψ, i)
        @test issorted(vals; rev=true)
        @test isapprox(sum(abs2, vals), 1.0; atol=1e-9)
    end
    # Post-canonicalisation the stored tensors should be right-canonical:
    # sum_s B[i] B[i]' ≈ I on the LEFT virtual space of Γ[i].
    for i in 1:2
        Γ = ψ.Γ[i]
        @tensor R[a; b] := Γ[a, s, c] * conj(Γ[b, s, c])
        # Compare blockwise to identity on the codomain space.
        for (sec, blk) in blocks(R)
            @test isapprox(blk, Matrix{ComplexF64}(I, size(blk)); atol=1e-7)
        end
    end
    # Idempotence: canonicalising again should be a no-op up to numerics.
    λ_before = schmidt_values(ψ, 1)
    canonical!(ψ)
    λ_after = schmidt_values(ψ, 1)
    @test isapprox(λ_before, λ_after; atol=1e-10)
end

@testset "canonical! on symmetric iMPS, n=1" begin
    using Random
    # Seed pinning is load-bearing here. The v1 symmetric canonical! now THROWS
    # on non-injective inputs; we pin seed=2 here so the test exercises the
    # supported injective path. For a single-site unit cell the transfer
    # spectrum stays connected (consecutive integer charges), but a few seeds
    # still hit Krylov sign-degeneracies that trigger the non-injective throw.
    # Seed 2 is a known-good injective seed. A future release will add
    # non-injective / multi-block canonical form to remove the seed dependence.
    Random.seed!(2)
    P = graded_space(:U1, 1=>1, -1=>1)
    V = graded_space(:U1, 0=>2, 1=>2, -1=>2)
    ψ = rand_iMPS(P, V, 1)
    canonical!(ψ)
    vals = schmidt_values(ψ, 1)
    @test issorted(vals; rev=true)
    @test isapprox(sum(abs2, vals), 1.0; atol=1e-9)
    Γ = ψ.Γ[1]
    @tensor R[a; b] := Γ[a, s, c] * conj(Γ[b, s, c])
    for (sec, blk) in blocks(R)
        @test isapprox(blk, Matrix{ComplexF64}(I, size(blk)); atol=1e-7)
    end
end

@testset "symmetric canonical! restores environments after truncation" begin
    P = ComplexSpace(2)
    V = ComplexSpace(2)
    data = zeros(ComplexF64, 2, 2, 2)
    data[:, 1, :] .= [sqrt(0.8) 0; 0 sqrt(0.2)]
    data[:, 2, :] .= [0 sqrt(0.2); sqrt(0.8) 0]
    B = TensorMap(data, V ⊗ P ← V)
    Λ = DiagonalTensorMap(sqrt.([0.8, 0.2]), V)
    for renormalize in (true, false)
        ψ = iMPS([B], [Λ], 1)
        @test expect(ψ, id(P), 1, 1) ≈ 1
        @test canonical!(ψ; maxdim=1, renormalize) === ψ
        @test schmidt_values(ψ, 1) ≈ [1.0]
        @test expect(ψ, id(P), 1, 1) ≈ 1
    end

    # Keep the seam dimension and truncate only the internal bond.
    W = ComplexSpace(3)
    rng = MersenneTwister(6020)
    tensors = [randn(rng, ComplexF64, V ⊗ P ← W),
               randn(rng, ComplexF64, W ⊗ P ← V)]
    ψ = iMPS(tensors, [DiagonalTensorMap(ones(3), W), Λ], 2)
    canonical!(ψ; maxdim=2)
    @test [length(schmidt_values(ψ, i)) for i in 1:2] == [2, 2]
    for i in 1:2
        A = ψ.Γ[i]
        λl, λr = ψ.λ[mod1(i-1, 2)], ψ.λ[i]
        @test expect(ψ, id(P), i, i) ≈ 1 atol=1e-10
        @test norm(_TKExt._apply_site_transfer(A, id(domain(A)[1]), :r) -
                   id(codomain(A)[1])) < 1e-10
        @test norm(_TKExt._apply_site_transfer(A, λl * λl, :l) - λr * λr) < 1e-10
    end
end

@testset "symmetric canonical! keeps the input when cutting annihilates the state" begin
    P, V = ComplexSpace(5), ComplexSpace(3)
    data = zeros(ComplexF64, 3, 5, 3)
    transitions = ((1, 2, 0.5), (1, 3, 0.5), (2, 1, 0.9), (2, 2, 0.1), (3, 1, 1.0))
    for (s, (a, b, p)) in enumerate(transitions)
        data[a, s, b] = sqrt(p)
    end
    B = TensorMap(data, V ⊗ P ← V)
    # The largest Schmidt direction has no self-transition.
    Λ = DiagonalTensorMap(sqrt.([18, 10, 9] ./ 37), V)
    ψ = iMPS([B], [Λ], 1)
    before = deepcopy(ψ)
    @test_throws ArgumentError canonical!(ψ; maxdim=1)
    @test ψ.Γ == before.Γ && ψ.λ == before.λ
end

@testset "symmetric recanonicalization after a gate inside the cell" begin
    P, V, W = ComplexSpace(2), ComplexSpace(1), ComplexSpace(2)
    p = reshape(ComplexF64[1, 0], 1, 2, 1)
    dimer_left = reshape(ComplexF64[1, 0, 0, 1] / sqrt(2), 1, 2, 2)
    dimer_right = reshape(ComplexF64[1, 0, 0, 1], 2, 2, 1)
    Γ = [TensorMap(p, V ⊗ P ← V), TensorMap(dimer_left, V ⊗ P ← W),
         TensorMap(dimer_right, W ⊗ P ← V)]
    λ = [DiagonalTensorMap([1.0], V), DiagonalTensorMap([1.0, 1.0] / sqrt(2), W),
         DiagonalTensorMap([1.0], V)]
    ψ = iMPS(Γ, λ, 3)
    G = id(P) ⊗ DiagonalTensorMap([1.0, 0.5], P)
    Z = DiagonalTensorMap([1.0, -1.0], P)
    applygate!(ψ, G, 1, 2; recanonicalize=true)
    @test expect(ψ, Z, 2, 2) ≈ 0.6
    @test expect(ψ, Z, 3, 3) ≈ 0.6
end

@testset "symmetric gate recanonicalization preserves requested cell scale" begin
    for (i, j) in ((1, 2), (4, 1)), recanonicalize in (false, true), renormalize in (false, true)
        ψ = product_iMPS(:U1, [-1, 1], [1, -1, 1, -1])
        P = codomain(ψ.Γ[1])[2]
        G = 2 * id(P ⊗ P)
        applygate!(ψ, G, i, j; recanonicalize, renormalize)
        # The virtual spaces have dimension one, so the squared cell norm
        # is the product of the squared site norms.
        @test prod(norm.(ψ.Γ))^2 ≈ (renormalize ? 1.0 : 4.0)
    end

    # The gate on (1, 2) sees a rank-one cut. Global recanonicalization
    # then cuts the dimer bond (2, 3) and removes its retained norm on a
    # second pass. The final cell should retain only 4 * p of the weight.
    P, V, W = ComplexSpace(2), ComplexSpace(1), ComplexSpace(2)
    p = 0.8
    Γ = [TensorMap(reshape(ComplexF64[1, 0], 1, 2, 1), V ⊗ P ← V),
         TensorMap(reshape(ComplexF64[sqrt(p), 0, 0, sqrt(1 - p)], 1, 2, 2), V ⊗ P ← W),
         TensorMap(reshape(ComplexF64[1, 0, 0, 1], 2, 2, 1), W ⊗ P ← V)]
    λ = [DiagonalTensorMap([1.0], V), DiagonalTensorMap(sqrt.([p, 1 - p]), W),
         DiagonalTensorMap([1.0], V)]
    for renormalize in (false, true)
        ψ = iMPS(copy(Γ), copy(λ), 3)
        applygate!(ψ, 2 * id(P ⊗ P), 1, 2; recanonicalize=true, renormalize, maxdim=1)
        @test all(i -> length(schmidt_values(ψ, i)) == 1, 1:ψ.n)
        @test prod(norm.(ψ.Γ))^2 ≈ (renormalize ? 1.0 : 4p)
    end
end

@testset "symmetric gate recanonicalization keeps input on a zero-norm update" begin
    P, V = ComplexSpace(3), ComplexSpace(2)
    data = zeros(ComplexF64, 2, 3, 2)
    data[1, 1, 2] = data[2, 2, 1] = inv(sqrt(2.0))
    data[:, 3, :] = Matrix{ComplexF64}(I, 2, 2) / sqrt(2.0)
    A = TensorMap(data, V ⊗ P ← V)
    Λ = DiagonalTensorMap(fill(inv(sqrt(2.0)), 2), V)
    G = DiagonalTensorMap([1.0, 0.0, 0.0], P) ⊗ DiagonalTensorMap([0.0, 0.0, 1.0], P)
    # The local block survives the cut. The two filters select E₁₂ and I,
    # which together give a nilpotent cell transfer.
    for (i, j) in ((1, 2), (2, 1)), renormalize in (false, true)
        ψ = iMPS([A, A], [Λ, Λ], 2)
        before = deepcopy(ψ)
        @test_throws ArgumentError applygate!(ψ, G, i, j; recanonicalize=true, renormalize)
        @test ψ.Γ == before.Γ && ψ.λ == before.λ
    end
end

@testset "canonical! on symmetric iMPS, n=4 product state" begin
    # Four sites exercise repeated repartitioning, including a neutral site.
    ψ = product_iMPS(:U1, [-1, 1, 0], [1, -1, 0, 0])
    canonical!(ψ)
    @test ψ.n == 4
    for k in 1:4
        Γ = ψ.Γ[k]
        @test dim(codomain(Γ)[1]) == 1
        @test dim(domain(Γ)[1]) == 1
        @tensor R[a; b] := Γ[a, s, c] * conj(Γ[b, s, c])
        for (_, blk) in blocks(R)
            @test isapprox(blk, Matrix{ComplexF64}(I, size(blk)); atol=1e-9)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Chunk 6: Symmetric applygate! and evolve! routing
# ─────────────────────────────────────────────────────────────────────────────

@testset "applygate! symmetric two-site identity" begin
    using Random
    Random.seed!(2)
    P = graded_space(:U1, 1=>1, -1=>1)
    # Mixed-parity bond space: the previous pure-even (0=>2, 2=>1, -2=>1)
    # choice was charge-frustrated against the ±1 physical charges (zero-dim
    # hom-space → identically-zero state) and is now rejected at construction.
    # This (V, seed=2) pair matches the known-injective canonical! testset.
    V = graded_space(:U1, 0=>1, 1=>1, -1=>1, 2=>1, -2=>1)
    ψ = rand_iMPS(P, V, 2)
    @test all(norm(ψ.Γ[i]) > 0 for i in 1:2)
    canonical!(ψ)

    norm_before = schmidt_values(ψ, 1)

    # The identity gate on two physical sites should leave ψ unchanged up to
    # truncation noise.
    Iop = id(ComplexF64, P ⊗ P)
    applygate!(ψ, Iop, 1, 2; maxdim=8)

    norm_after = schmidt_values(ψ, 1)

    # After truncation the kept Schmidt values should match the pre-gate ones
    # (modulo numerical noise and the truncation-to-maxdim=8 contract).
    n_keep = min(length(norm_before), length(norm_after), 8)
    @test isapprox(norm_before[1:n_keep], norm_after[1:n_keep]; atol=1e-9)
end

@testset "graded gate selects rank from the global weighted spectrum" begin
    initial = product_iMPS(:Z2, [0, 1], [0, 0, 0, 0])
    P = codomain(initial.Γ[1])[2]
    G = id(ComplexF64, P ⊗ P)
    θ = 0.4
    block(G, Z2Irrep(0)) .= [cos(θ) -sin(θ); sin(θ) cos(θ)]
    missing = sin(θ)^2

    ψ = deepcopy(initial)
    _, report = applygate!(ψ, G, 1, 2; maxdim=1, return_stats=true)
    stat = only(report.bond_stats)
    @test report.support == (1, 2)
    @test stat.bond == 1
    @test stat.chi_req == 2 && stat.chi_keep == 1 && stat.saturated && !stat.target_met
    @test stat.discarded_weight ≈ missing
    @test stat.smallest_kept_sv ≈ cos(θ)
    @test stat.largest_discarded_sv ≈ sin(θ)

    fast = applygate!(deepcopy(initial), G, 1, 2; maxdim=1)
    @test convert.(Array, fast.Γ) ≈ convert.(Array, ψ.Γ)
    @test schmidt_values(fast, 1) ≈ schmidt_values(ψ, 1)

    tied = copy(G)
    block(tied, Z2Irrep(0)) .= [1.0 -1.0; 1.0 1.0] ./ sqrt(2)
    fast = applygate!(deepcopy(initial), tied, 1, 2; maxdim=1)
    measured, tied_report = applygate!(deepcopy(initial), tied, 1, 2;
                                     maxdim=1, return_stats=true)
    @test domain(fast.λ[1]) == domain(measured.λ[1])
    @test only(tied_report.bond_stats).discarded_weight ≈ 0.5

    tiny = copy(G)
    block(tiny, Z2Irrep(0)) .= [1.0 -1e-9; 1e-9 1.0]
    _, tiny_report = applygate!(deepcopy(initial), tiny, 1, 2;
                                maxdim=1, return_stats=true)
    tiny_stat = only(tiny_report.bond_stats)
    @test tiny_stat.chi_req == 2 && tiny_stat.saturated && !tiny_stat.target_met
    @test tiny_stat.discarded_weight ≈ 1e-18

    ψ = deepcopy(initial)
    _, report = applygate!(ψ, G, 1, 2; maxdim=2, truncerr=missing + 0.01,
                           return_stats=true)
    stat = only(report.bond_stats)
    @test stat.chi_req == 1 && stat.chi_keep == 1 && !stat.saturated && stat.target_met
    @test stat.discarded_weight ≈ missing

    ψ = deepcopy(initial)
    _, report = applygate!(ψ, G, 1, 2; maxdim=2, mindim=2, truncerr=missing + 0.01,
                           svd_min=0.5, return_stats=true)
    stat = only(report.bond_stats)
    @test stat.chi_req == 1 && stat.chi_keep == 2
    @test stat.discarded_weight == 0
    @test schmidt_values(ψ, 1) ≈ [cos(θ), sin(θ)]

    ψ = deepcopy(initial)
    _, report = applygate!(ψ, G, 1, 2; maxdim=2, truncerr=0.01,
                           svd_min=0.5, return_stats=true)
    stat = only(report.bond_stats)
    @test stat.chi_req == 2 && stat.chi_keep == 1 && !stat.saturated && !stat.target_met
    @test stat.discarded_weight ≈ missing

    ψ = deepcopy(initial)
    state, report = evolve!(ψ, [(G, 1, 2), (G, 3, 4)], 1; maxdim=1, return_stats=true)
    @test state === ψ
    @test map(update -> only(update.bond_stats).bond, report.gate_updates) == [1, 3]
    @test report.max_kept_dim == 1
    @test report.num_saturated == 2
    @test report.mean_discarded_weight ≈ report.max_discarded_weight ≈ missing
end

@testset "graded gate gauge checkpoint is a fixed-space restoration" begin
    ψ = product_iMPS(:U1, [-1, 1], [1, -1, 1, -1])
    P = codomain(ψ.Γ[1])[2]
    G = 0.5 * id(ComplexF64, P ⊗ P)
    ψ0 = deepcopy(ψ)
    raw = applygate!(deepcopy(ψ), G, 2, 3; renormalize=false)
    @test schmidt_values(raw, 2) ≈ [0.5]
    result, report = applygate!(ψ, G, 2, 3; gauge=:gram, return_stats=true)
    @test result === ψ
    @test only(report.bond_stats).chi_keep == 1
    @test domain.(ψ.λ) == domain.(ψ0.λ)
    for i in 1:ψ.n
        @test norm(_TKExt._apply_site_transfer(ψ.Γ[i], id(ComplexF64, domain(ψ.Γ[i])[1]), :r)
                   - id(ComplexF64, codomain(ψ.Γ[i])[1])) < 1e-10
    end
    @test_throws ArgumentError applygate!(ψ, G, 2, 3; gauge=:qr)
    @test_throws ArgumentError applygate!(ψ, G, 2, 3; gauge=:gram, renormalize=false)
    @test_throws ArgumentError applygate!(ψ, zero(G), 2, 3)
    @test_throws ArgumentError applygate!(ψ, zero(G), 2, 3; return_stats=true)
    @test convert.(Array, ψ.Γ) ≈ convert.(Array, ψ0.Γ)
end

@testset "graded transfer solve returns environments to the truncation seam" begin
    Random.seed!(922)
    P = graded_space(:Z2, 0=>2, 1=>1)
    small = graded_space(:Z2, 0=>1, 1=>1)
    large = graded_space(:Z2, 0=>3, 1=>3)
    ψ = _TKExt._rand_symmetric_iMPS(P, [small, large, large, large])
    seam = _TKExt._smallest_graded_seam(ψ)
    @test seam == 1
    for dir in (:r, :l)
        λ, env = _TKExt._dominant_fixed_point(ψ; dir, seam, tol=1e-12, maxiter=200)
        λref, reference = _TKExt._dominant_fixed_point(ψ; dir, tol=1e-12, maxiter=200)
        wrap = _TKExt._fixed_point_at_wrap(ψ, env, seam, dir)
        @test λ ≈ λref rtol=1e-9
        @test norm(wrap - reference) < 1e-8
        @test norm(_TKExt._apply_transfer_unit_cell(ψ, wrap; dir) - λ * wrap) < 1e-9 * λ
    end
    @test canonical!(ψ; maxdim=2, noninjective=:error) === ψ
    @test all(v -> length(v) <= 2, [schmidt_values(ψ, i) for i in 1:ψ.n])
end

@testset "graded peripheral diagnostic and inverse-free support" begin
    P = graded_space(:Z2, 0=>2)
    V = graded_space(:Z2, 0=>1, 1=>1)
    A = zeros(ComplexF64, V ⊗ P ← V)
    block(A, Z2Irrep(0))[1, 1] = 1
    block(A, Z2Irrep(1))[2, 1] = 1
    λ = DiagonalTensorMap([1.0, 1e-9], V)
    ψ = iMPS([copy(A), copy(A)], [copy(λ), copy(λ)], 2)
    @test_throws ArgumentError canonical!(ψ; noninjective=:error)
    @test_throws ArgumentError restore_canonical!(ψ; noninjective=:error)
    @test all(T -> T == A, ψ.Γ)

    G = id(ComplexF64, P ⊗ P)
    _, report = applygate!(ψ, G, 1, 2; maxdim=2, mindim=2, svd_min=1e-8, return_stats=true)
    @test only(report.bond_stats).chi_keep == 2
    @test schmidt_values(ψ, 1) ≈ [1.0, 1e-9] atol=1e-14
    for i in 1:ψ.n
        @test norm(_TKExt._apply_site_transfer(ψ.Γ[i], id(ComplexF64, V), :r)
                   - id(ComplexF64, V)) < 1e-12
    end
end

@testset "applygate! validates truncation kwargs" begin
    # The symmetric path used to accept `kwargs...` and silently drop
    # `mindim`/`truncerr`, plus typo kwargs. Match the dense path's
    # `_resolve_svd_min` / `_validate_truncation_args` contract.
    ψ = product_iMPS(:U1, [-1, 1], [1, -1])
    P = codomain(ψ.Γ[1])[2]
    Iop = id(ComplexF64, P ⊗ P)

    # cutoff and svd_min are aliases; supplying both is ambiguous.
    @test_throws ArgumentError applygate!(ψ, Iop, 1, 2; cutoff=1e-10, svd_min=1e-10)

    @test_throws ArgumentError applygate!(ψ, Iop, 1, 2; mindim=2, maxdim=1)

    # Negative / non-finite truncation knobs are rejected.
    @test_throws ArgumentError applygate!(ψ, Iop, 1, 2; cutoff=-1.0)
    @test_throws ArgumentError applygate!(ψ, Iop, 1, 2; svd_min=-1.0)
    @test_throws ArgumentError applygate!(ψ, Iop, 1, 2; truncerr=-1e-6)

    # Typo kwargs are caught because the `kwargs...` catch-all is gone.
    @test_throws MethodError applygate!(ψ, Iop, 1, 2; typo_kw=true)
end

@testset "applygate! normalizes periodic site indices" begin
    # On n=2 the labels (3, 2) and (1, 2) describe the same cut after periodic
    # reduction. The dense path normalizes via `_normalize_gate_sites`; the
    # symmetric path should match. Before this fix the out-of-range label
    # crashed at `ψ.Γ[3]`.
    ψ = product_iMPS(:U1, [-1, 1], [1, -1])
    P = codomain(ψ.Γ[1])[2]
    Iop = id(ComplexF64, P ⊗ P)
    applygate!(ψ, Iop, 3, 2)            # = applygate!(ψ, Iop, 1, 2) after normalize
    @test ψ.n == 2
    # Non-nearest-neighbour pairs are still rejected after normalization.
    @test_throws ArgumentError applygate!(ψ, Iop, 1, 1)
end

@testset "evolve! routes through symmetric applygate!" begin
    using Random
    Random.seed!(2)
    P = graded_space(:U1, 1=>1, -1=>1)
    # Regression (2026-06-09 review, P0): this testset used to build its state
    # from the pure-even bond space (0=>2, 2=>1, -2=>1), which is
    # charge-frustrated against the ±1 physical charges — every site
    # hom-space had dimension zero, the state was identically zero, and the
    # test passed vacuously because it asserted only `isa`. That construction
    # must now throw the informative ArgumentError instead of producing a
    # silent zero state.
    V_dead = graded_space(:U1, 0=>2, 2=>1, -2=>1)
    @test_throws ArgumentError rand_iMPS(P, V_dead, 2)

    # The actual routing test, on a valid mixed-parity state (the
    # known-injective (V, seed=2) pair from the canonical! testset).
    V = graded_space(:U1, 0=>1, 1=>1, -1=>1, 2=>1, -2=>1)
    ψ = rand_iMPS(P, V, 2)
    canonical!(ψ)
    @test all(norm(ψ.Γ[i]) > 0 for i in 1:2)
    Iop = id(ComplexF64, P ⊗ P)
    gates = [(Iop, 1, 2), (Iop, 2, 1)]
    evolve!(ψ, gates, 3; maxdim=8)
    @test ψ.Γ[1] isa AbstractTensorMap
    @test ψ.λ[1] isa DiagonalTensorMap
    # The evolved state stays nonzero with a normalised Schmidt spectrum —
    # the old zero state sailed through evolve! with all-zero tensors.
    @test all(norm(ψ.Γ[i]) > 0 for i in 1:2)
    for i in 1:ψ.n
        @test isapprox(sum(abs2, schmidt_values(ψ, i)), 1.0; atol=1e-8)
    end
end

@testset "evolve! end-to-end on a Z2 product state" begin
    # Build a Z_2 product state whose flux closes mod 2, apply identity gates
    # via evolve!, and verify the Z_2 grading is preserved at every bond.
    # This is the smallest end-to-end exercise of the Z_2 dispatch path
    # through product_iMPS → canonical! → applygate!.
    ψ = product_iMPS(:Z2, [0, 1], [1, 1])
    P = codomain(ψ.Γ[1])[2]
    Iop = id(ComplexF64, P ⊗ P)
    gates = [(Iop, 1, 2), (Iop, 2, 1)]
    evolve!(ψ, gates, 3; maxdim=4)
    @test ψ.n == 2
    @test sectortype(codomain(ψ.Γ[1])[1]) == Z2Irrep
    for i in 1:ψ.n
        Vr      = domain(ψ.Γ[i])[1]
        Vl_next = codomain(ψ.Γ[mod1(i + 1, ψ.n)])[1]
        @test Vr == Vl_next
    end
end

@testset "evolve! propagates cutoff to symmetric applygate!" begin
    # Build a Néel state and evolve with an entangling gate so the bond grows.
    # With a loose cutoff the truncation should drop modes; with a tight cutoff
    # all modes are kept. Comparing the two bond dimensions verifies that the
    # base `evolve!` cutoff actually reaches the symmetric SVD.
    Sz, SzSz, SpSm, SmSp = spin_half_ops(:U1)
    h = SzSz + 0.5 * (SpSm + SmSp)
    dt = 0.1
    gate = exp(-dt * h)
    gates = [(gate, 1, 2), (gate, 2, 1)]

    ψ_loose = product_iMPS(:U1, [-1, 1], [1, -1])
    evolve!(ψ_loose, gates, 5; maxdim=64, cutoff=0.5)

    ψ_tight = product_iMPS(:U1, [-1, 1], [1, -1])
    evolve!(ψ_tight, gates, 5; maxdim=64, cutoff=1e-14)

    χ_loose = sum(dim(domain(λ)[1]) for λ in ψ_loose.λ)
    χ_tight = sum(dim(domain(λ)[1]) for λ in ψ_tight.λ)
    @test χ_loose < χ_tight
end

# ─────────────────────────────────────────────────────────────────────────────
# Chunk 7: Symmetric observables
# ─────────────────────────────────────────────────────────────────────────────

@testset "ent_S on symmetric iMPS" begin
    using Random
    Random.seed!(2)
    P = graded_space(:U1, 1=>1, -1=>1)
    # Mixed-parity bond space (the previous pure-even choice was
    # charge-frustrated and produced a zero state with ent_S ≡ 0; it is
    # rejected now). With a real random state the entropy is strictly positive.
    V = graded_space(:U1, 0=>1, 1=>1, -1=>1, 2=>1, -2=>1)
    ψ = rand_iMPS(P, V, 2)
    canonical!(ψ)
    S = ent_S(ψ, 1)
    @test S > 0
    @test isfinite(S)
end

@testset "one-site expect and energy_density" begin
    # Néel state in Sz=0 sector
    ψ = product_iMPS(:U1, [-1, 1], [1, -1])
    Sz, SzSz, SpSm, SmSp = spin_half_ops(:U1)

    # Site-resolved magnetisations: site 1 has Sz=+1 (occupation +1 in 2*Sz units → +0.5 in Sz)
    val1 = expect(ψ, Sz, 1, 1)
    val2 = expect(ψ, Sz, 2, 2)
    @test isapprox(real(val1),  0.5; atol=1e-10)
    @test isapprox(real(val2), -0.5; atol=1e-10)
    @test isapprox(imag(val1),  0.0; atol=1e-10)

    # Total Sz over unit cell averages to 0 (Sz=0 sector)
    @test isapprox(real(val1) + real(val2), 0.0; atol=1e-10)

    # Heisenberg density on Néel: <SzSz> = -0.25 (the Sz⊗Sz piece on antialigned spins);
    # the off-diagonal SpSm, SmSp pieces evaluate to 0 on a product state.
    h = SzSz + 0.5 * (SpSm + SmSp)
    e = energy_density(ψ, h)
    @test isapprox(real(e), -0.25; atol=1e-10)
    @test isapprox(imag(e),  0.0;  atol=1e-10)
end

@testset "applygate! preserves canonical form across many gate applications" begin
    # Use imaginary-time Heisenberg gates starting from the Néel product state.
    # The Néel state has bond dim 1 (only U1(0) sector). Under imaginary-time
    # evolution the bond grows gradually — we use maxdim=4 to keep it bounded
    # well below truncation noise. Because only the U1(0) sector is populated,
    # no sector can be accidentally cut to zero by the SVD cutoff, making the
    # invariant checks reliable.
    Sz, SzSz, SpSm, SmSp = spin_half_ops(:U1)
    h = SzSz + 0.5 * (SpSm + SmSp)
    dt = 0.05
    G = exp(-dt * h)   # imaginary-time gate (real, non-unitary)
    ψ = product_iMPS(:U1, [-1, 1], [1, -1])   # Néel product state, bond dim 1

    # Apply 20 full Trotter steps (non-wrap then wrap gate each step).
    # These are non-unitary imaginary-time gates, so pass recanonicalize=true
    # to restore canonical form after each wrap gate.
    for step in 1:20
        applygate!(ψ, G, 1, 2; maxdim=4, recanonicalize=true)
        applygate!(ψ, G, 2, 1; maxdim=4, recanonicalize=true)
    end

    # The canonical-form invariant: ψ.Γ[i] should remain a right-isometry,
    # i.e., Σ_s Γ[i]_{a,s,c} · conj(Γ[i]_{b,s,c}) ≈ δ_{ab} on the codomain bond.
    for i in 1:ψ.n
        Γ = ψ.Γ[i]
        @tensor R[a; b] := Γ[a, s, c] * conj(Γ[b, s, c])
        for (sec, blk) in blocks(R)
            ident = Matrix{ComplexF64}(I, size(blk))
            @test isapprox(blk, ident; atol=1e-8)
        end
    end

    # Schmidt-value normalisation invariant.
    for i in 1:ψ.n
        @test isapprox(sum(abs2, schmidt_values(ψ, i)), 1.0; atol=1e-8)
    end
end

@testset "dense and symmetric backends agree on one Heisenberg gate" begin
    # Same physical setup in both backends (Néel state, spin-1/2 XXX), apply
    # one imaginary-time gate, compare energy densities. This catches
    # convention drifts between paths — exactly the kind of bug that bit
    # `expect` / `energy_density` during the symmetric rollout (one vs two
    # λL factors).
    dt = 0.05

    # Dense Néel state and Heisenberg gate.
    Sz_d = ComplexF64[0.5  0; 0 -0.5]
    Sp_d = ComplexF64[0   1; 0  0]
    Sm_d = ComplexF64[0   0; 1  0]
    h_d = real(kron(Sz_d, Sz_d) + 0.5 * (kron(Sp_d, Sm_d) + kron(Sm_d, Sp_d)))
    gate_d = exp(-dt * Matrix(h_d))
    up   = ComplexF64[1, 0]
    down = ComplexF64[0, 1]
    ψ_d = product_iMPS(ComplexF64, [up, down])

    # Symmetric Néel state and gate via the U(1) helper.
    ψ_s = product_iMPS(:U1, [-1, 1], [1, -1])
    Sz_s, SzSz, SpSm, SmSp = spin_half_ops(:U1)
    h_s = SzSz + 0.5 * (SpSm + SmSp)
    gate_s = exp(-dt * h_s)

    # Pre-gate: ⟨h⟩ on Néel is exactly -0.25, both backends agree.
    @test isapprox(real(energy_density(ψ_d, h_d)), -0.25; atol=1e-9)
    @test isapprox(real(energy_density(ψ_s, h_s)), -0.25; atol=1e-9)

    # Apply one gate per backend at the same bond, compare.
    applygate!(ψ_d, gate_d, 1, 2)
    applygate!(ψ_s, gate_s, 1, 2)
    E_d_after = real(energy_density(ψ_d, h_d))
    E_s_after = real(energy_density(ψ_s, h_s))
    @test isapprox(E_d_after, E_s_after; atol=1e-7)
    @test E_d_after < -0.25   # imaginary-time gate lowers the energy
end

@testset "dense vs symmetric observables on a non-trivial Schmidt spectrum" begin
    # Build a state with a meaningfully non-trivial λ on both backends by
    # imaginary-time evolving the Néel state under Heisenberg for many steps.
    # Then cross-check both `expect` (one-site) and `energy_density` (two-site)
    # between dense and symmetric. The earlier "one gate" test only exercises
    # a bond-dim-2 λ; this one builds a fuller spectrum so the λL contraction
    # in the symmetric path is exercised on every non-trivial entry.
    dt = 0.05
    nsteps = 20
    maxdim = 8

    # Dense path.
    Sz_d = ComplexF64[0.5  0; 0 -0.5]
    Sp_d = ComplexF64[0   1; 0  0]
    Sm_d = ComplexF64[0   0; 1  0]
    h_d  = real(kron(Sz_d, Sz_d) + 0.5 * (kron(Sp_d, Sm_d) + kron(Sm_d, Sp_d)))
    G_d  = exp(-dt * Matrix(h_d))
    up   = ComplexF64[1, 0]
    down = ComplexF64[0, 1]
    ψ_d  = product_iMPS(ComplexF64, [up, down])

    # Symmetric path.
    ψ_s = product_iMPS(:U1, [-1, 1], [1, -1])
    Sz_s, SzSz, SpSm, SmSp = spin_half_ops(:U1)
    h_s = SzSz + 0.5 * (SpSm + SmSp)
    G_s = exp(-dt * h_s)

    # Imaginary-time gates are non-unitary, so re-canonicalise each wrap gate.
    for _ in 1:nsteps
        applygate!(ψ_d, G_d, 1, 2; maxdim=maxdim, recanonicalize=true)
        applygate!(ψ_d, G_d, 2, 1; maxdim=maxdim, recanonicalize=true)
        applygate!(ψ_s, G_s, 1, 2; maxdim=maxdim, recanonicalize=true)
        applygate!(ψ_s, G_s, 2, 1; maxdim=maxdim, recanonicalize=true)
    end

    # Sanity: the symmetric state has actually grown a non-trivial Schmidt
    # spectrum (more than one nonzero value). If this fails, the test below
    # is too easy and not exercising the λL contraction we care about.
    @test count(>(1e-6), schmidt_values(ψ_s, 1)) ≥ 2
    @test count(>(1e-6), schmidt_values(ψ_s, 2)) ≥ 2

    # Schmidt-value normalisation on the symmetric side.
    for i in 1:ψ_s.n
        @test isapprox(sum(abs2, schmidt_values(ψ_s, i)), 1.0; atol=1e-8)
    end

    # One-site Sz expectation values agree per site.
    for i in 1:2
        e_d = expect(ψ_d, Sz_d, i, i)
        e_s = expect(ψ_s, Sz_s, i, i)
        @test isapprox(real(e_d), real(e_s); atol=1e-6)
    end

    # Two-site energy density agrees.
    E_d = real(energy_density(ψ_d, h_d))
    E_s = real(energy_density(ψ_s, h_s))
    @test isapprox(E_d, E_s; atol=1e-6)
    # Sanity: imaginary-time evolution drove the energy below the product-state value.
    @test E_s < -0.4
end

# ─────────────────────────────────────────────────────────────────────────────
# Post-review polish tests (blocking fixes #1, #2, important fix #1)
# ─────────────────────────────────────────────────────────────────────────────

@testset "canonical! handles previously-non-injective seeds" begin
    using Random
    # Seeds 1, 3, 4, 5, 9 used to land in the non-injective regime for this
    # (P, V) configuration (asymmetric left/right transfer eigenvalues) and
    # made `canonical!` throw. After tightening the dominant-eigenvector
    # selection in `_dominant_fixed_point` (filter to the top-magnitude tier,
    # then pick the most PSD member), the routine successfully canonicalises
    # these inputs and produces a valid right-canonical form.
    P = graded_space(:U1, 1=>1, -1=>1)
    V = graded_space(:U1, 0=>1, 1=>1, -1=>1, 2=>1, -2=>1)
    for seed in (1, 3, 4, 5, 9)
        Random.seed!(seed)
        ψ = rand_iMPS(P, V, 2)
        canonical!(ψ)
        # Schmidt² sums to 1 on every bond.
        for i in 1:ψ.n
            @test isapprox(sum(abs2, schmidt_values(ψ, i)), 1.0; atol=1e-9)
        end
    end
end

@testset "canonical! honours small cutoff" begin
    using Random
    # With the previous hardcoded sqrt(eps) ≈ 1.5e-8 threshold in _block_isqrt
    # and _diag_inverse, a cutoff of 1e-14 was silently ignored. Now the helpers
    # honour the user's value. We use the same (P, V, n=2, seed=2) as the main
    # canonical! test (which is a known-injective configuration) to ensure
    # the test exercises the canonical form rather than the non-injective throw.
    Random.seed!(2)
    P = graded_space(:U1, 1=>1, -1=>1)
    V = graded_space(:U1, 0=>1, 1=>1, -1=>1, 2=>1, -2=>1)
    ψ = rand_iMPS(P, V, 2)
    canonical!(ψ; cutoff=1e-14)
    vals = schmidt_values(ψ, 1)
    @test issorted(vals; rev=true)
    @test isapprox(sum(abs2, vals), 1.0; atol=1e-9)
    # Any sub-eps noise modes must be cleared — if cutoff were silently floored
    # at sqrt(eps) ≈ 1.5e-8, this assertion would not be informative; with the
    # user-supplied 1e-14 in effect, the kept entries must all clear it.
    @test all(>(1e-14), vals)
end

@testset "_diag_inverse cutoff floor" begin
    # Internal-helper unit test: a Schmidt block with one mid-range value and
    # one machine-noise-scale value must invert the first and zero the second
    # exactly when the user's cutoff is above the noise but below the signal.
    # Tightening the cutoff below the noise should then invert both.
    V = graded_space(:U1, 0=>2)              # one block of size 2
    λ = DiagonalTensorMap([1.0, 1e-10], V)

    # cutoff well above 1e-10 → noise mode zeroed, signal mode inverted.
    inv_clip = _TKExt._diag_inverse(λ; cutoff=1e-8)
    vals_clip = [v for (_, blk) in blocks(inv_clip) for v in diag(blk)]
    @test sort(real.(vals_clip); rev=true) ≈ [1.0, 0.0] atol=1e-12

    # cutoff well below 1e-10 → both modes inverted (the noise becomes 1e10).
    inv_keep = _TKExt._diag_inverse(λ; cutoff=1e-14)
    vals_keep = sort([real(v) for (_, blk) in blocks(inv_keep) for v in diag(blk)]; rev=true)
    @test vals_keep[1] ≈ 1e10 rtol=1e-6
    @test vals_keep[2] ≈ 1.0  rtol=1e-12

    # A pure-zero entry is always zeroed (never produces Inf).
    λ_zero = DiagonalTensorMap([1.0, 0.0], V)
    inv_zero = _TKExt._diag_inverse(λ_zero; cutoff=1e-14)
    vals_zero = sort([real(v) for (_, blk) in blocks(inv_zero) for v in diag(blk)]; rev=true)
    @test vals_zero == [1.0, 0.0]
end

@testset "non-identity Z2 gate preserves parity and grows both sectors" begin
    # Apply a parity-preserving rotation in the (|00>, |11>) subspace to a
    # Z2 product state. Before the gate, every bond sits in a single sector;
    # after the rotation the bond must carry both Z2 sectors (since
    # cos|00>+sin|11> Schmidt-decomposes into one even-parity and one
    # odd-parity left/right piece). Verifies that the Z2-graded gate is
    # actually moving weight between blocks, not silently truncating one.
    P = graded_space(:Z2, 0=>1, 1=>1)

    # Build the parity-preserving rotation: identity on the odd (parity-1)
    # block, π/4 rotation in the even (parity-0) block mixing |00> ↔ |11>.
    G = zeros(ComplexF64, (P ⊗ P) ← (P ⊗ P))
    θ = π/4
    B0 = block(G, Z2Irrep(0))
    B0[1, 1] =  cos(θ); B0[1, 2] = -sin(θ)
    B0[2, 1] =  sin(θ); B0[2, 2] =  cos(θ)
    B1 = block(G, Z2Irrep(1))
    B1[1, 1] = 1.0
    B1[2, 2] = 1.0

    # Initial Z2 product state [0, 0]: every bond has the trivial Z2 grading,
    # carrying only sector 0.
    ψ = product_iMPS(:Z2, [0, 1], [0, 0])
    @test sectortype(domain(ψ.Γ[1])[1]) == Z2Irrep
    bond_sectors_before = collect(sectors(domain(ψ.Γ[1])[1]))
    @test length(bond_sectors_before) == 1

    # Apply the non-identity gate.
    applygate!(ψ, G, 1, 2; maxdim=4)

    # The post-gate bond between sites 1 and 2 must carry both Z2 sectors —
    # the rotation entangled the parity-0 subspace across the cut, leaving a
    # non-trivial dim ≥ 1 in each sector.
    Vbond = domain(ψ.Γ[1])[1]
    sect_after = Dict(s => dim(Vbond, s) for s in sectors(Vbond))
    @test haskey(sect_after, Z2Irrep(0)) && sect_after[Z2Irrep(0)] >= 1
    @test haskey(sect_after, Z2Irrep(1)) && sect_after[Z2Irrep(1)] >= 1

    # Schmidt spectrum stays a probability distribution (renormalized=true).
    vals = schmidt_values(ψ, 1)
    @test isapprox(sum(abs2, vals), 1.0; atol=1e-10)
    # And the two retained Schmidt values are exactly the rotation's |cos θ|,
    # |sin θ| (the simplest case where we know the answer analytically).
    @test sort(vals; rev=true) ≈ sort([cos(θ), sin(θ)]; rev=true) atol=1e-10
end
