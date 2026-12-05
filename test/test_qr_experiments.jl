using Test
using LinearAlgebra
using Random
using InfiniteTEBD
using TensorKit: dim, domain, left_orth, ←

include(joinpath(@__DIR__, "..", "bench", "ExperimentalGradedQRTEBD.jl"))

@testset "QR-TEBD CERTIFIES THE WRITTEN RIGHT PROJECTION" begin
    M = [1.0 0.0; 1.0 1.0]
    seed = reshape([1.0, -1.0], 2, 1) / sqrt(2)
    S, Vt, info = ExperimentalQRTEBD._qr_two_site_split(M, seed;
        maxdim=1, projection_tol=0.4, expansion=0)
    @test info.used_qr && info.target_met
    @test only(S) ≈ sqrt(2)
    @test info.projection_error ≈ 1/3
    @test info.projection_error ≈ norm(M - M * Vt' * Vt)^2 / norm(M)^2

    _, _, fallback = ExperimentalQRTEBD._qr_two_site_split(M, seed;
        maxdim=1, projection_tol=0.01, expansion=0)
    @test !fallback.used_qr && !fallback.target_met
    @test fallback.projection_error ≈ last(svdvals(M))^2 / sum(abs2, M)

    # The right-space certificate also applies to the unnormalized tensor
    # reconstructed by the actual adjacent periodic gate path.
    rng = MersenneTwister(803)
    d, χ = 4, 3
    a = iMPS([randn(rng, ComplexF64, χ, d, χ) for _ in 1:3])
    X = Diagonal(ComplexF64[1, 1, -1, -1])
    G = exp(-1e-3im * kron(X, X))
    b = deepcopy(a)
    stats = ExperimentalQRTEBD._applygate_qr_experiment!(a, G, 3, 1;
        maxdim=χ, projection_tol=1e-5, expansion=2)
    applygate!(b, G, 3, 1; maxdim=χ)
    @test stats.used_qr && stats.target_met
    @test maximum(length.(a.λ)) <= χ
    @test inner_product(a, b) / sqrt(inner_product(a)*inner_product(b)) ≈ 1 atol=1e-6
end

@testset "experimental graded QR cut uses a global rank cap" begin
    Random.seed!(6018)
    V = graded_space(:U1, -1=>8, 0=>9, 1=>8)
    W = graded_space(:U1, -1=>2, 0=>2)
    seed, _ = left_orth(randn(ComplexF64, V ← W))
    M = randn(ComplexF64, V ← W) * seed' + 1e-5 * randn(ComplexF64, V ← V)
    U, S, Vt, info = ExperimentalGradedQRTEBD._symmetric_qr_split(M, seed;
        maxdim=4, projection_tol=1e-6, expansion=2)
    @test info.used_qr && info.target_met
    @test dim(domain(S)[1]) == 4
    @test info.projection_error ≈ norm(M - U*S*Vt)^2/norm(M)^2 atol=1e-14
    U, S, Vt, info = ExperimentalGradedQRTEBD._symmetric_qr_split(M, seed;
        maxdim=4, projection_tol=0.0, expansion=2)
    @test !info.used_qr && !info.target_met
    @test dim(domain(S)[1]) == 4
    @test info.projection_error ≈ norm(M - U*S*Vt)^2/norm(M)^2 atol=1e-14
end
