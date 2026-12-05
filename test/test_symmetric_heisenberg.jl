using Test
using InfiniteTEBD
using TensorKit
using LinearAlgebra
using Random

@testset "Heisenberg XXZ symmetric iTEBD" begin
    Random.seed!(2)
    Sz, SzSz, SpSm, SmSp = spin_half_ops(:U1)

    # Heisenberg density h = Sz⊗Sz + 0.5*(S+⊗S- + S-⊗S+)
    h = SzSz + 0.5 * (SpSm + SmSp)

    # Start in the Néel state (Sz=0 sector)
    ψ = product_iMPS(:U1, [-1, 1], [1, -1])
    dt = 0.05
    gates = [(exp(-dt * h), 1, 2), (exp(-dt * h), 2, 1)]
    evolve!(ψ, gates, 400; maxdim=32, cutoff=1e-10, recanonicalize=true)

    e = energy_density(ψ, h)
    # Bethe-ansatz ground-state energy density of the spin-1/2 Heisenberg chain
    # is e_∞ = 1/4 - ln(2) ≈ -0.4431.
    @test isapprox(e, 1/4 - log(2); atol=1e-3)
end
