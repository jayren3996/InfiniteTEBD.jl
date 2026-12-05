# States and measurements API

```@autodocs
Modules = [InfiniteTEBD]
Private = false
Order = [:type, :function]
Pages = ["InfiniteTEBD.jl", "iMPS.jl", "Schmidt.jl", "SymmetricStubs.jl", "Miscellaneous.jl",
         "TensorAlgebra.jl", "Contractions.jl", "Krylov.jl", "ReducedDensity.jl"]
```

## Finite ITensor window

Load `ITensors` and `ITensorMPS` to use this conversion. For local observables
in the thermodynamic limit, use the [Observables guide](observables.md).

```@docs
InfiniteTEBD.imps2mps
```
