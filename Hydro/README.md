# HydroPINN has moved

The application, model code, tests and build targets are maintained at
https://github.com/behzadshakouri/HydroPINN.

```sh
git clone --recurse-submodules https://github.com/behzadshakouri/HydroPINN.git
```

The source folder there is `HydroPINN/`. This directory is a migration notice,
not an active application copy. Previously tracked research CSV artifacts and
local ignored data/build products are preserved here; they were not deleted
or silently published by the code migration. Original code and commit identifiers
remain available in PyTorchCPP history through commit
`3418e56b5228fd4f3d92cf78af1edfb38ab9d625`.

Shared wrappers and Utilities remain in PyTorchCPP for NeuroForge and the other
applications. The generic `physics_batch.h` boundary helper was retained at the
repository root because NeuralNetworkWrapper still uses it.
