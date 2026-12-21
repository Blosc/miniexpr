# Getting started with miniexpr

Start with the [formula example](../examples/01_formula_kernel.c). It computes
`a * 2.0 + b` on four pairs of doubles. From the repository root, run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/examples/01_formula_kernel
```

The example prints

```text
out[0] = 12.0
out[1] = 24.0
out[2] = 36.0
out[3] = 48.0
```

1. Include `miniexpr_kernel.h` and declare an `me_input_spec` for each input.
   The example sets each numeric item size to zero to use the dtype width.
2. Initialize `me_signature` with `ME_SIGNATURE_INITIALIZER`. Set `inputs`
   and `ninputs`. The default output dtype is inferred.
3. Call `me_prepare_formula`. To compute Euclidean distances instead, change
   the source string to `"sqrt(a*a + b*b)"`.
4. Bind each array in signature order and set the capacity in bytes.
   Set `block.nitems` to the number of input pairs and call `me_eval_block`.
   You can reuse the kernel for subsequent blocks of different lengths.
5. Check each return status and inspect `err.message` on failure.
   Call `me_kernel_free` after the last evaluation.

For control flow, see the [Menudet example](../examples/02_menudet_kernel.c).
For a project using the installed CMake package, link the exported core target.

```cmake
find_package(miniexpr CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE miniexpr::core)
```

See the [kernel API](core-api.md) for masks, captures, reductions and padded
blocks, and the [migration guide](c-api-1.md) for 0.x applications.
