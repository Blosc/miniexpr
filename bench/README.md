# Core benchmarks

Build in Release mode with SLEEF enabled on a supported CPU to run all cases.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMINIEXPR_BUILD_BENCH=ON
cmake --build build --parallel
./build/bench/benchmark_grid_api
./build/bench/benchmark_menudet_core
```

[benchmark_grid_api](benchmark_grid_api.c) times a two-input formula on full
and partially padded grid blocks. Times include geometry and buffer handling.

[benchmark_menudet_core](benchmark_menudet_core.c) times arithmetic, SLEEF math,
block reduction, a bounded loop, streaming pairwise sum and an interpreted
formula. Preparation and warmup are outside the timed interval. The SLEEF case
requests that backend explicitly and fails if it is unavailable.

Compare median microseconds per call across repeated runs on the same machine
with the same compiler, build flags and environment. Check the backend column
for interpreter fallback. The checksum averages the first output value across
iterations. Use the test suite for full numerical comparisons.
