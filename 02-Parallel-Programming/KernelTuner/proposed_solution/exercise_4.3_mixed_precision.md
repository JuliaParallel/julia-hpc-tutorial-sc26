# Exercise 4.3: Accuracy tuning and mixed precision

## Solution

```julia
storage(A) = KernelTuner.Tunable("storage_type", Dict(i => FLOAT_TYPES[i].(A) for i in storage_ids))
```

```julia
accuracy_observer = AccuracyObserver("RMSE")
```

```julia
fastest_accurate = argmin(r -> r["time"], filter(r -> r["error"] <= max_error, results_mixed))
```

**Explanation**
1. `KernelTuner.Tunable(param, Dict(value => array))` lets Kernel Tuner pick the argument based on the value of a tunable parameter. `storage_ids` holds the positions in `FLOAT_TYPES = (Float16, BFloat16, Float32, Float64)` of the storage types that GPUDiscovery found to work on this GPU, e.g. `[1, 3, 4]` (`BFloat16` is only used for the arithmetic). For every configuration, Kernel Tuner passes the copy of the type at position `storage_type`, e.g. the `Float16` copy when it is 1. Positions are used because tunable parameters reach the kernel as `Val` arguments, which can hold numbers but not names. The kernel is generic, so the same code works with all array types.
2. `AccuracyObserver("RMSE")` compares the outputs to `answer` and adds the root-mean-square error to the results as `"error"`. Instead of `"RMSE"`, you can pass `"MAE"`, `"relative error"` or your own function `(answer, output) -> error`, e.g. `AccuracyObserver((answer, output) -> maximum(abs.(answer .- output)))` for the maximum error.
3. First keep only the configurations whose error is within the tolerance, then take the one with the lowest time, just like `fastest_overall` but on the filtered results.

## Answers to the questions

1. **Within the tolerance.** Only the configurations with 32- or 64-bit storage *and* 32- or 64-bit compute (64-bit only if your GPU supports it). `Float64` has a relative precision of about $10^{-16}$, `Float32` of about $10^{-7}$, `Float16` of about $10^{-3}$ and `BFloat16` of about $10^{-2}$: as soon as either the storage or the arithmetic uses a 16-bit type, the error grows by several orders of magnitude, well above $10^{-6}$.
2. **Are 16-bit configurations faster?** This depends on the GPU. 16-bit storage halves the data that is moved, which helps a memory-bound kernel such as this one (see Exercise 4.4). 16-bit arithmetic is faster on GPUs with fast `Float16` or `BFloat16` units, but on others it is no faster, or even slower because of the conversions between precisions. `Float16` and `BFloat16` move the same amount of data, so they differ only in how fast the GPU computes with them, and in accuracy: `BFloat16` has fewer digits but the range of `Float32`, which is why it is popular in machine learning. And when the kernel is small, the launch overhead and occupancy matter more than the precision.
3. **A full simulation.** Errors accumulate over thousands of time steps, and the Gray-Scott model is sensitive to small perturbations: patterns that form can come out completely different. 16-bit storage has an additional problem. The change per time step, `DU * dt`, is often much smaller than the spacing between `Float16` values around `u` (about $5 \cdot 10^{-4}$ for values near 1), so the update is rounded away and the simulation stalls. Accuracy should therefore be judged on the application's result, not only on a single step.
