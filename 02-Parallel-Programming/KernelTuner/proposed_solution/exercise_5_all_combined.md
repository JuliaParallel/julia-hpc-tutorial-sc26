# Exercise 5: All combined

## Solution

```julia
results_combined, env_combined = with_live_tuning_plot(cachefile_energy; plotter=plot_time_energy, energy_key=energy_key) do
    KernelTuner.tune_kernel(
        "gs_gpu_kernel_tiled!",
        get_cell_by_tag("gs_gpu_kernel_tiled"),
        (n, n),
        arguments,
        tune_params,                    # the large search space of Section 3.3
        restrictions=restrictions,
        grid_div_x=("block_size_x", "Q"), grid_div_y=("block_size_y", "P"),
        verbose=true,
        observers=[energy_observer],        # measure energy (Section 4.2)
        objective=energy_key,               # and optimize for it
        objective_higher_is_better=false,   # lower energy is better
        answer=answer,                      # verify the output (Section 4.1)
        atol=1e-5,
        strategy=strategy,                  # the strategy and limit (Section 3.2)
        strategy_options=strategy_options,
        metrics=metrics_combined,           # the metrics of Section 4.4, plus GFLOP/J
        cache=cachefile_energy,             # cache the results (Section 3.3)
    )
end
```

**Explanation.** Every feature is a keyword argument, so they combine freely. The metrics are those of Section 4.4, extended with the energy efficiency in GFLOP/J (`metrics_combined`, defined above the tuning), which uses the energy measured by the observer. Two details matter here. Measuring energy takes about a second per configuration, so without a strategy and limit, Kernel Tuner would brute-force all 525 configurations and take around ten minutes. And we use a separate cache file, because the results cached in Section 3.3 contain no energy measurements.

## Answers to the questions

1. **The Pareto front.** The numbers depend on your GPU and on the measurement noise; the cell below the tuning prints the trade-offs for you. Typically, the front holds only a few configurations, and the most energy-efficient one trades a small percentage of time for a small percentage of energy. If the front holds a single configuration, the fastest configuration is also the most efficient one.
2. **Choosing a configuration.** When time to solution is what limits you, e.g. a deadline or an allocation measured in node hours, choose the fastest configuration, at the start of the front. Under an energy or power budget, choose one further along the front, accepting a longer run time for the energy it saves. Every configuration on the front is a reasonable choice; which one is best depends on how you weigh time against energy.
3. **Configurations above the front** are *dominated*: some configuration on the front is both faster and uses less energy, so there is no reason to prefer them, whatever your weighing of time and energy. Keep the noise in mind, though: configurations just above the front may be just as good within the measurement precision.
4. **Adding mixed precision.** It does not simply add on; each part of the tuning has to change:
   - *Kernel:* a tiled kernel with the type parameters of `gs_gpu_kernel_mixed!`, i.e. `gs_gpu_kernel_tiled!` with `::Val{STORAGE_TYPE}` and `::Val{COMPUTE_TYPE}` added, its private tiles allocated in the compute type (`@private T (Q + 2, P + 2)`) and the values converted to `T` before the arithmetic. The array arguments are selected by `storage_type` with `KernelTuner.Tunable`, as in Section 4.3.
   - *Verification:* with `answer` and `atol=1e-5`, every configuration with 16-bit storage or arithmetic fails. Instead, measure the error with an `AccuracyObserver` against a 64-bit reference, and filter the configurations on a maximum error afterwards.
   - *Metrics:* `GB/s` counts 4 bytes per value, which is wrong for 16-bit and 64-bit storage. It has to become a Julia function that uses the storage type, e.g. `p -> 4 * sizeof(p["storage_type"]) * grid_points / 1e9 / (p["time"] / 1e3)`.
   - *Objectives:* the error becomes a third objective next to time and energy. Either treat it as a constraint (only consider configurations within the tolerance, as in Section 4.3), or look for the Pareto front in three dimensions.
   - *Search space:* the combinations of storage and compute types multiply the 525 configurations by up to 16, to about 8400. Within 30 seconds, at about a second per configuration with energy measurements, the strategy would see well under 1% of them. Raise the time limit, fix the workgroup and tile sizes to a few good values from earlier, or leave out combinations that make little sense, such as computing in a lower precision than the data is stored in.
