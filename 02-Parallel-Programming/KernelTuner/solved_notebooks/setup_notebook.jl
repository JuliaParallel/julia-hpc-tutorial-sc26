# No need to touch this file, it's just used to set up the notebooks.

using Pkg
Pkg.activate(joinpath(@__DIR__))
Pkg.add(name="KernelAbstractions", version="0.10")
Pkg.add(["BenchmarkTools", "ProgressMeter", "Plots", "ColorTypes", "PythonCall", "JSON"])

Pkg.add(name="GPUDiscovery", version="0.2.1")
# Pkg.add(url="https://github.com/fjwillemsen/GPUDiscovery.jl")
# Pkg.develop(path="../../../../GPUDiscovery.jl")

# Detect the GPU and install the matching backend package (CUDA, AMDGPU, Metal or oneAPI) once.
# GPUDiscovery only asks the operating system, so no GPU package is loaded before all packages are installed.
using GPUDiscovery
platform = detect()
platform isa CPUPlatform && error(
    "No supported GPU detected: this tutorial needs an NVIDIA, AMD, Apple Silicon or Intel GPU. " *
        "On a cluster, make sure this notebook runs on a GPU compute node.")
GPUDiscovery.installed(platform) || GPUDiscovery.install(platform)

# Pkg.add(name="KernelTuner", version="1.3")
Pkg.develop(path="../../../../KernelTuner.jl")

function is_system_dark_mode()
    if Sys.isapple()
        # Checks macOS global preferences
        return success(`defaults read -g AppleInterfaceStyle`)
    elseif Sys.iswindows()
        # Checks Windows registry key for Dark Mode
        try
            reg_val = read(global_theme_cmd, String)
            return occursin("0x1", read(`reg query "HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize" /v AppsUseLightTheme`, String)) == false
        catch
            return false
        end
    else
        return false # Fallback for Linux or unexpected environments
    end
end

# Check if the system is in dark mode if the user has not set the `dark_mode` variable themselves
if !isdefined(Main, :dark_mode_override)
    dark_mode = is_system_dark_mode()
else
    dark_mode = Main.dark_mode_override
end

# Load required packages
using JSON
using PythonCall
using Statistics
using ProgressMeter
using BenchmarkTools
using Plots
using ColorTypes
using KernelAbstractions
using KernelTuner

# Set the default theme based on system dark mode preference
if dark_mode
    theme(:dark)
else
    theme(:default)
end

# Define a lightweight text wrapper class to get live stdout to the cell
sys = pyimport("sys")
@pyexec """
class JuliaTextStdout:
    def __init__(self, jl_print):
        self.jl_print = jl_print
    def write(self, string):
        if string:
            self.jl_print(string)
        return len(string)
    def flush(self):
        pass
""" => JuliaTextStdout
sys.stdout = JuliaTextStdout(print)

# Define a function to get the source of a cell by tag
function get_cell_by_tag(tag_name)
    notebook = JSON.parsefile("kerneltuner.ipynb")
    cell_idx = findfirst(notebook["cells"]) do cell
        tags = get(get(cell, "metadata", Dict()), "tags", [])
        return tag_name in tags
    end
    if isnothing(cell_idx)
        error("No cell found with tag: $tag_name")
    end
    source = notebook["cells"][cell_idx]["source"]
    return join(source)
end

# The plotting helpers (`plot_tuning_heatmap`, `with_live_tuning_plot`, `plot_time_energy`, `pareto_front`, ...)
# are part of KernelTuner.jl, and become available because Plots is loaded above.
