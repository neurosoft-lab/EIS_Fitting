# EIS Fitting model and workflows

See [Readme.txt](../Readme.txt) for installation, input layout and basic use. The [paper results](../02_Result/README.md) are separate from the output of new fitting runs.

## Model

- Measurement path: `Rs + Ztip + Znetwork`.
- Tip interface: `(Rt + semi-infinite Warburg) || CPE`, scaled by the distal end-face area.
- DCH and ap-DCH bulk: distributed PEDOT and ionic rails connected by local ionic–electronic coupling elements.
- DCH and ap-DCH overlap: equipotential Au, PEDOT and ionic rails. The Au contacts PEDOT through a distributed contact resistance. An ionic–electronic coupling element connects PEDOT and the ionic rail.
- ICH bulk: ionic rail only. In the overlap, the equipotential Au is coupled directly to the ionic rail.
- A bulk concentration-polarization term is enabled for ICH and ap-DCH in the length and normalized interconnect area series.

The distributed coupling element is `Zie = [(Rct + Zw)^-1 + jω Cdl]^-1`. The terminal element is `Ztip = {A_tip [(Rt + Zw,t)^-1 + Qt (jω)^nt]}^-1`. Geometry definitions and mesh settings govern the conversion from material parameters to the network.

## Standard fitting

Open `Launch.bat` or use its `single`, `batch` and `resume` commands. The standard batch runs Overlap first. Subsequent series use the same material’s Overlap reference in a fixed-then-bounded workflow. To resume a fit, use matching model code, data, geometry and settings.

## Optional v2 re-fitting

Open `Launch.bat v2` for the v2 desktop. Select `Constraints and search` to choose targeted, hybrid or wide search, set transport constraints and adjust near-best selection. Set the held-out channel to a channel number or disable that check. Held-out comparisons fit the remaining channels and do not use the held-out observations to select parameters. This is a check on geometry generalization within a material and study, not a separate validation cohort.

The v2 workflow can use a same-material Overlap fit as a starting point. A mixed-conduction constraint can require the electronic conductivity to exceed the ionic conductivity. Film-informed starts, soft penalties and series-resistance priors are available. A parameter at an imposed bound is conditional on that bound. ICH has no electronic rail and is evaluated with its ionic pathway. Inspect the resulting fit errors and boundary flags before selecting a candidate.

Use `Launch.bat v2 --help` for command-line options. New v2 runs and settings are stored separately from standard runs. Neither re-fitting workflow changes the archived paper settings.

## Paper replay

`Launch.bat replay --output Paper_predictions` evaluates the published parameters with the corresponding solver and geometry. It uses the archived frequency grids by default. To evaluate another common grid, supply one positive frequency per line with `--frequencies`. To compare with measured impedance, supply a matching text-data tree using `--data-root`. Use `Launch.bat replay --help` for the available filters and output options.

The error for each frequency point is the magnitude of the complex residual divided by the magnitude of the measured impedance. The device RMS pools all eight channels and frequencies, then the study–material summary takes the mean across the four device-level RMS values. Results are expressed as percentages. Replay does not call the optimizer.
