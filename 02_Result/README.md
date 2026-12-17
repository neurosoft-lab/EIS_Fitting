# Paper fitting results

- **Fitted_results.csv** contains the selected estimates for the 12 material–geometry fits, including the four device-specific series resistances per fit.
- **Fitting_settings.csv** contains the recorded initial values, effective bounds, and fixed status. `Initial_value_source` identifies the source of the reported initial value. A blank initial value means that the numerical optimizer start was not retained for that selected candidate. The final fitted value is not substituted for a missing initial value.
- [Paper_fit_config.json](../03_Bin/Templates/Paper_fit_config.json) supplies the geometry, frequency grids, solver options and available fit settings for the replay command.

The geometry and parameter definitions are described in the main Methods, Supplementary Methods and Supplementary Table 3. The 12 fits use four independent devices per material and geometry series and one spectrum per channel across eight channels per device. The selected parameter runs and replay against measured data both use the frequency-wise complex mean of three technical scans for each channel. Parameters are effective model estimates. Agreement with impedance spectra does not establish that each fitted parameter is uniquely identified.

From the package root, run `Launch.bat replay --output Paper_predictions` to evaluate the saved parameters on the paper frequency grids. Replay does not optimize the parameters or require measured impedance. If the matching measured spectra are available, `--data-root` enables calculation of the relative complex RMS errors. No measured impedance is bundled here.

For some selected fits, the configuration records the archived reference and selection information. The standard or v2 fitting workflow need not return the same parameter set when run again. These tables remain unchanged when the application performs new fits.

