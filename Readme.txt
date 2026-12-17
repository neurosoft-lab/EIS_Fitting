EIS FITTING

EIS Fitting analyses geometry-resolved electrochemical impedance spectra for
DCH, ap-DCH, and ICH. Four geometry series are supported: hydrogel–Au overlap
length, hydrogel length, normalized hydrogel interconnect area, and exposed
tip width. A material–geometry fit uses a frequency-wise complex mean of three scans per channel
for eight channels on each of four independent devices. Material parameters are shared within
a fit and series resistance is device-specific.

GETTING STARTED

Use Windows with Python 3.11 or newer and Tkinter. Install the dependencies
with the Python environment you intend to use:

    python -m pip install -r 03_Bin/requirements.txt

03_Bin/requirements.lock.txt lists the dependency versions used to verify
the release. Set EIS_PYTHON to a Python executable if the launcher detects
a different environment. A local environment at 03_Bin/.venv also works.

Start the standard desktop application with Launch.bat. The desktop opens
without measurements. Select a study and material, preview the measured
spectra, and run a single fit or the selected rows of a batch. The standard
workflow fits Overlap first, then uses the same-material Overlap reference
in the fixed-then-bounded workflow for the other geometry series.

Place the three technical scans for each channel under:

    01_Data/<study>/<material>/Device1/Rawdata_txt/ch1-{1,2,3}.txt

Repeat for devices 1–4 and channels 1–8. Study folders are 1_Overlap,
2_Length, 3_Normalized interconnect area, and 4_Width. Material folders are
DCH, ap-DCH, and ICH. Each spectrum starts with frequency (Hz), real
impedance (ohm), and negative imaginary impedance (ohm). Additional
columns and a header are permitted. Frequencies must be positive and
unique. Check the geometry definitions before fitting a new design.

OPTIONAL COMMAND-LINE USE

    Launch.bat single --study Overlap --material DCH --workers 4
    Launch.bat batch --help
    Launch.bat resume --help
    Launch.bat v2
    Launch.bat v2 batch --help
    Launch.bat replay --help

Launch.bat v2 opens the optional desktop re-fitting mode. In this mode,
Constraints and search lets you adjust starts, transport constraints,
selection criteria, and the optional held-out channel. It is intended
for generating and evaluating new candidates. It does not select or
modify the published fits. See 03_Bin/README.md for workflow details.

PAPER RESULTS

02_Result contains the selected paper fit values and settings. These are
fixed reference tables and are not used as a runtime output directory.
To evaluate the published parameters on their archived frequency grids
without supplying measured impedance or running an optimizer:

    Launch.bat replay --output Paper_predictions

Use a fresh output location. To compute fit errors as well, supply the
matching measured spectra with --data-root. A fit on a new dataset is
not a replay of the published results. See 02_Result/README.md for table
definitions and the distinction between replay and re-optimization.

New standard and v2 fits write to separate locations under 03_Bin/Results.
Standard Overlap reference bundles are generated under 02_Reference.
Input spectra under 01_Data and paper tables under 02_Result are not
overwritten by either fitting workflow. The distribution includes no
measured impedance records or Python environment.

