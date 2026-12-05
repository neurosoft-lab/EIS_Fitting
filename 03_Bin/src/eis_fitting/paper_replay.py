"""Evaluate the published impedance fits without running an optimizer."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .v2 import unified
from .v2.project import read_spectrum

STUDIES = {
    "1_Overlap": ("Overlap",),
    "2_Length": ("Length",),
    "3_Normalized interconnect area": ("Area", "Angle", "Normalized interconnect area", "3_Angle"),
    "4_Width": ("Width",),
}
MATERIALS = {
    "DCH": ("DCH",),
    "ap-DCH": ("Untreated DCH", "DCH (untreated)"),
    "ICH": ("ICH",),
}


def read_config(app):
    """Read the published model and acquisition-grid configuration."""
    app = Path(app).resolve()
    with (app / "03_Bin" / "Templates" / "Paper_fit_config.json").open(encoding="utf-8-sig") as source:
        config = json.load(source)
    if config.get("schema_version") != 1 or config.get("model_id") != unified.MODEL_ID:
        raise ValueError("The paper fits do not match the replay model.")
    return config


def get_groups(config, study=None, material=None):
    """Select the published configurations matching the requested filters."""
    groups = [
        group for group in config["groups"]
        if (study is None or study.casefold() in {
            name.casefold() for name in (group["study"], *STUDIES[group["study"]])
        })
        and (material is None or material.casefold() in {
            name.casefold() for name in (group["material"], *MATERIALS[group["material"]])
        })
    ]
    if not groups:
        raise ValueError("No paper fit matches the requested study and material.")
    return groups


def evaluate_channel(group, dataset, channel, frequencies):
    """Replay a channel using the selected parameters and the device's fitted Rs."""
    if not 1 <= channel <= len(dataset["geometry"]):
        raise ValueError(f"Channel {channel} is not present in {dataset['id']}.")
    impedance, _ = unified.spectrum(
        group["model_material"], group["parameters"], dataset["geometry"][channel - 1],
        frequencies, group["options"], rs=dataset["series_resistance_ohm"],
    )
    return impedance


def acquired_grid(config, dataset, channel):
    """Return the acquired frequency grid for one channel."""
    grid_id = dataset.get("frequency_grid")
    if grid_id is None:
        grid_id = dataset["frequency_grid_by_channel"][channel - 1]
    return np.asarray(config["frequency_grids_hz"][grid_id], dtype=float)


def read_frequencies(path):
    """Read one frequency per row, allowing a header and # comments."""
    out = []
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            line = line.partition("#")[0].strip()
            if not line:
                continue
            try:
                value = float(line)
            except ValueError:
                if not out and re.fullmatch(r"f(?:req(?:uency)?)?(?:[\s_/(\[]+hz[)\]]?)?", line, re.IGNORECASE):
                    continue
                raise ValueError(f"Expected one frequency in Hz at {path}:{number}.") from None
            out.append(value)
    frequencies = np.asarray(out, dtype=float)
    if not len(frequencies) or not np.isfinite(frequencies).all() or (frequencies <= 0).any():
        raise ValueError(f"Expected finite positive frequencies in {path}.")
    if len(np.unique(frequencies)) != len(frequencies):
        raise ValueError(f"Expected distinct frequencies in {path}.")
    return np.sort(frequencies)


def observation_path(data_root, group, dataset, channel):
    """Resolve a replicate using the public directory convention or common aliases."""
    aliases = {
        "3_Normalized interconnect area": ("3_Angle",),
        "ap-DCH": ("DCH (untreated)", "Untreated DCH"),
    }
    filename = f"ch{channel}-{dataset['replicate']}.txt"
    names = (group["study"], *aliases.get(group["study"], ()))
    materials = (group["material"], *aliases.get(group["material"], ()))
    paths = [
        data_root / study / material / dataset["device"] / "Rawdata_txt" / filename
        for study in names for material in materials
    ]
    for file in paths:
        if file.is_file():
            return file
    raise FileNotFoundError(f"Missing source spectrum: {paths[0]}")


def relative_squared_error(prediction, observed):
    """Return the squared relative complex residual at each frequency."""
    return np.square(np.abs((prediction - observed) / observed))


def write_rows(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main(app, argv=None):
    """Replay published curves on a requested or measured frequency grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--study", help="Overlap, Length, Area or Width. Default: all.")
    parser.add_argument("--material", help="DCH, ap-DCH or ICH. Default: all.")
    grids = parser.add_mutually_exclusive_group()
    grids.add_argument("--frequencies", type=Path, help="Text file with one frequency in Hz per row.")
    grids.add_argument("--data-root", type=Path,
                       help="Source-data root with the documented study/material/device folders.")
    args = parser.parse_args(argv)

    app = Path(app).resolve()
    output = args.output.resolve()
    if any(output.is_relative_to(app / folder) for folder in ("01_Data", "02_Result", "02_Reference")):
        parser.error("--output must not be in a data, reference or published results directory.")
    if args.data_root and output.is_relative_to(args.data_root.resolve()):
        parser.error("--output must not be in the source-data directory.")
    if output.exists():
        parser.error("--output must be a new directory.")
    config = read_config(app)
    groups = get_groups(config, args.study, args.material)
    grid = read_frequencies(args.frequencies) if args.frequencies else None

    spectra = []
    device_rows = []
    group_rows = []
    for group in groups:
        device_rms = []
        study, material = group["study"], group["material"]
        for dataset in group["datasets"]:
            residuals = []
            for channel in range(1, len(dataset["geometry"]) + 1):
                frequencies, observed = None, None
                if args.data_root:
                    source = observation_path(args.data_root, group, dataset, channel)
                    frequencies, observed = read_spectrum(source)
                elif grid is not None:
                    frequencies = grid
                else:
                    frequencies = acquired_grid(config, dataset, channel)
                prediction = evaluate_channel(group, dataset, channel, frequencies)
                name = Path(study) / material / dataset["device"] / f"ch{channel}-prediction.csv"
                spectra.append((name, frequencies, prediction))
                if observed is not None:
                    residuals.append(relative_squared_error(prediction, observed))
            if residuals:
                rms = float(100 * np.sqrt(np.mean(np.concatenate(residuals))))
                device_rms.append(rms)
                device_rows.append((study, material, dataset["device"], rms))
        if device_rms:
            group_rows.append((study, material, len(device_rms), float(np.mean(device_rms)),
                               float(np.std(device_rms, ddof=1))))
    output.mkdir(parents=True, exist_ok=False)
    for name, frequencies, values in spectra:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_rows(path, ("Frequency_Hz", "Zfit_Re_Ohm", "Zfit_minusIm_Ohm"),
                   zip(frequencies, values.real, -values.imag))
    if group_rows:
        write_rows(output / "Device_RMS.csv",
                   ("Study", "Material", "Device", "Relative_complex_RMS_percent"), device_rows)
        write_rows(output / "Group_RMS.csv",
                   ("Study", "Material", "Devices", "Mean_device_RMS_percent", "SD_device_RMS_percent"),
                   group_rows)
    print(f"Replayed {len(spectra)} spectra across {len(groups)} fit groups. No fitting performed.")

