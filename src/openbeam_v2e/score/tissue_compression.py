# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Score whole-specimen force predictions against the registered porcine spinal cord curves."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import mean, median
from zipfile import BadZipFile, ZipFile

import numpy as np

from openbeam_v2e.schema import jsonio

ARCHIVE_SHA256 = "077b76e0deb05a03f2f32de73e228194a0b09f3cb36d374d3ecfdea0f6d4b19a"
STRAINS = tuple(i/100 for i in range(1, 15))
DONOR_COUNTS = (9, 6, 6, 8, 10, 10, 9)


def _check(test, message):
    if not test:
        raise ValueError(message)


def _geometry(data):
    # The pinned publisher files contain a flat YAML mapping with SI-valued scalar fields.
    fields = {}
    for line in data.decode("utf-8-sig").splitlines():
        if line.strip():
            name, colon, value = line.partition(":")
            name = name.strip()
            _check(colon and name not in fields, "invalid or repeated geometry field")
            fields[name] = value.strip()
    _check(fields.get("type") == "Cylinder" and float(fields.get("grid_scale", 0)) == 1,
           "expected cylindrical specimen in metres")
    height, radius = (float(fields.get(field, 0)) for field in ("height", "radius"))
    _check(all(math.isfinite(x) and x > 0 for x in (height, radius)), "invalid specimen height or radius")
    return height, radius


def _measured_curve(data, height):
    table = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    _check(len(table) == 101 and table[0] == ["time", "displacement", "force"]
           and all(len(row) == 3 for row in table[1:]), "expected 100 time, displacement, force rows")
    rows = np.asarray(table[1:], dtype=float)
    _check(np.isfinite(rows).all() and (np.diff(rows[:, 0]) > 0).all(), "invalid rheometer acquisition order or values")
    strain = (rows[0, 1] - rows[:, 1])/height
    force = rows[0, 2] - rows[:, 2]
    _check(np.isfinite(strain).all() and np.isfinite(force).all() and (np.diff(strain) > 0).all(),
           "tared compression strain must increase strictly")
    _check(strain[0] <= STRAINS[0] and strain[-1] >= STRAINS[-1], "measured strain does not cover 1% through 14%")
    return np.interp(STRAINS, strain, force).tolist()


def _reference(archive_path):
    with Path(archive_path).open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            hasher.update(block)
        _check(hasher.hexdigest() == ARCHIVE_SHA256, "rheometer.zip SHA-256 differs from the registered Zenodo archive")
        stream.seek(0)
        cases = {}
        try:
            with ZipFile(stream) as z:
                names = z.namelist()
                _check(len(names) == len(set(names)) and z.testzip() is None, "rheometer.zip has duplicate members or bad CRC")
                for donor, count in enumerate(DONOR_COUNTS, 1):
                    for specimen in range(1, count+1):
                        name = f"PSC{donor:02}{specimen:02}"
                        folder = f"Rheometer data/Spinal cord {donor}/PSC{donor:02}_RHE/{name}"
                        geom = z.getinfo(folder+"/geometry.yaml")
                        curve = z.getinfo(folder+"/mean_neg.csv")
                        height, radius = _geometry(z.read(geom))
                        cases[name] = {"donor": donor, "height_m": height, "radius_m": radius,
                                       "observed_force_n": _measured_curve(z.read(curve), height),
                                       "geometry_crc32": f"{geom.CRC:08x}", "force_crc32": f"{curve.CRC:08x}"}
        except (BadZipFile, KeyError) as exc:
            raise ValueError("invalid or missing rheometer.zip members") from exc
    return cases


def _numbers(value, label):
    _check(isinstance(value, list) and len(value) == len(STRAINS)
           and all(type(x) in (int, float) and math.isfinite(x) for x in value),
           f"{label} must contain 14 finite real numbers")
    return value


def _controls(cases):
    calibration = [row for row in cases.values() if row["donor"] == 1]
    stresses = [[force/(math.pi*r["radius_m"]**2) for force in r["observed_force_n"]] for r in calibration]
    sum_square_strain = sum(s*s for s in STRAINS)
    moduli = [sum(s*y for s,y in zip(STRAINS, curve))/sum_square_strain for curve in stresses]
    return median(moduli), [median(column) for column in zip(*stresses)]


def _metrics(values, measured):
    delta = [1000*(p-o) for p,o in zip(values, measured)]
    rmse = math.hypot(*delta)/math.sqrt(len(delta))
    _check(math.isfinite(rmse) and math.isfinite(delta[-1]), "force error exceeds finite reporting range")
    return {"force_n": values, "rmse_mn": rmse, "peak_strain_bias_mn": delta[-1]}


def _summary(test, method):
    by_donor = {}
    for donor in range(2,8):
        expected = [r[method] for r in test if r["donor"] == donor]
        values = [r["rmse_mn"] for r in expected if r is not None]
        by_donor[str(donor)] = median(values) if len(values) == len(expected) else None
    scored = [r[method] for r in test if r[method] is not None]
    full = len(scored) == len(test)
    bias = [r["peak_strain_bias_mn"] for r in scored]
    return {"expected":len(test), "scored":len(scored), "complete":full,
            "donor_median_rmse_mn":by_donor,
            "median_specimen_rmse_mn":median(r["rmse_mn"] for r in scored) if full else None,
            "mean_donor_median_rmse_mn":mean(by_donor.values()) if full else None,
            "median_donor_median_rmse_mn":median(by_donor.values()) if full else None,
            "mean_peak_strain_bias_mn":mean(bias) if full else None,
            "median_peak_strain_bias_mn":median(bias) if full else None}


def _compare(test, left, right):
    counts = dict(lower=0, equal=0, higher=0, unmeasured=0)
    for r in test:
        if r[left] is None or r[right] is None:
            counts["unmeasured"] += 1
        else:
            a, b = r[left]["rmse_mn"], r[right]["rmse_mn"]
            counts["lower" if a < b else "higher" if a > b else "equal"] += 1
    return counts


def score_tissue_compression(receipt_path: Path, archive_path: Path) -> dict:
    raw = Path(receipt_path).read_bytes()
    receipt = jsonio.loads(raw.decode("utf-8"))
    _check(isinstance(receipt, dict) and receipt.get("schema") == "openbeam.tissue-compression/1",
           "expected openbeam.tissue-compression/1")
    _check(isinstance(receipt.get("backend"), str) and receipt["backend"].strip(), "backend must identify the producer")
    _check(type(receipt.get("calibration_donor")) is int and receipt["calibration_donor"] == 1,
           "the registered calibration donor is 1")
    _check(receipt.get("archive_sha256", ARCHIVE_SHA256) == ARCHIVE_SHA256, "receipt declares another reference archive")
    strains = _numbers(receipt.get("strains"), "strains")
    _check(all(abs(a-b) <= 1e-12 for a,b in zip(strains, STRAINS)), "expected engineering strains 0.01 through 0.14")
    reference = _reference(archive_path)
    predictions = receipt.get("cases")
    _check(isinstance(predictions, dict) and predictions.keys() == reference.keys(),
           "cases must identify all 58 registered specimens, including the nine calibration specimens")
    modulus, stress_curve = _controls(reference)
    cases = {}
    for name, row in reference.items():
        submitted = predictions[name]
        _check(isinstance(submitted, dict), f"{name}: expected prediction object or explicit failure")
        reason = None
        if submitted.get("status") == "failed":
            reason = submitted.get("reason")
            _check(isinstance(reason, str) and reason.strip() and "predicted_force_n" not in submitted,
                   f"{name}: failed case requires a reason and no prediction")
            predicted = None
        else:
            predicted = _metrics(_numbers(submitted.get("predicted_force_n"), f"{name} predicted_force_n"),
                                 row["observed_force_n"])
        area = math.pi * row["radius_m"]**2
        cases[name] = {**row,"role":"calibration" if row["donor"] == 1 else "held_out", "failure_reason":reason,
                       "submitted": predicted,
                       "linear": _metrics([modulus*area*s for s in STRAINS], row["observed_force_n"]),
                       "empirical": _metrics([s*area for s in stress_curve], row["observed_force_n"])}
    test = [r for r in cases.values() if r["role"] == "held_out"]
    training = [r for r in cases.values() if r["role"] == "calibration"]
    return {"schema":"v2e.tissue-compression/1","reported_backend":receipt["backend"],
            "receipt_sha256":hashlib.sha256(raw).hexdigest(),"archive_sha256":ARCHIVE_SHA256,
            "dataset_doi":"10.5281/zenodo.17152951","license":"CC BY 4.0","strains":list(STRAINS),
            "calibration":{"donor":1, "specimens":DONOR_COUNTS[0],"linear_modulus_pa":modulus,
                           "median_stress_pa":stress_curve,
                           "submitted_curves":sum(r["submitted"] is not None for r in training)},
            "held_out":{k:_summary(test,k) for k in ("submitted","linear","empirical")},
            "paired_specimen_rmse":{"submitted_vs_linear":_compare(test,"submitted","linear"),
                                    "submitted_vs_empirical":_compare(test,"submitted","empirical"),
                                    "linear_vs_empirical":_compare(test,"linear","empirical")},
            "cases":cases}
