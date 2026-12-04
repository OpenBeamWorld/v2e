# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Check source-only assignment, preservation of named assets and abstention."""
import copy
from itertools import product

import pytest

from openbeam_v2e.reconstruct.furniture_labels import assign_furniture_labels


def scene():
    region = dict(id="region-1", label="unclassified floor-supported furniture",
                  min_m=[0, 0, 0], max_m=[1, 1, 1])
    observed = dict(label="wardrobe", min_m=[.05, .05, 0], max_m=[1.05, 1.05, 1.05],
                    points_xyz_m=list(product((.2, .8), repeat=3)), view_centers_m=[[0, -2, 1], [.5, -2, 1]])
    return region, observed


def test_one_to_one_agreement_and_named_anchor():
    region, observed = scene()
    anchor = dict(region, id="known-anchor", label="table")
    rows = assign_furniture_labels([region, anchor], [observed])
    assert [(v["region"], v["label"]) for v in rows] == [("region-1", "wardrobe")]
    assert rows[0]["point_fraction"] == 1.
    assert region["label"] == "unclassified floor-supported furniture"
    assert anchor["label"] == "table"


def test_ambiguous_region_or_observation_stays_unassigned():
    region, observed = scene()
    assert assign_furniture_labels([region, dict(region, id="other")], [observed]) == []
    assert assign_furniture_labels([region], [observed, dict(observed, label="cabinet")]) == []


@pytest.mark.parametrize("field,value", [
    ("view_centers_m", [[0, 0, 0], [.1, 0, 0]]),
    ("points_xyz_m", [[.4, .4, .4]] * 10),
    ("points_xyz_m", list(product((2., 3.), repeat=3))),
    ("max_m", [3., 3., 3.]),
])
def test_missing_metric_support_is_rejected(field, value):
    region, observed = scene()
    observed[field] = value
    assert assign_furniture_labels([region], [observed]) == []


def test_duplicate_region_and_invalid_box_rejected():
    region, observed = scene()
    with pytest.raises(ValueError, match="unique"):
        assign_furniture_labels([region, copy.copy(region)], [observed])
    observed["min_m"] = observed["max_m"]
    with pytest.raises(ValueError, match="positive side"):
        assign_furniture_labels([region], [observed])
