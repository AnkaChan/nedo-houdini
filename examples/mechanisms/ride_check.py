"""Verify the rider, matched controls and the samples used by the video player."""

import json
import sys
from pathlib import Path

import numpy as np

from cable_check import check_sleeves
from drive import CRANK, HUB, LARGE, PHASE_LARGE, PHASE_SMALL, PITCH, SMALL, pins
from ride_timing import (
    HAND_END,
    INSET,
    LAST,
    LENGTH,
    PULL,
    REPLAY,
    SPLIT,
    STILL,
    sample,
)
from road_brake import CLAMP_SIDE, HALF_SPAN, PRELOAD, STIFFNESS


def check_mesh(history):
    """Compare the engaged rollers to the tooth spaces of each rotating gear."""
    points = np.stack([pins(a) for a in history[:, 0]])
    report = {}
    for key, center, r, phase, angle in (
        ("front", CRANK, LARGE, PHASE_LARGE, history[:, 0]),
        ("rear", HUB, SMALL, PHASE_SMALL, history[:, 1]),
    ):
        delta = points - center
        arc = np.arctan2(delta[:, :, 0], delta[:, :, 2]) - phase - angle[:, None]
        wrapped = abs(np.linalg.norm(delta, axis=-1) - r) < 1e-8
        residual = (arc * r + 0.5 * PITCH) % PITCH - 0.5 * PITCH
        error_mm = np.max(abs(residual[wrapped])) * 1000
        assert wrapped.sum(1).min() >= (26 if key == "front" else 8)
        assert error_mm < 0.4
        report[key + "_pitch_error_mm"] = error_mm
    return report


def check(root):
    cases = {
        key: np.load(root / f"{key}.npz")
        for key in ("ride", "coast", "cut", "slick", "unsprung")
    }
    d = cases["ride"]
    w = {}
    for name, c in cases.items():
        for key in ("body_q", "body_qd", "particle_q", "particle_qd"):
            np.testing.assert_array_equal(c["start_" + key], d["start_" + key])
        assert all(np.isfinite(c[k]).all() for k in c.files)
        p = c["nodes"][:, c["tet"]]
        assert np.linalg.det(p[:, :, 1:] - p[:, :, :1]).min() > 0
        assert np.max(abs(c["history"][:, 1] - 48 / 18 * c["history"][:, 0])) < 0.025
        w[name] = c["vel"][:, 1, 4] * 30 / np.pi
    pull = PULL
    stop = int(np.flatnonzero(abs(w["ride"]) >= 0.1)[-1] + 1)
    touch = d["touch"][:, :3].sum(1)
    first = int(np.flatnonzero(touch > 0.05)[0])
    contact = np.flatnonzero(d["loads"][:, 4:6].min(1) > 0.05)
    gap = np.min(abs(d["nodes"][:, :, 1]), axis=1) - 0.0125
    timeline = np.array([sample(i) for i in range(LENGTH)])
    assert np.all(timeline[:STILL] == 0) and np.all(
        timeline[LAST:] == len(w["ride"]) - 1
    )
    np.testing.assert_array_equal(timeline[STILL:REPLAY], np.arange(len(w["ride"]) - 1))
    np.testing.assert_array_equal(
        timeline[REPLAY : LAST + 1], np.arange(timeline[REPLAY], len(w["ride"]))
    )
    assert timeline[INSET] < pull < first < contact[0] < stop < timeline[HAND_END - 24]
    assert timeline[REPLAY] < timeline[SPLIT] < pull
    assert stop < contact[-1] < timeline[-1] < len(w["ride"])
    assert w["ride"][0] == 0 and d["history"][0, 0] == 0
    turns = d["history"][pull] / (2 * np.pi)
    assert turns[0] > 8 and w["ride"][pull] > 100
    assert np.all(d["commands"][: pull - 20, 0] > 0) and np.all(
        d["commands"][pull:, 0] == 0
    )
    assert pull < first < contact[0] < stop < contact[-1] < pull + 141
    assert (
        np.max(touch[:pull]) == 0 and np.min(d["touch"][pull + 32 : pull + 102, :3]) > 1
    )
    assert np.min(d["touch"][:, 3:]) > -0.0004 and np.max(touch[-20:]) == 0
    assert np.max(abs(d["loads"][:pull, 2:])) < 0.1
    assert np.min(gap[:pull]) > 0.0025 and gap[-1] > 0.0025
    assert np.max(abs(cases["coast"]["touch"][:, :3])) == 0
    assert np.max(abs(cases["coast"]["loads"][:, 4:])) < 0.01
    assert np.max(abs(cases["cut"]["loads"][:, 4:])) < 0.01
    assert np.max(cases["cut"]["touch"][:, :3]) > 1
    assert np.min(cases["slick"]["loads"][pull + 32 : pull + 102, 4:6]) > 3
    assert np.max(abs(cases["slick"]["loads"][:, 6])) == 0
    for name in ("slick", "cut"):
        assert np.max(abs(w[name] - w["coast"])) < 1.5
    poses = d["poses"]
    angles = 2 * np.arctan2(poses[:, 4:6, 3:6] @ d["tangent"], poses[:, 4:6, 6])
    closed = angles * np.array([1.0, -1.0])
    clamp = 1000 * (
        (CLAMP_SIDE + HALF_SPAN) * np.sin(angles[:, 0])
        + (poses[:, 4, :3] - poses[0, 4, :3]) @ d["radial"]
    )

    def clearance(case):
        return 1000 * (
            np.abs(case["nodes"][:, :, 1]).reshape(len(gap), 2, 36).min(2) - 0.0125
        )

    assert np.min(closed[stop]) > 0.046
    assert np.max(np.abs(closed[-1])) < 0.005
    assert np.min(clearance(d)[-1]) > 2.5
    assert clearance(cases["unsprung"])[-1, 1] < 0.1
    assert d["loads"][stop, 0] > 1 and np.max(d["loads"][:, 1]) < 0.00015
    point = poses[:, 24, :3]
    direction = d["wire"][18] - d["wire"][19]
    travel = (point - point[0]) @ (direction / np.linalg.norm(direction)) * 1000
    lever = np.rad2deg(2 * np.arctan2(poses[:, 2, 4], poses[:, 2, 6]))
    assert np.max(lever[: round(timeline[HAND_END - 12])]) >= 0.99 * lever.max()
    report = {
        **check_sleeves(d),
        **check_mesh(d["history"]),
        "turns_before_squeeze": {"crank": turns[0], "wheel": turns[1]},
        "start_rpm": w["ride"][pull],
        "time_to_contact_s": (contact[0] - pull) / 60,
        "time_to_stop_s": (stop - pull) / 60,
        "rpm_at_stop": {k: v[stop] for k, v in w.items()},
        "tip_force_N": touch.max(),
        "max_tip_penetration_mm": -d["touch"][:, 3:].min() * 1000,
        "lever_deg": lever.max(),
        "exposed_cable_mm": travel.max(),
        "pinch_bolt_mm": clamp.max(),
        "max_close_deg": np.rad2deg(closed.max(0)).tolist(),
        "spring_Nm_rad": STIFFNESS,
        "spring_Nm_peak": (STIFFNESS * (closed.max(0) + PRELOAD)).tolist(),
        "roller_peak_N": d["loads"][:, 0].max(),
        "final_gap_each_mm": clearance(d)[-1].tolist(),
        "no_spring_gap_each_mm": clearance(cases["unsprung"])[-1].tolist(),
        "released_gap_mm": gap[-1] * 1000,
        "pad_force_N": d["loads"][:, 4:6].sum(1).max(),
        "max_pad_overlap_mm": -gap.min() * 1000,
    }
    text = json.dumps(report, indent=2, default=float)
    print(text)
    (root / "ride-checks.json").write_text(text + "\n")
    np.savetxt(
        root / "ride.csv",
        np.column_stack(
            [
                np.arange(len(touch)) / 60,
                touch,
                lever,
                travel,
                clamp,
                d["loads"][:, 4:6].sum(1),
                *w.values(),
            ]
        ),
        delimiter=",",
        fmt="%.6f",
        comments="",
        header="seconds,hand_N,lever_deg,cable_mm,pinch_bolt_mm,pads_N,ride_rpm,coast_rpm,cut_rpm,slick_rpm,unsprung_rpm",
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
