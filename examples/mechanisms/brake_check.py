"""Check the fully coupled stop against matched control runs."""

import json
import sys
from pathlib import Path

import numpy as np


def measure(folder):
    cases = {
        key: np.load(folder / (key + ".npz"))
        for key in ["brake", "coast", "cut", "slick"]
    }
    base = cases["brake"]
    for d in cases.values():
        for key in ["body_q", "body_qd", "particle_q", "particle_qd"]:
            np.testing.assert_array_equal(d["start_" + key], base["start_" + key])
        for key in ["nodes", "poses", "history", "vel", "loads"]:
            assert np.isfinite(d[key]).all()
        pos = d["nodes"][:, d["tet"]]
        volumes = np.linalg.det(pos[:, :, 1:] - pos[:, :, :1])
        assert volumes.min() > 0.0
        assert np.max(abs(d["history"][:, 1] - 48 / 18 * d["history"][:, 0])) < 0.025
    p = base["poses"]
    rpm = {k: d["vel"][:, 1, 4] * 30 / np.pi for k, d in cases.items()}
    w = rpm["brake"]
    loads = base["loads"]
    gap = np.min(abs(base["nodes"][:, :, 1]), axis=1) - 0.0125
    yoke = (p[:, 3, :3] - p[0, 3, :3]) @ base["radial"]
    tip = np.rad2deg(2 * np.arctan2(p[:, 2, 4], p[:, 2, 6]))
    # Include the brief elastic recoil before declaring a sustained stop.
    stop = 1 + np.flatnonzero(abs(w) >= 0.1)[-1]
    assert 96 < stop < 170
    assert np.max(abs(w[stop:])) < 0.1
    contact = np.where(loads[:, 4:6].min(axis=1) > 0.05)[0]
    assert contact[0] > 96 and contact[-1] < 204
    assert np.all(gap[:96] > 0.0025) and gap[-1] > 0.0025
    assert np.max(abs(yoke[:96])) < 0.00015
    assert np.max(loads[:96, 2]) < 0.1
    assert (
        np.max(abs(cases["cut"]["loads"][:, 4:])) < 0.01
        and np.max(cases["cut"]["poses"][:, 2, 4]) > 0.12
    )
    assert np.max(abs(cases["coast"]["loads"][:, 4:])) < 0.01
    assert np.max(abs(cases["slick"]["loads"][:, 6])) == 0
    assert np.min(cases["slick"]["loads"][120:180, 4:6]) > 3
    for m in ["cut", "slick"]:
        assert np.max(abs(rpm[m] - rpm["coast"])) < 1.5
    info = {
        "start_rpm": w[96],
        "stop_s": (stop - 96) / 60,
        "contact_s": (contact[0] - 96) / 60,
        "peak_lever_deg": tip.max(),
        "peak_cable_end_n": loads[:, 3].max(),
        "peak_yoke_mm": yoke.max() * 1000,
        "peak_normal_n": [loads[:, 4].max(), loads[:, 5].max()],
        "peak_friction_nm": loads[:, 6].max(),
        "released_gap_mm": gap[-1] * 1000,
        "max_contact_penetration_mm": -gap.min() * 1000,
        "max_chain_pitch_error_mm": np.max(
            abs(base["history"][:, 1] * 18 - base["history"][:, 0] * 48)
        )
        * 0.0127
        * 1000
        / (2 * np.pi),
        "rpm_at_stop": {k: v[stop] for k, v in rpm.items()},
    }
    report = json.dumps(info, default=float, indent=2)
    print(report)
    (folder / "checks.json").write_text(report + "\n")
    np.savetxt(
        folder / "brake.csv",
        np.column_stack(
            [np.arange(len(w)) / 60, tip, yoke * 1000, loads[:, 3:], *rpm.values()]
        ),
        delimiter=",",
        fmt="%.6f",
        header="seconds,lever_deg,yoke_mm,cable_N,pad_A_N,pad_B_N,brake_Nm,rpm,coast_rpm,cut_rpm,slick_rpm",
        comments="",
    )


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
