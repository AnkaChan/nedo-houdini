"""Audit four simulation caches and sample transport at common sections."""

import json
import sys
from pathlib import Path

import numpy as np

from spillway import BAFFLES, BANK, BASE, BIN, CYCLE, DECK, FPS, WALL, bed_z, width


def clearance(p):
    """Minimum centre distance to the flume and hopper limits at recorded times."""
    gaps = []
    for frame in p:
        x, y, z = frame.T
        bin_mask = y > BIN
        wid = width(x)
        gaps.extend(
            [
                (x + 1.52).min(),
                (1.74 - x).min(),
                (wid + y).min(),
                np.maximum.reduce([wid - y, z - WALL, y - BIN]).min(),
                np.maximum(BIN - y, 0.785 - abs(x - 0.005)).min(),
                (z - bed_z(x)).min(),
            ]
        )
        if bin_mask.any():
            u, v, w = frame[bin_mask].T
            gaps.extend(
                [(u + 0.78).min(), (0.79 - u).min(), (1.6 - v).min(), (w - DECK).min()]
            )
        basin = frame[(x > 1.1) & (z < -0.12)]
        if len(basin):
            for block in BAFFLES:
                gap = abs(basin - block[:3]) - np.array(block[3:]) * 0.5
                gaps.append(gap.max(1).min())
    return float(min(gaps))


def check_tool(data):
    u, z, theta, slew = data["tool"].T
    angle = float(data["yaw"]) + slew
    ex, ez = data["edge"].T
    gaps = []
    for s in (-float(data["half"]), float(data["half"])):
        for t, h in zip(ex, ez):
            offset = u - BASE + t * np.cos(theta) - h * np.sin(theta)
            x = BASE * 0.8 + offset * np.cos(angle) - s * np.sin(angle)
            y = BASE * 0.6 + offset * np.sin(angle) + s * np.cos(angle)
            tip = z + t * np.sin(theta) + h * np.cos(theta)
            gaps.extend((width(x) - abs(y))[tip < WALL + 0.01])
            gaps.extend(tip - bed_z(x))
    return float(min(gaps))


def basin_motion(start, end):
    selected = (start[:, 0] > 1.13) & (start[:, 2] < -0.11)
    mm = 1000 * np.linalg.norm(end[selected] - start[selected], axis=1)
    return {
        "selected": len(mm),
        "median_mm": float(np.median(mm)),
        "over_cm": int((mm > 10.0).sum()),
    }


def travel_mm(p, fps):
    """Median displacement over the preceding second, truncated at t=0."""
    return np.array(
        [
            1000.0 * np.median(np.linalg.norm(end - p[max(0, i - fps)], axis=1))
            for i, end in enumerate(p)
        ]
    )


def controls(root):
    results = {}
    for mode in ("history", "sliding"):
        data = np.load(root / (mode + ".npz"))
        p = data["pos"]
        n = int(data["count"])
        rate = int(data["fps"])
        assert len(p) == 3 * rate + 1
        assert np.isfinite(p).all() and data["loads"][:, 0].max() == 0.0
        if mode == "history":
            initial = p[0].copy()
        else:
            np.testing.assert_array_equal(initial, p[0])
        distance = 1000 * np.linalg.norm(p[-1, :n] - p[-1 - rate, :n], axis=1)
        results[mode] = {
            "n": n,
            "median_mm": float(np.median(distance)),
            "p90_mm": float(np.quantile(distance, 0.9)),
            "max_mm": float(distance.max()),
        }
    return results


def compression_profile(s, fps, tool, loads):
    # The tracked flanks sit beyond the bucket width. Use the same spatial
    # selection at the start of each pass, before excavation or selection by motion.
    values = []
    for cut in range(3):
        start = round(CYCLE * cut * fps)
        x, y, z = s[start].T
        flank = (abs(x) < 0.40) & (abs(y) > 0.30) & (abs(y) < 0.39) & (z > 0.08)
        end = start + int(np.argmin(tool[start : start + round(1.6 * fps), 1]))
        # Exclude oscillations before the first sampled bucket load.
        contact = start + int(np.flatnonzero(loads[start : end + 1, 0] > 0)[0])
        dz = (s[contact : end + 1, flank, 2] - s[contact, flank, 2]) * 1000
        median = np.median(dz, axis=1)
        lift = median - np.minimum.accumulate(median)
        values.append(
            {
                "selected": int(flank.sum()),
                "contact_s": contact / fps,
                "low_pin_s": end / fps,
                "max_recovery_mm": float(lift.max()),
                "max_depression_mm": float(-median.min()),
                "max_rise_mm": float(median.max()),
            }
        )
    crest = s[: round(0.2 * fps) + 1, :, 2].max(axis=1)
    return {
        "opening_range_mm": float(np.ptp(crest) * 1000),
        "crest_mm": ((crest - crest[0]) * 1000).tolist(),
        "flanks": values,
    }


def audit(root):
    results = {"control": controls(root)}
    traces = {}
    selection = {}
    downstream = {}
    for name in ["wet", "dry", "idle", "two"]:
        data = np.load(root / (name + ".npz"))
        n = int(data["count"])
        fps = int(data["fps"])
        assert FPS == fps
        p = data["pos"]
        h = data["loads"]
        assert np.isfinite(p).all()
        if name == "wet":
            initial = p[0].copy()
            motion = data["tool"]
            assert check_tool(data) > 0.01
        else:
            # Water load and independent settling perturb positions before frame zero.
            assert len(initial) == p.shape[1] or name == "dry"
            assert np.median(np.linalg.norm(initial[:n] - p[0, :n], axis=1)) < 0.012
        settling = data["settlement"]
        assert settling.shape == (10, 3) and np.isclose(settling[-1, 0], 2.5)
        assert np.isfinite(settling).all() and settling[-1, 2] < settling[0, 2] * 0.1
        assert h[: round(0.2 * fps) + 1, 0].max() == 0.0
        opening = np.linalg.norm(p[: round(0.2 * fps) + 1, :n] - p[0, :n], axis=2)
        opening_p95 = float(np.quantile(opening.max(axis=0), 0.95))
        assert opening_p95 < 0.0005
        section = round(2 * CYCLE * fps)
        if name == "idle":
            assert h[:, 0].max() == 0
        elif name == "two":
            np.testing.assert_array_equal(
                motion[: section + 1], data["tool"][: section + 1]
            )
            assert h[section:, 0].max() == 0
        else:
            np.testing.assert_array_equal(motion, data["tool"])
        s, w = p[:, :n], p[:, n:]
        sand_section = (s[:, :, 0] > 1.0) & (s[:, :, 1] <= BANK)
        flow = (w[:, :, 0] > 0.72) & (w[:, :, 1] <= BANK)
        water = flow.sum(1)
        free = data["touched"][n:] == 0
        free_flow = (flow & free).sum(1)
        pool = (w[-1, :, 0] > 1.13) & (w[-1, :, 1] <= BANK) & free
        sand = sand_section.sum(1)
        untouched = data["touched"][:n] == 0
        from_bed = (s[section, :, 0] < 0.72) & (s[section, :, 2] < 0.36) & untouched
        if name in ("wet", "dry"):
            selection[name] = from_bed
            downstream[name] = sand_section
        first = np.flatnonzero(water)
        results[name] = {
            "settlement": settling.tolist(),
            "opening_p95_mm": opening_p95 * 1000,
            "sand": n,
            "water": len(w[0]),
            "frames": len(p),
            "min_center_clearance_mm": round(clearance(p) * 1000, 3),
            "top": float(p[:, :, 2].max()),
            "fluid_reached": int(water[-1]),
            "peak_uncontacted_water": int(free_flow.max()),
            "uncontacted_water_downstream": int(free_flow[-1]),
            "uncontacted_water_in_basin": int(pool.sum()),
            "peak_water": int(water.max()),
            "first_water_s": float(first[0] / fps) if first.size else None,
            "sand_reached": int(sand[-1]),
            "sand_before_third": int(sand[section]),
            "sand_in_bin": [
                int((s[round(fps * t), :, 1] > BIN).sum())
                for t in (CYCLE, 2 * CYCLE, 3 * CYCLE)
            ],
            "untouched_from_bed": int((from_bed & sand_section[-1]).sum()),
            "max_exchange_error_N": float(abs(h[:, 1] + h[:, 2]).max()),
        }
        if name == "wet":
            results[name]["compression"] = compression_profile(s, fps, motion, h)
            results[name]["impact"] = json.loads((root / "impact.json").read_text())
            results[name]["basin_9s"] = basin_motion(s[9 * fps], s[10 * fps])
        # Select basin grains at the start of the final second only.
        pool = (s[-1 - fps, :, 0] > 1.13) & (s[-1 - fps, :, 2] < -0.11)
        shift = 1000 * np.linalg.norm(s[-1] - s[-1 - fps], axis=1)
        results[name]["basin_grains"] = int(pool.sum())
        results[name]["basin_over_cm"] = int((shift[pool] > 10.0).sum())
        results[name]["basin_median_mm"] = (
            float(np.median(shift[pool])) if pool.any() else None
        )
        results[name]["last_second_median_mm"] = float(np.median(shift))
        if name == "idle":
            drift = travel_mm(s, fps)
            reference = np.loadtxt(
                Path(__file__).with_name("breach_reference.csv"),
                delimiter=",",
                skiprows=1,
            )
            np.testing.assert_allclose(reference[:, 0], np.arange(len(drift)) / fps)
            np.savetxt(
                root / "displacement.csv",
                np.column_stack([drift, reference[:, 1]]),
                delimiter=",",
                fmt="%.6f",
                header="history_12mm,previous_18mm",
                comments="",
            )
            results[name]["third_second_mm"] = float(drift[3 * fps])
        traces[name] = sand
        traces[name + "_water"] = water
        print(name, results[name], flush=True)
    matched = selection["wet"] & selection["dry"]
    results["matched"] = {"count": int(matched.sum())}
    for name in ("wet", "dry"):
        traces[name + "_matched"] = downstream[name][:, matched].sum(axis=1)
        results["matched"][name] = int(traces[name + "_matched"][-1])
    print("matched", results["matched"])
    (root / "audit.json").write_text(json.dumps(results, indent=2))
    names = [
        "wet_water",
        "wet",
        "dry",
        "idle",
        "wet_matched",
        "dry_matched",
        "two",
        "two_water",
        "idle_water",
    ]
    np.savetxt(
        root / "traces.csv",
        np.column_stack([traces[k] for k in names]),
        fmt="%d",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    for k in ("wet", "dry", "idle", "two"):
        assert results[k]["min_center_clearance_mm"] > 0, k
        assert results[k]["max_exchange_error_N"] < 0.01, k
    previous = json.loads(Path(__file__).with_name("breach_unsettled.json").read_text())
    assert results["wet"]["compression"]["opening_range_mm"] < 0.5
    for new, old in zip(results["wet"]["impact"], previous["impact"], strict=True):
        assert new["incident_m_s"] == old["incident_m_s"]
        assert new["restitution_median"] < old["restitution_median"]
    assert results["idle"]["peak_water"] == 0
    assert results["idle"]["third_second_mm"] < 1.0
    assert results["idle"]["sand_reached"] == 0
    assert (
        results["control"]["history"]["median_mm"]
        < results["control"]["sliding"]["median_mm"]
    )
    # Compare discharge independently of individual grains of spray.
    # All samples, including splash, remain in the reference traces.
    assert (
        results["wet"]["uncontacted_water_downstream"]
        > results["two"]["peak_uncontacted_water"]
    )
    assert results["wet"]["fluid_reached"] > results["two"]["peak_water"]
    assert results["wet"]["first_water_s"] > 2 * CYCLE
    assert results["matched"]["wet"] > results["matched"]["dry"]
    assert traces["wet_water"][-1] > 100


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
