#!/usr/bin/env python3

import argparse
from pathlib import Path
from datetime import datetime
from math import radians, sin, cos, sqrt, atan2


def parse_timestamp(filename: str) -> datetime:
    """
    Parse timestamps from image names of the form:
    YYYYmmddTHHMMSS.fffZ.png
    """
    stem = Path(filename).stem  # Remove .png
    return datetime.strptime(stem, "%Y%m%dT%H%M%S.%fZ")


def haversine(lat1, lon1, lat2, lon2):
    """
    Compute great-circle distance between two GPS coordinates.

    Returns:
        Distance in metres.
    """
    R = 6371000.0  # Earth radius (m)

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    )
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c


def compute_statistics(nav_file: Path, fps: float):
    names = []
    lats = []
    lons = []
    alts = []

    with open(nav_file, "r") as f:
        header = next(f)

        for line in f:
            if not line.strip():
                continue

            name, lat, lon, alt = line.split()

            names.append(name)
            lats.append(float(lat))
            lons.append(float(lon))
            alts.append(float(alt))

    if len(names) < 2:
        raise ValueError("Navigation file must contain at least two entries.")

    # ------------------------------------------------------------------
    # Duration from timestamps
    # ------------------------------------------------------------------
    timestamps = [parse_timestamp(name) for name in names]

    timestamp_diffs = []
    for i in range(1, len(timestamps)):
        diff = (timestamps[i] - timestamps[i - 1]).total_seconds()

        # Keep only plausible frame intervals.
        # Images are extracted every 3 seconds, so allow some tolerance.
        if 0 < diff < 60:
            timestamp_diffs.append(diff)

    if len(timestamp_diffs) == 0:
        # Fallback using fps if timestamps are unusable
        duration_seconds = (len(names) - 1) / fps
    else:
        duration_seconds = sum(timestamp_diffs)

    # ------------------------------------------------------------------
    # Distance travelled
    # ------------------------------------------------------------------
    distance_m = 0.0
    for i in range(1, len(names)):
        distance_m += haversine(
            lats[i - 1],
            lons[i - 1],
            lats[i],
            lons[i],
        )

    distance_km = distance_m / 1000.0

    # ------------------------------------------------------------------
    # Average depth
    # Navigation altitude is negative underwater.
    # Depth is therefore the positive value.
    # ------------------------------------------------------------------
    average_depth = -sum(alts) / len(alts)

    print(f"Sequence            : {nav_file.stem}")
    print(f"Frames              : {len(names)}")
    print(f"Frame rate          : {fps:.1f} fps")
    duration_minutes = int(duration_seconds // 60)
    hours = duration_minutes // 60
    minutes = duration_minutes % 60
    print(f"Duration            : {hours:02d}:{minutes:02d} (hh:mm, {duration_seconds:.1f} s)")
    print(f"Distance travelled  : {distance_km:.3f} km")
    print(f"Average depth       : {average_depth:.2f} m")


def main():
    parser = argparse.ArgumentParser(
        description="Compute duration, distance and average depth from a navigation.txt file."
    )

    parser.add_argument(
        "navigation",
        type=Path,
        help="Path to navigation.txt",
    )

    parser.add_argument(
        "--fps",
        type=float,
        required=True,
        help="Frame rate (e.g. 25 or 30). Used if timestamps are unavailable.",
    )

    args = parser.parse_args()

    compute_statistics(args.navigation, args.fps)


if __name__ == "__main__":
    main()
    

# EXAMPLE USAGE:
# python sequence_stats.py navigation.txt --fps 25

# EXAMPLE OUTPUT:
# Sequence            : navigation
# Frames              : 18743
# Frame rate          : 25.0 fps
# Duration            : 00:37 (HH:MM)
# Distance travelled  : 6.421 km
# Average depth       : 1694.82 m
