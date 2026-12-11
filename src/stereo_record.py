"""Provenance and verification records carried with a saved stereo calibration."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fixed_stereo import decode_stereo_calibration
from monocular import GRID
from stereo_samples import ARCHIVE_ROOT, load_sample_session


LAST_CALIBRATION = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local') / (
    'VisionWorkbench/stereo-calibration.txt')


def startup_calibration():
    try:
        last = Path(LAST_CALIBRATION.read_text(encoding='utf-8').strip())
    except (OSError, UnicodeError):
        return None
    return last if last.is_absolute() else None


def remember_calibration(filename):
    LAST_CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LAST_CALIBRATION.parent) as temporary:
        record = Path(temporary) / LAST_CALIBRATION.name
        record.write_text(str(Path(filename).resolve()), encoding='utf-8')
        record.replace(LAST_CALIBRATION)


def dataset_source(archive, pairs):
    if archive is None or not pairs:
        return None
    digest = sha256()
    for pair in pairs:
        for corners in pair:
            digest.update(np.asarray(corners, dtype='<f4').tobytes())
    return {'dataset': archive.name, 'pairs': len(pairs), 'sha256': digest.hexdigest()}


def positive_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None


def read_stereo_record(filename, devices):
    path = Path(filename)
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    rig = decode_stereo_calibration(data, devices)
    report = data.get('report', {})
    if not isinstance(report, dict):
        report = {}
    source = report.get('source')
    archive = None
    pairs = None
    if isinstance(source, dict):
        name = source.get('dataset')
        count = source.get('pairs')
        digest = source.get('sha256')
        if (isinstance(name, str) and name and name == Path(name).name and name not in ('.', '..')
                and type(count) is int and count > 1 and isinstance(digest, str) and len(digest) == 64):
            for candidate in (path.parent / 'stereo-samples' / name, ARCHIVE_ROOT / name):
                try:
                    samples, _ = load_sample_session(candidate, devices)
                except (OSError, ValueError):
                    continue
                if dataset_source(candidate, samples) == source:
                    archive, pairs = candidate, samples
                    break
        else:
            source = None
    else:
        source = None
    record = None
    if report.get('acceptance_corners') is not None:
        try:
            corners = tuple(np.asarray(item, dtype=np.float32) for item in report['acceptance_corners'])
            if len(corners) == 2 and all(item.shape == (GRID[0] * GRID[1], 1, 2)
                                         and np.isfinite(item).all() for item in corners):
                record = (None, corners)
        except (ValueError, TypeError, OverflowError):
            pass
    measurements = []
    raw_measurements = report.get('depth_measurements_mm', [])
    if isinstance(raw_measurements, list):
        for entry in raw_measurements:
            if isinstance(entry, list) and len(entry) == 2:
                ref, value = (positive_number(number) for number in entry)
                if ref is not None and value is not None:
                    measurements.append((ref, value))
    return (rig, source, archive, pairs, positive_number(report.get('measured_baseline_mm')), record,
            positive_number(report.get('depth_tolerance_mm')), measurements)


def preferred_order(path, cameras):
    if path is None:
        return None
    try:
        devices = tuple(json.loads(path.read_text(encoding='utf-8-sig'))['devices'])
        return devices if len(devices) == 2 and set(devices) == set(cameras) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
