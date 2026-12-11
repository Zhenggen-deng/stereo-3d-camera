"""Persist stereo observations and summarize checkerboard coverage."""

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import cv2
import numpy as np

import monocular
from fixed_stereo import SIZE, SQUARE_MM, chessboard_pair

ARCHIVE_ROOT = Path(__file__).resolve().parents[1] / 'output' / 'stereo-samples'
MIN_BOARD_WIDTH = 1 / 3
COVERAGE_TARGETS = (0.20, 0.20, MIN_BOARD_WIDTH, 0.15)
COVERAGE_NAMES = ('左右位置', '上下位置', '棋盘宽度', '倾斜')


def board_metrics(corners):
    grid = corners.reshape(monocular.GRID[1], monocular.GRID[0], 2)
    quad = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths == 0):
        raise ValueError('棋盘角点几何无效。')
    unit_edges = edges / lengths[:, None]
    skew = max(abs(np.sum(unit_edges * np.roll(unit_edges, -1, axis=0), axis=1)))
    perspective = max(abs(lengths[:2] - lengths[2:]) / np.maximum(lengths[:2], lengths[2:]))
    x, y = np.mean(quad, axis=0) / SIZE
    width = float(np.ptp(quad[:, 0])) / SIZE[0]
    return np.array([x, y, width, max(skew, perspective)])


def coverage(pairs):
    if not pairs:
        return np.zeros((2, 4))
    samples = np.array([[board_metrics(corners) for corners in pair] for pair in pairs])
    return np.column_stack((np.ptp(samples[:, :, :2], axis=0), samples[:, :, 2:].max(axis=0)))


def narrow_sides(widths):
    return tuple(side for side, width in zip(('左图', '右图'), widths) if width < MIN_BOARD_WIDTH)


def capture_sample(frames, previous, archive, index, device_ids):
    pair = chessboard_pair(frames)
    if any(all(monocular.similar_view(corners, [prior], SIZE)
               for corners, prior in zip(pair, stored)) for stored in previous):
        raise ValueError('左右角点都与已有样本太接近。请换位置或倾角，停稳再采。')

    if archive is None:
        ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-')
        archive = Path(mkdtemp(prefix=stamp, dir=ARCHIVE_ROOT))
    destination = archive / f'{index:03}'
    # Publish the observation only after both frames and their metadata are written.
    with TemporaryDirectory(prefix='.pending-', dir=archive) as staging:
        stage = Path(staging)
        for side, frame in zip(('left', 'right'), frames):
            ok, encoded = cv2.imencode('.png', frame)
            if not ok:
                raise ValueError(f'无法保存第 {index} 对棋盘图。')
            (stage / f'{side}.png').write_bytes(encoded.tobytes())
        record = {
            'format': 'stereo-sample-v1', 'index': index, 'image_size': SIZE,
            'square_mm': SQUARE_MM, 'devices': device_ids,
            'corners': [corners.tolist() for corners in pair],
        }
        (stage / 'sample.json').write_text(json.dumps(record, allow_nan=False), encoding='utf-8')
        stage.rename(destination)
    return pair, archive


def load_samples(archive, device_ids):
    entries = sorted((p for p in archive.iterdir() if p.is_dir() and p.name.isdecimal()),
                     key=lambda p: int(p.name))
    if not entries:
        raise ValueError('所选文件夹里没有双目采样。请选择包含 001、002 等子文件夹的目录。')
    pairs = []
    for index, entry in enumerate(entries, 1):
        try:
            record = json.loads((entry / 'sample.json').read_text(encoding='utf-8'))
            pair = tuple(np.asarray(c, dtype=np.float32) for c in record['corners'])
            if (record['format'] != 'stereo-sample-v1' or record['index'] != index
                    or entry.name != f'{index:03}' or tuple(record['image_size']) != SIZE
                    or record['square_mm'] != SQUARE_MM or tuple(record['devices']) != device_ids
                    or len(pair) != 2 or not all(c.shape == (np.prod(monocular.GRID), 1, 2)
                                                and np.isfinite(c).all() for c in pair)
                    or not all((entry / f'{side}.png').is_file() for side in ('left', 'right'))):
                raise ValueError
            for corners in pair:
                board_metrics(corners)
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f'第 {index} 对记录不完整，或与当前相机及标定板规格不一致。') from error
        pairs.append(pair)
    return pairs


def load_sample_session(archive, device_ids):
    if not device_ids:
        try:
            first = json.loads((archive / '001' / 'sample.json').read_text(encoding='utf-8'))
            device_ids = tuple(first['devices'])
            if len(device_ids) != 2 or not all(isinstance(device, str) for device in device_ids):
                raise ValueError
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError('所选文件夹不包含可识别的双目采样。') from error
    return load_samples(archive, device_ids), device_ids
