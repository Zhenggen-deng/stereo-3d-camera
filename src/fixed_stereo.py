"""Calibrate a fixed pair of USB cameras and reconstruct a static scene."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from stereo_match import stereo_match
import monocular


SIZE = (1280, 720)
SQUARE_MM = 20.0
ACCEPTANCE_RMS_PX = 1.0
ACCEPTANCE_P95_PX = 2.0


def chessboard_pair(frames):
    left, right = (monocular.find_corners(frame) for frame in frames)
    # For nearly parallel cameras compare the two board axes in image space.
    def axes(corners):
        grid = corners.reshape(monocular.GRID[1], monocular.GRID[0], 2)
        directions = np.array([grid[0,-1] - grid[0,0], grid[-1,0] - grid[0,0]])
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)
    if np.sum(axes(left) * axes(right)) < 0:
        right = right[::-1].copy()
    return left, right


@dataclass
class StereoRig:
    matrices: tuple
    distortions: tuple
    rotation: np.ndarray
    translation: np.ndarray
    rms: float
    lens_rms: tuple
    maps: tuple
    rectifications: tuple
    projections: tuple
    q: np.ndarray
    sign: int
    vertical_error: float

    @property
    def baseline(self):
        return float(np.linalg.norm(self.translation))


def fit_intrinsics(pairs, old_left=None, square_mm=SQUARE_MM, *, right_model=None):
    left, right = zip(*pairs)
    return (old_left or monocular.calibrate(left[:-1], SIZE, square_mm),
            right_model or monocular.calibrate(right[:-1], SIZE, square_mm))


def fit_relative_pose(pairs, models, square_mm=SQUARE_MM):
    left, right = zip(*pairs[:-1])
    matrices = tuple(model.matrix.copy() for model in models)
    distortions = tuple(model.distortion.copy() for model in models)
    points = [monocular.board_points(square_mm)] * len(left)
    # Keep one complete pose out of the relative-pose fit for a rectification check.
    error, _, _, _, _, rotation, translation, _, _ = cv2.stereoCalibrate(
        points, list(left), list(right), matrices[0], distortions[0],
        matrices[1], distortions[1], SIZE, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-6))
    return matrices, distortions, rotation, translation, float(error)


def calibrate_rig(pairs, old_left=None, square_mm=SQUARE_MM, *, right_model=None):
    models = fit_intrinsics(pairs, old_left, square_mm, right_model=right_model)
    matrices, distortions, rotation, translation, error = fit_relative_pose(pairs, models, square_mm)
    return build_rig(matrices, distortions, rotation, translation, error,
                     tuple(model.rms_px for model in models), test_pair=pairs[-1])


def build_rig(matrices, distortions, rotation, translation, error, lens_rms,
              *, test_pair=None, vertical_error=None):
    shapes = (rotation.shape == (3, 3) and translation.size == 3
              and all(k.shape == (3, 3) for k in matrices)
              and all(d.size == 5 for d in distortions))
    if (not shapes or not np.isfinite([error, *lens_rms]).all()
            or not np.isfinite(translation).all() or np.linalg.norm(translation) < 5
            or not np.isfinite(rotation).all()
            or not all(np.isfinite(x).all() for x in (*matrices, *distortions))):
        raise ValueError('双目标定无效。请检查棋盘格尺寸、左右对应和相机间距。')
    rl, rr, pl, pr, q, _, _ = cv2.stereoRectify(
        matrices[0], distortions[0], matrices[1], distortions[1], SIZE, rotation, translation,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    if abs(pr[0, 3]) <= abs(pr[1, 3]):
        raise ValueError('请将两台相机左右并排固定，然后重新采样。')
    maps = tuple(cv2.initUndistortRectifyMap(k, d, r, p, SIZE, cv2.CV_32FC1)
                 for k, d, r, p in zip(matrices, distortions, (rl, rr), (pl, pr)))
    if test_pair is not None:
        vertical_error, _ = vertical_alignment(test_pair, matrices, distortions, (rl, rr), (pl, pr))
    if vertical_error is None or not np.isfinite(vertical_error):
        raise ValueError('双目校正验证值无效。')
    sign = 1 if pr[0, 3] < 0 else -1
    return StereoRig(matrices, distortions, rotation, translation, float(error),
                     tuple(lens_rms), maps, (rl, rr), (pl, pr), q, sign, vertical_error)


def rectified_corners(pair, matrices, distortions, rectifications, projections):
    return tuple(cv2.undistortPoints(c, k, d, R=r, P=p)
                 for c, k, d, r, p in zip(pair, matrices, distortions, rectifications, projections))


def vertical_alignment(pair, matrices, distortions, rectifications, projections):
    return vertical_metrics(rectified_corners(pair, matrices, distortions, rectifications, projections))


def vertical_metrics(corrected):
    errors = np.abs(corrected[0][:, 0, 1] - corrected[1][:, 0, 1])
    if not np.isfinite(errors).all():
        raise ValueError('校正后的棋盘角点无效，请重新拍摄。')
    return float(np.sqrt(np.mean(errors ** 2))), float(np.percentile(errors, 95))


def visible_rectified_corners(corrected):
    inside = [np.all((side[:, 0] >= 0) & (side[:, 0] < SIZE), axis=1) for side in corrected]
    return int(np.count_nonzero(inside[0] & inside[1]))


def assess_rectification(rig, pair):
    config = (rig.matrices, rig.distortions, rig.rectifications, rig.projections)
    corrected = rectified_corners(pair, *config)
    rms, p95 = vertical_metrics(corrected)
    visible = visible_rectified_corners(corrected)
    passed = rms <= ACCEPTANCE_RMS_PX and p95 <= ACCEPTANCE_P95_PX and visible == len(pair[0])
    return corrected, rms, p95, visible, passed


def check_calibration_pair(rig, frames, prior_pairs):
    pair = chessboard_pair(frames)
    if any(all(monocular.similar_view(corners, [previous], SIZE)
               for corners, previous in zip(pair, used)) for used in prior_pairs):
        raise ValueError('棋盘姿态与已有样本太接近。请换一个位置或倾角，停稳后再验收。')
    _, rms, p95, visible, passed = assess_rectification(rig, pair)
    return pair, (rms, p95, passed), visible


def check_calibration(rig, frames, prior_pairs):
    return check_calibration_pair(rig, frames, prior_pairs)[1]


def baseline_from_pair(rig, pair):
    """Estimate the baseline from two independent poses of the same board."""
    points = monocular.board_points(SQUARE_MM)
    poses = []
    errors = []
    for corners, matrix, distortion in zip(pair, rig.matrices, rig.distortions):
        solved, rvec, translation = cv2.solvePnP(points, corners, matrix, distortion,
                                                 flags=cv2.SOLVEPNP_ITERATIVE)
        if not solved:
            raise ValueError('无法估算棋盘姿态。请把棋盘放近一点，稍微倾斜后停稳。')
        rotation, _ = cv2.Rodrigues(rvec)
        depths = points @ rotation[2] + translation[2, 0]
        if not np.isfinite(depths).all() or np.any(depths <= 0):
            raise ValueError('棋盘姿态无效。请调整棋盘位置后再拍。')
        poses.append((rotation, translation))
        errors.append(monocular.reprojection_error(points, corners, rvec, translation, matrix, distortion))
    (left_rotation, left_translation), (right_rotation, right_translation) = poses
    relative_rotation = right_rotation @ left_rotation.T
    relative_translation = right_translation - relative_rotation @ left_translation
    return float(np.linalg.norm(relative_translation)), *errors


def diagnose_baseline(rig, frames):
    return baseline_from_pair(rig, chessboard_pair(frames))


def save_stereo_calibration(filename, rig, device_ids, *, report=None):
    record = {
        'format': 'fixed-stereo-v1',
        'image_size': SIZE,
        'square_mm': SQUARE_MM,
        'devices': device_ids,
        'camera_matrices': [value.tolist() for value in rig.matrices],
        'distortions': [value.tolist() for value in rig.distortions],
        'rotation_right_from_left': rig.rotation.tolist(),
        'translation_mm': rig.translation.tolist(),
        'stereo_rms_px': rig.rms,
        'lens_rms_px': rig.lens_rms,
        'held_out_vertical_rms_px': rig.vertical_error,
    }
    if report is not None:
        record['report'] = report
    Path(filename).write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')


def load_stereo_calibration(filename, device_ids):
    return decode_stereo_calibration(json.loads(Path(filename).read_text(encoding='utf-8-sig')), device_ids)


def decode_stereo_calibration(data, device_ids):
    try:
        if (data['format'] != 'fixed-stereo-v1' or tuple(data['image_size']) != SIZE
                or float(data['square_mm']) != SQUARE_MM or tuple(data['devices']) != device_ids):
            raise ValueError('请选择当前这对相机对应的配置，并保持两台相机的相对位置和镜头设置。')
        matrices = tuple(np.array(x, dtype=float) for x in data['camera_matrices'])
        distortions = tuple(np.array(x, dtype=float) for x in data['distortions'])
        lens = tuple(float(x) for x in data['lens_rms_px'])
        if len(matrices) != 2 or len(distortions) != 2 or len(lens) != 2:
            raise ValueError('配置中缺少两台相机的参数。')
        return build_rig(matrices, distortions, np.array(data['rotation_right_from_left'], dtype=float),
                         np.array(data['translation_mm'], dtype=float), float(data['stereo_rms_px']),
                         lens, vertical_error=float(data['held_out_vertical_rms_px']))
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError('文件缺少有效的双目标定参数。') from error


@dataclass
class Scene:
    color: np.ndarray
    right: np.ndarray
    depth: np.ndarray
    xyz: np.ndarray
    valid: np.ndarray
    search_near_mm: float


def reconstruct(rig, frames, depth_range=(300., 3000.), *, allow_sparse=False):
    near, far = depth_range
    if not np.isfinite(depth_range).all() or not 0 < near < far:
        raise ValueError('测深范围应为两个有效的毫米数，远端必须大于近端。')
    focal_baseline = abs(float(rig.q[2, 3] / rig.q[3, 2]))
    # CALIB_ZERO_DISPARITY aligns the principal points, so |d| = fB / Z.
    low = max(0, int(np.floor(focal_baseline / far)) - 1)
    capacity = (SIZE[0] - low - 8) // 16 * 16
    if capacity < 16:
        raise ValueError('这段距离对应的视差超出画面宽度。请增大远端距离，或减小相机间距后重新标定。')
    high = min(SIZE[0] - 8, int(np.ceil(focal_baseline / near)) + 1)
    count = min(512, capacity, max(16, (high - low + 16) // 16 * 16))
    search_near = max(near, focal_baseline / (low + count - 1))
    if search_near >= far:
        raise ValueError('当前设置没有可搜索的深度范围。请增大远端距离。')
    minimum = low if rig.sign == 1 else 1 - low - count
    images = tuple(cv2.remap(frame, *mapping, cv2.INTER_LINEAR)
                   for frame, mapping in zip(frames, rig.maps))
    left, right = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in images)
    right_minimum = 1 - minimum - count
    d = stereo_match(left, right, minimum, count)
    reverse = stereo_match(right, left, right_minimum, count)
    rows, columns = np.ogrid[:SIZE[1], :SIZE[0]]
    target = np.rint(columns - d).astype(np.int32)
    linked = target.clip(0, SIZE[0] - 1)
    opposite = reverse[rows, linked]
    input_ok = [(x >= 0) & (x < SIZE[0]-1) & (y >= 0) & (y < SIZE[1]-1) for x, y in rig.maps]
    xyz = cv2.reprojectImageTo3D(d, rig.q)
    z = xyz[:,:,2]
    valid = ((target >= 0) & (target < SIZE[0]) & input_ok[0] & input_ok[1][rows, linked]
             & (d > minimum - 1) & (opposite > right_minimum - 1)
             & (d * rig.sign > .5) & (np.abs(d + opposite) <= 1.5)
             & np.isfinite(xyz).all(axis=2) & (z >= near) & (z <= far))
    if not allow_sparse and np.count_nonzero(valid) < 100:
        raise ValueError(f'{search_near:.0f}–{far:g} mm 内的有效匹配不足。请看上方纵向校正误差，再用共同视野内的有纹理静物复测。')
    return Scene(images[0], images[1], np.where(valid,z,np.nan), xyz, valid, search_near)
