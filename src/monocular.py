"""Chessboard calibration and independent-frame verification."""

from dataclasses import dataclass
from pathlib import Path
import json
import os
import tempfile

import cv2
import numpy as np


GRID = (9, 6)
VALIDATION_CORNERS = tuple(
    row * GRID[0] + col
    for row in range(GRID[1]) for col in range(GRID[0])
    if row == 2 or (row in (0, 5) and col % 2 == 1)
)
MIN_VIEWS = 10
CALIBRATION_RMS_LIMIT = .50
VIEW_RMS_LIMIT = 1.00
VERIFICATION_RMS_LIMIT = .50


@dataclass
class Calibration:
    image_size: tuple
    square_mm: float
    matrix: np.ndarray
    distortion: np.ndarray
    rms_px: float
    view_errors_px: list
    capture_session: str = ''

    def save(self, path, capture_source, validation_error):
        path = Path(path)
        data = {
            'version': 1,
            'camera_model': 'OpenCV pinhole',
            'image_size': list(self.image_size),
            'inner_corners': list(GRID),
            'square_mm': self.square_mm,
            'capture_source': capture_source,
            'camera_matrix': self.matrix.tolist(),
            'distortion': self.distortion.ravel().tolist(),
            'rms_px': self.rms_px,
            'view_errors_px': self.view_errors_px,
            'verification_rms_px': validation_error,
        }
        if self.capture_session:
            data['capture_session'] = self.capture_session
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                             delete=False) as pending:
                temporary = Path(pending.name)
                json.dump(data, pending, ensure_ascii=False, indent=2, allow_nan=False)
                pending.write('\n')
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def quality_state(result, verification_rms):
    if (len(result.view_errors_px) < MIN_VIEWS or result.rms_px > CALIBRATION_RMS_LIMIT
            or max(result.view_errors_px) > VIEW_RMS_LIMIT):
        return 'calibration_failed'
    if verification_rms is None:
        return 'verification_pending'
    if verification_rms > VERIFICATION_RMS_LIMIT:
        return 'verification_failed'
    return 'passed'


def find_corners(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, GRID)
    if not found:
        raise ValueError('未找到完整的 9×6 内角点。请拍清整块棋盘，四周留白并避开反光。')
    return corners


def load_calibration(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    try:
        if data['version'] != 1 or tuple(data['inner_corners']) != GRID:
            raise ValueError
        image_size = tuple(data['image_size'])
        if len(image_size) != 2 or any(type(n) is not int or n <= 0 for n in image_size):
            raise ValueError
        matrix = np.asarray(data['camera_matrix'], dtype=np.float64)
        distortion = np.asarray(data['distortion'], dtype=np.float64)
        square_mm = float(data['square_mm'])
        rms = float(data['rms_px'])
        errors = [float(x) for x in data['view_errors_px']]
        source = data['capture_source']
        validation = data.get('verification_rms_px')
        validation = None if validation is None else float(validation)
        if (matrix.shape != (3, 3) or distortion.shape != (5,) or not np.isfinite(matrix).all()
                or not np.isfinite(distortion).all() or min(matrix[0, 0], matrix[1, 1]) <= 0
                or not np.allclose(matrix[2], (0, 0, 1)) or not isinstance(source, str)
                or not np.isfinite(square_mm) or square_mm <= 0
                or any(not np.isfinite(x) or x < 0 for x in (rms, *errors))
                or (validation is not None and (not np.isfinite(validation) or validation < 0))):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError('文件不是有效的本软件单目标定结果。') from error
    session = data.get('capture_session', '')
    if not isinstance(session, str):
        session = ''
    return Calibration(image_size, square_mm, matrix, distortion, rms, errors, session), source, validation


def board_points(square_mm):
    points = np.zeros((GRID[0] * GRID[1], 3), np.float32)
    points[:, :2] = np.mgrid[0:GRID[0], 0:GRID[1]].T.reshape(-1, 2) * square_mm
    return points


def similar_view(corners, previous, image_size):
    def distance(other):
        delta = (corners - other) / image_size
        return np.sqrt(np.mean(np.sum(delta ** 2, axis=-1)))

    # The chessboard's corner order can reverse when rotated.
    return any(min(distance(sample), distance(sample[::-1])) < .018 for sample in previous)


def reprojection_error(points, corners, rotation, translation, matrix, distortion):
    projected, _ = cv2.projectPoints(points, rotation, translation, matrix, distortion)
    return float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=-1))))


def calibrate(samples, image_size, square_mm):
    if len(samples) < MIN_VIEWS:
        raise ValueError(f'至少需要 {MIN_VIEWS} 张不同姿态的有效样本。')
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError('格长必须是大于 0 的毫米数。')
    points = board_points(square_mm)
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        [points] * len(samples), list(samples), image_size, None, None)
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all() or not np.isfinite(rms):
        raise ValueError('标定结果无效。请补拍画面边缘、倾斜和不同距离的样本。')
    per_view = [
        reprojection_error(points, corners, rotation, translation, matrix, distortion)
        for corners, rotation, translation in zip(samples, rotations, translations)
    ]
    return Calibration(image_size, square_mm, matrix, distortion, float(rms), per_view)


def verify(frame, result):
    if frame.shape[1::-1] != result.image_size:
        raise ValueError('验证画面的分辨率必须和标定一致。')
    corners = find_corners(frame)
    points = board_points(result.square_mm)
    solved, rotation, translation = cv2.solvePnP(points, corners, result.matrix, result.distortion)
    if not solved:
        raise ValueError('验证图的姿态求解失败。')
    error = reprojection_error(points, corners, rotation, translation, result.matrix, result.distortion)
    corrected = cv2.undistort(frame, result.matrix, result.distortion)
    return corners, corrected, error


@dataclass
class MeasurementPlane:
    calibration: Calibration
    transform: np.ndarray
    corners: np.ndarray
    reference_side: float
    raw_mapping: tuple
    validation_mappings: tuple

    def map_pixels(self, pixels):
        return project_to_plane(undistorted_rays(pixels, self.calibration),
                                self.transform, self.reference_side)

    def map_raw_pixels(self, pixels):
        return project_to_plane(pixels, *self.raw_mapping)

    def map_validation_raw(self, pixels):
        return project_to_plane(pixels, *self.validation_mappings[0])

    def map_validation_corrected(self, pixels):
        return project_to_plane(undistorted_rays(pixels, self.calibration),
                                *self.validation_mappings[1])


def undistorted_rays(pixels, calibration):
    return cv2.undistortPointsIter(
        np.asarray(pixels, np.float64).reshape(-1, 1, 2),
        calibration.matrix, calibration.distortion, None, None,
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-10),
    ).reshape(-1, 2)


def fit_plane_mapping(image_points, plane_points):
    transform, _ = cv2.findHomography(image_points, plane_points, method=0)
    if transform is None:
        return None, 0.0
    reference = transform[2, :2] @ image_points.mean(axis=0) + transform[2, 2]
    return transform, reference


def project_to_plane(coordinates, transform, reference_side):
    if transform is None:
        raise ValueError('无法建立测量平面的换算关系。')
    projected = np.column_stack((coordinates, np.ones(len(coordinates)))) @ transform.T
    depth = projected[:, 2]
    if (not np.isfinite(projected).all()
            or np.any(depth * np.sign(reference_side) <= abs(reference_side) * 1e-6)):
        raise ValueError('端点超出可测平面。请靠近棋盘选择端点。')
    return projected[:, :2] / depth[:, None]


def locate_plane(frame, result):
    if frame.shape[1::-1] != result.image_size:
        raise ValueError('这张图的分辨率与内参不一致，请使用原标定模式重新拍摄。')
    corners = find_corners(frame)
    points = board_points(result.square_mm)
    solved, rotation, translation = cv2.solvePnP(points, corners, result.matrix, result.distortion)
    if not solved:
        raise ValueError('无法定位平面，请让棋盘完整入镜并减少反光。')
    basis, _ = cv2.Rodrigues(rotation)
    plane_to_rays = np.column_stack((basis[:, :2], translation.ravel()))
    invertible, transform = cv2.invert(plane_to_rays)
    if not invertible or not np.isfinite(transform).all():
        raise ValueError('棋盘角度过斜，请换一个角度重新拍摄。')
    reference_side = 1 / float(translation[2, 0]) if translation[2, 0] > 0 else 0
    if not reference_side:
        raise ValueError('棋盘姿态无效，请重新拍摄。')
    corners = corners.reshape(-1, 2)
    board_xy = points[:, :2]
    training = np.ones(len(corners), dtype=bool)
    training[list(VALIDATION_CORNERS)] = False
    raw_mapping = fit_plane_mapping(corners, board_xy)
    validation_mappings = (
        fit_plane_mapping(corners[training], board_xy[training]),
        fit_plane_mapping(undistorted_rays(corners[training], result), board_xy[training]),
    )
    return MeasurementPlane(result, transform, corners, reference_side, raw_mapping, validation_mappings)
