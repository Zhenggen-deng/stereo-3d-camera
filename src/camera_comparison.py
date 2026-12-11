"""Compare two depth devices with the same physical targets and measurement rule."""

from dataclasses import dataclass
from time import monotonic
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from fixed_stereo import SQUARE_MM, reconstruct
from monocular import GRID


STEREO = 'OpenAICam 双目'
GEMINI = 'Gemini 335L'
PHONE_MM = 71.5
SPAN = 5
PREVIEW = (672, 378)


@dataclass
class Capture:
    color: np.ndarray
    xyz: np.ndarray
    valid: np.ndarray
    matrix: np.ndarray
    distortion: object = None


def capture_stereo(rig, frames, limits):
    scene = reconstruct(rig, frames, limits, allow_sparse=True)
    return Capture(scene.color, scene.xyz, scene.valid, rig.projections[0][:, :3])


def capture_gemini(limits):
    try:
        import pyorbbecsdk as sdk
    except ImportError as error:
        raise ValueError('当前 Python 环境缺少奥比中光 SDK（pyorbbecsdk2）。') from error
    try:
        context = sdk.Context()
        devices = context.query_devices()
        device = next((item for index in range(devices.get_count())
                       for item in (devices.get_device_by_index(index),)
                       if '335L' in item.get_device_info().get_name()), None)
        if device is None:
            raise ValueError('未找到 Gemini 335L。请检查 USB 连接。')
        pipeline = sdk.Pipeline(device)
        settings = sdk.Config()
        for sensor in (sdk.OBSensorType.DEPTH_SENSOR, sdk.OBSensorType.COLOR_SENSOR):
            settings.enable_stream(pipeline.get_stream_profile_list(sensor).get_default_video_stream_profile())
        align = sdk.AlignFilter(sdk.OBStreamType.COLOR_STREAM)
        pipeline.enable_frame_sync()
        pipeline.start(settings)
        try:
            deadline = monotonic() + 9
            ready = 0
            while monotonic() < deadline:
                frame = pipeline.wait_for_frames(700)
                if frame is None or not frame.get_color_frame() or not frame.get_depth_frame():
                    continue
                ready += 1
                if ready < 12:
                    continue
                aligned = align.process(frame)
                if aligned is None:
                    continue
                frames = aligned.as_frame_set()
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if color is None or depth is None:
                    continue
                raw = np.frombuffer(color.get_data(), np.uint8)
                if color.get_format() != sdk.OBFormat.MJPG:
                    raise ValueError('Gemini 彩色流不是当前支持的 MJPEG 模式。')
                image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                shape = (depth.get_height(), depth.get_width())
                if image is None or image.shape[:2] != shape:
                    raise ValueError('Gemini 彩色帧和对齐深度帧尺寸不一致。')
                frame_profile = color.get_stream_profile().as_video_stream_profile()
                k, d = frame_profile.get_intrinsic(), frame_profile.get_distortion()
                matrix = np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]])
                distortion = np.array([d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6])
                depth_mm = np.frombuffer(depth.get_data(), np.uint16).reshape(shape) * depth.get_depth_scale()
                y, x = np.indices(shape, dtype=np.float32)
                rays = pixel_rays(np.stack((x, y), axis=-1), matrix, distortion).reshape(*shape, 3)
                valid = (depth_mm >= limits[0]) & (depth_mm <= limits[1])
                return Capture(image, rays * depth_mm[:, :, None], valid, matrix, distortion)
        finally:
            pipeline.stop()
    except RuntimeError as error:
        raise ValueError(f'Gemini 335L 采集失败。{error}') from error
    raise ValueError('Gemini 没有同时返回彩色和深度。检查 USB 或关闭正在使用它的查看器。')


def pixel_rays(pixels, matrix, distortion):
    xy = cv2.undistortPoints(np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2),
                             matrix, distortion).reshape(-1, 2)
    return np.column_stack((xy, np.ones(len(xy))))


def plane_from_polygon(shot, polygon):
    mask = np.zeros(shot.valid.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
    selection = mask.astype(bool) & shot.valid & np.isfinite(shot.xyz).all(axis=2)
    points = shot.xyz[selection]
    coverage = len(points) / max(np.count_nonzero(mask), 1)
    if len(points) < 80 or coverage < .20:
        raise ValueError(f'目标区域有效深度只有 {coverage:.0%}，无法可靠拟合平面。')
    # Keep the same depth plane estimator and acceptance rule for both devices.
    sample = points[np.linspace(0, len(points) - 1, min(2500, len(points)), dtype=int)]
    keep = sample
    for _ in range(2):
        center = keep.mean(axis=0)
        _, singular, axes = np.linalg.svd(keep - center, full_matrices=False)
        if singular[1] < 1e-6:
            raise ValueError('有效点集中成一条线。请调整角度再拍。')
        normal = axes[-1]
        deviation = np.abs((sample - center) @ normal)
        limit = max(1.0, 3 * np.median(deviation))
        keep = sample[deviation <= limit]
    plane_p95 = float(np.percentile(np.abs((points - center) @ normal), 95))
    return normal, float(normal @ center), coverage, plane_p95


def plane_positions(shot, pixels, normal, offset):
    rays = pixel_rays(pixels, shot.matrix, shot.distortion)
    dot = rays @ normal
    if np.any(np.abs(dot) < .05):
        raise ValueError('视角太斜，无法可靠换算尺寸。')
    depth = offset / dot
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError('拟合平面的位置无效。请重新拍摄。')
    return rays * depth[:, None]


def checkerboard_measurement(shot):
    gray = cv2.cvtColor(shot.color, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, GRID)
    if not found:
        found, corners = cv2.findChessboardCornersSB(gray, GRID[::-1], cv2.CALIB_CB_EXHAUSTIVE)
        if not found:
            raise ValueError('没有找到完整棋盘角点。请拍清棋盘，四周留白并避开反光。')
        grid = corners.reshape(GRID[0], GRID[1], 2).transpose(1, 0, 2)
    else:
        grid = corners.reshape(GRID[1], GRID[0], 2)
    outline = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    normal, offset, coverage, p95 = plane_from_polygon(shot, outline)
    points = plane_positions(shot, grid, normal, offset).reshape(*grid.shape[:2], 3)
    horizontal = np.linalg.norm(points[:, SPAN:] - points[:, :-SPAN], axis=-1).ravel()
    vertical = np.linalg.norm(points[SPAN:] - points[:-SPAN], axis=-1).ravel()
    widths = np.r_[horizontal, vertical]
    return float(np.median(widths)), coverage, p95, outline


def phone_measurement(shot, first, second):
    endpoints = np.asarray((first, second), dtype=float)
    delta = endpoints[1] - endpoints[0]
    span = np.linalg.norm(delta)
    if span < 30:
        raise ValueError('两点太近。请选择手机中段相对的两条长边。')
    padding = np.array([-delta[1], delta[0]]) * .07
    inside = endpoints[0] + np.array([.19, .81])[:, None] * delta
    polygon = np.array([inside[0] - padding, inside[1] - padding,
                        inside[1] + padding, inside[0] + padding])
    normal, offset, _, _ = plane_from_polygon(shot, polygon)
    a, b = plane_positions(shot, endpoints, normal, offset)
    return float(np.linalg.norm(a - b))


def complete_shot(shot):
    try:
        return shot, checkerboard_measurement(shot), ''
    except (ValueError, cv2.error) as error:
        return shot, None, str(error)


class CameraComparison:
    def __init__(self, owner, photo_format):
        self.owner = owner
        self.photo_format = photo_format
        self.records = []
        self.current = None
        self.edge_points = []
        self.window = tk.Toplevel(owner.root)
        self.window.title('双相机精度对比 · 棋盘与 iPhone 17')
        self.window.geometry('970x810')
        self.window.minsize(740, 690)
        panel = ttk.Frame(self.window, padding=12)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text='双相机精度对比', font=('Microsoft YaHei UI', 16, 'bold')).pack(anchor='w')
        ttk.Label(panel, text='固定棋盘和裸机，各设备逐次拍摄。棋盘自动测五格，手机取中段宽度。'
                              '两台设备用同一角度和尽量接近的距离。',
                  wraplength=700).pack(anchor='w', pady=(3, 8))
        toolbar = ttk.Frame(panel)
        toolbar.pack(fill='x')
        self.buttons = []
        for name in (STEREO, GEMINI):
            button = ttk.Button(toolbar, text=f'拍一张 · {name}', command=lambda name=name: owner.capture_comparison(self, name))
            button.pack(side='left', padx=(0, 8))
            self.buttons.append(button)
        self.preview = tk.Canvas(panel, width=PREVIEW[0], height=PREVIEW[1], highlightthickness=0,
                                 background='#142333', cursor='crosshair')
        self.preview.pack(anchor='w', pady=(8, 4))
        self.preview.bind('<Button-1>', self.pick_phone)
        self.status = ttk.Label(panel, text='请先拍一张。棋盘参考 100 mm，iPhone 17 裸机宽 71.5 mm。', wraplength=700)
        self.status.pack(anchor='w', pady=(0, 6))
        table_frame = ttk.Frame(panel)
        table_frame.pack(fill='both', expand=True)
        cols = ('idx', 'device', 'board', 'board_error', 'coverage', 'plane', 'phone', 'phone_error')
        self.table = ttk.Treeview(table_frame, columns=cols, show='headings', height=5)
        names = ('次数', '设备', '棋盘长度', '棋盘偏差', '棋盘深度覆盖', '平面 P95', '手机宽度', '手机偏差')
        for key, name, width in zip(cols, names, (48, 122, 95, 95, 99, 90, 95, 95)):
            self.table.heading(key, text=name)
            self.table.column(key, width=width, minwidth=40, anchor='center')
        self.table.pack(side='left', fill='both', expand=True)
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        scroll.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.summary = ttk.Label(panel, wraplength=700, justify='left')
        self.summary.pack(anchor='w', pady=(6, 0))
        self.refresh_table()

    def busy(self, active):
        for button in self.buttons:
            button.configure(state='disabled' if active else 'normal')

    def show_shot(self, device, result):
        self.busy(False)
        shot, board, warning = result
        self.current = shot
        self.edge_points = []
        record = {'device': device, 'board': board, 'phone': None}
        self.records.append(record)
        self.preview.delete('all')
        self.photo = self.photo_format(cv2.resize(shot.color, PREVIEW, interpolation=cv2.INTER_AREA))
        self.preview.create_image(0, 0, image=self.photo, anchor='nw')
        if board is not None:
            h, w = shot.color.shape[:2]
            polygon = board[3] * [PREVIEW[0] / w, PREVIEW[1] / h]
            self.preview.create_polygon(*polygon.ravel(), fill='', outline='#66E6B2', width=2)
        note = warning if board is None else f'棋盘五格 {board[0]:.2f} mm；平面 P95 {board[2]:.2f} mm。'
        self.status.configure(text=f'{device} · {note} 测手机请点中段两条长边。')
        self.refresh_table()

    def pick_phone(self, event):
        if self.current is None:
            return
        if len(self.edge_points) == 2:
            self.edge_points.clear()
            self.preview.delete('phone')
        color = self.current.color
        point = (event.x * color.shape[1] / PREVIEW[0], event.y * color.shape[0] / PREVIEW[1])
        self.edge_points.append(point)
        self.preview.create_oval(event.x-5, event.y-5, event.x+5, event.y+5,
                                 outline='#FFE390', width=2, tags='phone')
        if len(self.edge_points) < 2:
            self.status.configure(text='已选一边。请点同一截面上对面的长边。')
            return
        try:
            width = phone_measurement(self.current, *self.edge_points)
        except ValueError as error:
            self.status.configure(text=str(error))
            return
        self.records[-1]['phone'] = width
        self.status.configure(text=f'手机宽度 {width:.2f} mm，偏差 {width-PHONE_MM:+.2f} mm。可重新点两条长边。')
        self.refresh_table()

    def refresh_table(self):
        self.table.delete(*self.table.get_children())
        ref_board = SPAN * SQUARE_MM
        for index, record in enumerate(self.records, 1):
            board, phone = record['board'], record['phone']
            board_values = (f'{board[0]:.2f}', f'{board[0]-ref_board:+.2f}', f'{board[1]:.0%}', f'{board[2]:.2f}') if board else ('—',) * 4
            phone_values = (f'{phone:.2f}', f'{phone-PHONE_MM:+.2f}') if phone is not None else ('—', '—')
            row = self.table.insert('', 'end', values=(index, record['device'], *board_values, *phone_values))
            self.table.see(row)
        lines = []
        rmse_by_target = {'棋盘': [], '手机': []}
        for name in (STEREO, GEMINI):
            chosen = [row for row in self.records if row['device'] == name]
            board = [row['board'][0] for row in chosen if row['board'] is not None]
            phone = [row['phone'] for row in chosen if row['phone'] is not None]
            metrics = []
            for label, values, nominal in (('棋盘', board, ref_board), ('手机', phone, PHONE_MM)):
                if values:
                    error = np.asarray(values) - nominal
                    rmse = np.sqrt(np.mean(error ** 2))
                    rmse_by_target[label].append((name, rmse))
                    metrics.append(f'{label} {len(values)} 次，RMSE {rmse:.2f} mm')
            lines.append(f'{name} · ' + ('；'.join(metrics) if metrics else '暂无有效尺寸记录'))
        for label, results in rmse_by_target.items():
            if len(results) == 2:
                first, second = sorted(results, key=lambda item: item[1])
                lines.append(f'{label} · 本次 RMSE 差 {second[1]-first[1]:.2f} mm'
                             + (f'，{first[0]} 较小。' if abs(second[1]-first[1]) >= .005 else '。'))
        self.summary.configure(text='\n'.join(lines))
