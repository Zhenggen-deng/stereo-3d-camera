"""Visual checks on the actual images used by the stereo workbench."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np

import monocular
from fixed_stereo import ACCEPTANCE_P95_PX, ACCEPTANCE_RMS_PX, SIZE, SQUARE_MM, assess_rectification
from stereo_samples import COVERAGE_NAMES, COVERAGE_TARGETS, board_metrics, coverage


STAGES = ('采样角点', '单目内参', '双目外参', '校正验收')
COLORS = ((63, 230, 205), (93, 178, 255), (238, 163, 107), (180, 218, 126))
CORNER_IDS = (0, 8, 45, 53)
BASELINE_TOLERANCE_MM = 5.0
BASELINE_TOLERANCE_FRACTION = 0.10


def verdict_color(result):
    if result.startswith('未通过'):
        return '#a82121'
    if result.startswith('通过'):
        return '#17663c'
    return '#795400'


def draw_points(frame, corners, ids=CORNER_IDS):
    for x, y in corners.reshape(-1, 2):
        if 0 <= x < SIZE[0] and 0 <= y < SIZE[1]:
            cv2.circle(frame, (round(x), round(y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    for index, color in zip(ids, COLORS):
        x, y = corners[index, 0]
        if 0 <= x < SIZE[0] and 0 <= y < SIZE[1]:
            point = (round(x), round(y))
            cv2.circle(frame, point, 8, color, 2, cv2.LINE_AA)
            cv2.putText(frame, str(index + 1), (point[0] + 10, point[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)


def draw_epiline(frame, line, color):
    a, b, c = line
    if max(abs(a), abs(b)) < 1e-9:
        return
    width, height = SIZE
    if abs(b) >= abs(a):
        ends = ((0, -c / b), (width - 1, -(a * (width - 1) + c) / b))
    else:
        ends = ((-c / a, 0), (-(b * (height - 1) + c) / a, height - 1))
    if np.isfinite(ends).all() and np.abs(ends).max() < 2**30:
        visible, start, end = cv2.clipLine((0, 0, width, height),
                                           *(tuple(map(round, point)) for point in ends))
        if visible:
            cv2.line(frame, start, end, color, 2, cv2.LINE_AA)


def render_stage(stage, frames, pair, models=None, relative=None, rig=None, *,
                 samples=(), independent=False, measured_baseline=None, sample_only=False):
    if stage == 0:
        images = tuple(frame.copy() for frame in frames) if frames is not None else ()
        for frame, corners in zip(images, pair):
            draw_points(frame, corners)
        width_l, width_r = (board_metrics(corners)[2] for corners in pair)
        if sample_only:
            expected = int(np.prod(monocular.GRID))
            counts = [int(np.count_nonzero(np.all(
                (corners[:, 0] >= 0) & (corners[:, 0] < SIZE), axis=1))) for corners in pair]
            complete = counts == [expected, expected]
            status = '通过本对角点检查' if complete else '未通过本对角点检查'
            return images, status, (f'原图可见角点 左 {counts[0]}/{expected}、右 {counts[1]}/{expected}。'
                                    f'棋盘宽度 左 {width_l:.0%} / 右 {width_r:.0%}。'
                                    '位置、大小和倾角覆盖由整轮样本共同达成。')
        readings = coverage(samples)
        shortfalls = ['／'.join(name for name, value, target in zip(COVERAGE_NAMES, values, COVERAGE_TARGETS)
                               if value < target) for values in readings]
        sufficient = len(samples) > monocular.MIN_VIEWS and not any(shortfalls)
        missing = '；'.join(f'{side}图缺 {need}' for side, need in zip(('左', '右'), shortfalls) if need)
        if len(samples) <= monocular.MIN_VIEWS:
            missing = f'至少需 {monocular.MIN_VIEWS + 1} 对（含一对留出图）。' + missing
        status = '通过采样覆盖检查' if sufficient else '待补采样'
        return images, status, (f'本图左右各检出 {len(pair[0])} 个角点，棋盘宽度 左 {width_l:.0%} / 右 {width_r:.0%}。'
                                f'整批最大宽度 左 {readings[0, 2]:.1%} / 右 {readings[1, 2]:.1%}（目标约 33%）。'
                                f'{missing}')

    if stage in (1, 2):
        if models is not None:
            matrices = tuple(model.matrix for model in models)
            distortions = tuple(model.distortion for model in models)
            rms = tuple(model.rms_px for model in models)
        elif rig is not None:
            matrices, distortions, rms = rig.matrices, rig.distortions, rig.lens_rms
        else:
            raise ValueError('先计算左右内参，再查看这一步的图。')
        images = (tuple(cv2.undistort(frame, k, d) for frame, k, d in zip(frames, matrices, distortions))
                  if frames is not None else ())
        corners = (tuple(cv2.undistortPoints(c, k, d, P=k) for c, k, d in zip(pair, matrices, distortions))
                   if images or stage == 2 else ())
        if stage == 1:
            for frame, side in zip(images, corners):
                draw_points(frame, side)
            board = monocular.board_points(SQUARE_MM)
            errors = []
            for side, k, d in zip(pair, matrices, distortions):
                solved, r, t = cv2.solvePnP(board, side, k, d)
                errors.append(monocular.reprojection_error(board, side, r, t, k, d) if solved else np.inf)
            limit = monocular.VERIFICATION_RMS_LIMIT
            if not np.isfinite(errors).all() or max(errors) > limit:
                status = '未通过本图重投影'
            elif independent:
                status = '通过本图重投影'
            else:
                status = '本图误差达标，待独立验证'
            return images, status, (f'本图重投影 RMS 左 {errors[0]:.3f} / 右 {errors[1]:.3f} px（每侧 ≤{limit:.2f} px）。'
                                    f'焦距 fₓ 左 {matrices[0][0, 0]:.1f} / 右 {matrices[1][0, 0]:.1f} px。'
                                    '该检查只衡量这对图里的角点拟合。')
        if relative is not None:
            _, _, rotation, translation, error = relative
        elif rig is not None:
            rotation, translation, error = rig.rotation, rig.translation, rig.rms
        else:
            raise ValueError('先计算双目 R、t，再查看左右角点与极线。')
        tx, ty, tz = translation.ravel()
        cross = np.array(((0, -tz, ty), (tz, 0, -tx), (-ty, tx, 0)))
        fund = np.linalg.inv(matrices[1]).T @ cross @ rotation @ np.linalg.inv(matrices[0])
        residuals = []
        for index, (side, other, source) in enumerate(zip(corners, corners[::-1], (2, 1))):
            lines = cv2.computeCorrespondEpilines(other, source, fund).reshape(-1, 3)
            residuals.extend(abs(np.sum(lines[:, :2] * side[:, 0], axis=1) + lines[:, 2]))
            if images:
                for line, color in zip(lines[list(CORNER_IDS)], COLORS):
                    draw_epiline(images[index], line, color)
                draw_points(images[index], side)
        epiline_rms = float(np.sqrt(np.mean(np.square(residuals))))
        epiline_p95 = float(np.percentile(residuals, 95))
        baseline = np.linalg.norm(translation)
        cx, cy, cz = (-rotation.T @ translation).ravel()
        if not np.isfinite((epiline_rms, epiline_p95, baseline, cx, cy, cz)).all():
            raise ValueError('外参或极线结果无效。')
        sideways = abs(cx) > max(abs(cy), abs(cz))
        line_ok = epiline_rms <= ACCEPTANCE_RMS_PX and epiline_p95 <= ACCEPTANCE_P95_PX
        baseline_note = '实物基线未填'
        if measured_baseline is not None:
            baseline_difference = abs(baseline - measured_baseline)
            tolerance = max(BASELINE_TOLERANCE_MM, measured_baseline * BASELINE_TOLERANCE_FRACTION)
            baseline_note = f'实测 {measured_baseline:g} mm，差 {baseline_difference:.1f} mm（参考 ≤{tolerance:.1f} mm）'
        if not sideways:
            status = '未通过横排几何检查'
        elif not line_ok:
            status = '未通过本图极线检查'
        elif measured_baseline is None:
            status = '极线达标，待核对实物基线'
        elif baseline_difference > tolerance:
            status = '未通过实物基线检查'
        elif independent:
            status = '通过本图外参检查'
        else:
            status = '本图误差达标，待独立验证'
        return images, status, (f'本图极线 RMS {epiline_rms:.2f} px、P95 {epiline_p95:.2f} px（参考 1 / 2 px）。'
                                f'双目拟合 RMS {error:.3f} px。基线 {baseline:.1f} mm；{baseline_note}。'
                                f'相机中心偏移量 横向 {abs(cx):.1f}、竖向 {abs(cy):.1f}、前后 {abs(cz):.1f} mm。'
                                '横排安装要求横向偏移为主。')

    if rig is None:
        raise ValueError('先生成双目校正参数，再看左右是否对到同一行。')
    images = (tuple(cv2.remap(frame, *mapping, cv2.INTER_LINEAR) for frame, mapping in zip(frames, rig.maps))
              if frames is not None else ())
    corrected, rms, p95, in_both, passed = assess_rectification(rig, pair)
    differences = np.abs(corrected[0][:, 0, 1] - corrected[1][:, 0, 1])
    worst = int(differences.argmax())
    marked = (worst, *[index for index in CORNER_IDS if index != worst][:3])
    for index, color in zip(marked, COLORS):
        y = corrected[0][index, 0, 1]
        if 0 <= y < SIZE[1]:
            for frame in images:
                cv2.line(frame, (0, round(y)), (SIZE[0] - 1, round(y)), color, 2, cv2.LINE_AA)
    for frame, side in zip(images, corrected):
        draw_points(frame, side, marked)
    status = ('未通过本图校正检查' if not passed else
              '通过本图校正检查' if independent else '本图误差达标，待独立验证')
    return images, status, (f'纵向 RMS {rms:.2f} px，P95 {p95:.2f} px（门槛 1 / 2 px）。'
                            f'两图都在画面内的角点 {in_both}/{len(differences)}。'
                            f'角点 #{worst + 1} 相差最大，为 {differences[worst]:.2f} px。')


def read_sample(archive, index):
    directory = archive / f'{index + 1:03}'
    frames = tuple(cv2.imdecode(np.fromfile(directory / f'{side}.png', dtype=np.uint8), cv2.IMREAD_COLOR)
                   for side in ('left', 'right'))
    if any(frame is None or frame.shape[1::-1] != SIZE for frame in frames):
        raise ValueError('这对原图无法读取或尺寸不符。')
    return frames


class StereoInspector:
    def __init__(self, owner, photo_format):
        self.owner = owner
        self.photo_format = photo_format
        self.window = tk.Toplevel(owner.root)
        self.window.title('双目标定 · 分步看图')
        self.window.geometry('1120x535')
        self.contents = None
        controls = ttk.Frame(self.window)
        controls.pack(fill='x', padx=14, pady=(12, 6))
        self.index = ttk.Combobox(controls, state='readonly', width=25)
        self.index.pack(side='left')
        self.index.bind('<<ComboboxSelected>>', lambda _: self.refresh())
        ttk.Label(controls, text='实测基线（mm，可选）').pack(side='left', padx=(16, 5))
        self.baseline = ttk.Entry(controls, width=9)
        self.baseline.pack(side='left')
        if owner.measured_baseline is not None:
            self.baseline.insert(0, f'{owner.measured_baseline:g}')
        self.baseline.bind('<Return>', lambda _: self.check_baseline())
        ttk.Button(controls, text='核对', command=self.check_baseline).pack(side='left', padx=5)
        self.steps = ttk.Notebook(self.window)
        self.steps.pack(fill='x', padx=14)
        for label in STAGES:
            self.steps.add(ttk.Frame(self.steps, height=1), text=label)
        self.steps.bind('<<NotebookTabChanged>>', lambda _: self.refresh())
        self.preview = ttk.Label(self.window, anchor='center')
        self.preview.pack(fill='both', expand=True, padx=14)
        self.verdict = ttk.Label(self.window, font=('Microsoft YaHei UI', 12, 'bold'))
        self.verdict.pack(anchor='w', padx=14, pady=(0, 5))
        self.status = ttk.Label(self.window, wraplength=1050)
        self.status.pack(anchor='w', padx=14)
        self.save_button = ttk.Button(self.window, text='保存本步对照图…', command=self.save)
        self.save_button.pack(anchor='w', padx=14, pady=9)
        self.refresh()

    def check_baseline(self):
        raw = self.baseline.get().strip()
        try:
            measured = float(raw) if raw else None
            if measured is not None and (not np.isfinite(measured) or measured <= 0):
                raise ValueError
        except ValueError:
            self.status.configure(text='实测基线请输入大于 0 的毫米数。')
            return
        self.owner.measured_baseline = measured
        self.owner.refresh_verdict_overview()
        self.refresh(stage=2)

    def refresh(self, *, stage=None, latest=False, sample_index=None):
        owner = self.owner
        current = self.index.current()
        labels = [f'采样 {index + 1:02}' for index in range(len(owner.pairs))]
        if labels:
            labels[-1] += '（计算时留出）'
        if owner.acceptance_sample is not None:
            labels.append('独立验收原图')
        self.index.configure(values=labels)
        if stage is not None:
            self.steps.select(stage)
        try:
            if not labels:
                self.index.set('')
                raise ValueError('先采一对棋盘图，或载入已保存的采样。')
            if sample_index is not None:
                index = sample_index
            else:
                index = len(labels) - 1 if latest or current < 0 else min(current, len(labels) - 1)
            self.index.current(index)
            if index == len(owner.pairs):
                frames, pair = owner.acceptance_sample
            else:
                frames, pair = read_sample(owner.sample_archive, index), owner.pairs[index]
            step = self.steps.index('current')
            independent = index == len(owner.pairs) or (index == len(owner.pairs) - 1 and owner.lens_models is not None)
            images, result, message = render_stage(
                step, frames, pair, owner.lens_models, owner.relative_pose, owner.rig,
                samples=owner.pairs, independent=independent, measured_baseline=owner.measured_baseline,
                sample_only=True)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            self.contents = self.photo = None
            self.preview.configure(image='', text=str(error))
            self.verdict.configure(text='待检查', foreground='#795400')
            self.status.configure(text='')
        else:
            if images:
                self.contents = np.hstack(images)
                self.photo = self.photo_format(cv2.resize(self.contents, (1060, 298), interpolation=cv2.INTER_AREA))
                self.preview.configure(image=self.photo, text='')
            else:
                self.contents = self.photo = None
                self.preview.configure(image='', text='此标定文件保存了独立验收角点。原图可在拍摄当天查看。')
            self.verdict.configure(text=result, foreground=verdict_color(result))
            self.status.configure(text=f'{labels[index]} · {message}')
        self.save_button.configure(state='normal' if self.contents is not None else 'disabled')

    def save(self):
        if self.contents is None:
            return
        stage = self.steps.index('current')
        path = filedialog.asksaveasfilename(parent=self.window, defaultextension='.png',
                                            initialfile=f'{self.index.get()}-{STAGES[stage]}.png',
                                            filetypes=[('PNG 图像', '*.png')])
        if path:
            try:
                ok, image = cv2.imencode('.png', self.contents)
                if not ok:
                    raise OSError('图像编码失败。')
                Path(path).write_bytes(image.tobytes())
            except (OSError, cv2.error) as error:
                self.status.configure(text=f'保存失败。{error}')
            else:
                self.status.configure(text=f'已保存 {path}')
