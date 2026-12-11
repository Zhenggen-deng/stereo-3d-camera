"""Windows workbench for a fixed pair of OpenAICam USB cameras."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from camera_input import Camera, directshow_devices, external_usb_devices
from camera_comparison import CameraComparison, STEREO, capture_gemini, capture_stereo, complete_shot
from fixed_stereo import (
    ACCEPTANCE_P95_PX, ACCEPTANCE_RMS_PX, SIZE, SQUARE_MM, build_rig,
    check_calibration_pair, diagnose_baseline, fit_intrinsics, fit_relative_pose, reconstruct,
    save_stereo_calibration, vertical_alignment,
)
import monocular
from intro_video import IntroVideo
from point_cloud_view import PointCloudView
from stereo_precision import StereoPrecision, precision_summary
from stereo_record import dataset_source, preferred_order, read_stereo_record, remember_calibration, startup_calibration
from stereo_inspector import STAGES, StereoInspector, verdict_color
from stereo_review import StereoReview, round_verdict
from stereo_samples import (
    ARCHIVE_ROOT, COVERAGE_NAMES, COVERAGE_TARGETS, board_metrics, capture_sample,
    coverage, load_sample_session, narrow_sides,
)
from stereo_sampling_guide import SamplingGuide
from stereo_troubleshooting import StereoTroubleshooting


TARGET_PAIRS = 15
INTRO_VIDEO = (Path(__file__).resolve().parents[1] / 'docs') / 'software-intro.mp4'
MIN_PAIRS = monocular.MIN_VIEWS + 1
COVERAGE_TIPS = ('把棋盘移到画面的另一侧', '把棋盘移到画面上方或下方',
                 '把棋盘拿近，让角点宽度约占画面的三分之一',
                 '把硬板整块斜过来，让一条边更靠近相机')


def image_for_tk(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    header = f'P6\n{width} {height}\n255\n'.encode()
    return tk.PhotoImage(data=header + rgb.tobytes(), format='PPM')


def depth_preview(scene):
    good = scene.depth[scene.valid]
    if not good.size:
        return np.zeros_like(scene.color), None, None
    near, far = np.percentile(good, (5, 95))
    normalized = np.zeros(scene.depth.shape, dtype=np.uint8)
    normalized[scene.valid] = (
        (1 - np.clip((good - near) / max(far - near, 1), 0, 1)) * 255
    ).astype(np.uint8)
    result = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    result[~scene.valid] = 0
    return result, near, far


def save_ply(filename, scene):
    points = scene.xyz[scene.valid]
    colors = scene.color[scene.valid][:, ::-1]
    fields = [('x','<f4'), ('y','<f4'), ('z','<f4'), ('red','u1'), ('green','u1'), ('blue','u1')]
    vertices = np.empty(len(points), dtype=fields)
    for name, data in zip(vertices.dtype.names, (*points.T, *colors.T)):
        vertices[name] = data
    header = ('ply\nformat binary_little_endian 1.0\ncomment XYZ in millimeters in rectified left camera frame\n'
              f'element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with open(filename, 'wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(vertices.tobytes())


class StereoWorkbench:
    def __init__(self, root):
        self.root = root
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.poll_timer = None
        self.cameras = ()
        self.last_frames = [None, None]
        self.photos = [None, None]
        self.device_ids = ()
        self.pairs = []
        self.sample_archive = None
        self.rig = None
        self.fit_source = None
        self.calibration_path = None
        self.startup_calibration_pending = True
        self.depth_measurements = []
        self.depth_tolerance = None
        self.precision_window = None
        self.comparison = None
        self.intro = None
        self.scene = None
        self.lens_models = None
        self.relative_pose = None
        self.acceptance_sample = None
        self.inspector = None
        self.sampling_guide = None
        self.sample_widths = None
        self.measured_baseline = None
        self.cloud = None
        self.cloud_view = PointCloudView()
        self.cloud_drag = None
        self.view_photo = None
        self.live = False
        self.live_generation = 0
        self.live_last_pair = None
        self.live_next = 0.
        self.live_previous_update = None
        self.live_fps = 0.
        self.live_message = ''
        self.status = tk.StringVar(value='正在查找相机…')
        self.calibration_status = tk.StringVar(value='把两台相机横向固定。每次移动棋盘后等它静止，再采一对。')
        self.acceptance_status = tk.StringVar(value='标定完成后，换一个棋盘姿态验收。')
        self.baseline_status = tk.StringVar()
        self.coverage_status = tk.StringVar()
        self.result_status = tk.StringVar(value='完成双目标定后，可以从一对静态画面生成彩色图、深度图和点云。')
        self.stereo_quality = tk.StringVar(value='完成双目标定后显示校正误差。')
        self.intrinsics_result = tk.StringVar()
        self.extrinsics_result = tk.StringVar()
        self.source_status = tk.StringVar()
        self.use_recommendation = tk.StringVar()
        self.near_limit = tk.StringVar(value='300')
        self.far_limit = tk.StringVar(value='3000')

        root.title('双目三维相机 · 标定与测深')
        root.geometry('1080x860')
        root.minsize(850, 720)
        style = ttk.Style(root)
        style.configure('Stereo.Base.TFrame', background='#E8EFF6')
        style.configure('Stereo.Card.TFrame', background='#F4F7FA')
        style.configure('Stereo.Card.TLabel', background='#F4F7FA', foreground='#243A50')
        style.configure('Stereo.TNotebook.Tab', padding=(17, 8))
        base = ttk.Frame(root, padding=12, style='Stereo.Base.TFrame')
        base.pack(fill='both', expand=True)
        header = tk.Frame(base, bg='#142B45', padx=16, pady=10)
        header.pack(fill='x', pady=(0, 10))
        title = tk.Frame(header, bg='#142B45')
        title.pack(side='left')
        tk.Label(title, text='双目三维相机', font=('Microsoft YaHei UI', 18, 'bold'),
                 bg='#142B45', fg='#FFFFFF').pack(anchor='w')
        tk.Label(title, textvariable=self.status, bg='#142B45', fg='#A9DCE1').pack(anchor='w')
        tk.Button(header, text='问题排查清单', bg='#BCEAE1', fg='#163A3A',
                  activebackground='#D9F5EE', activeforeground='#163A3A',
                  relief='flat', padx=16, pady=6, cursor='hand2',
                  command=lambda: self.pages.select(self.troubleshooting)).pack(side='right')
        ttk.Button(header, text='软件介绍视频', command=self.show_intro).pack(side='right', padx=(0, 8))
        pages = self.pages = ttk.Notebook(base, style='Stereo.TNotebook')
        pages.pack(fill='both', expand=True)
        self.setup = ttk.Frame(pages, padding=10)
        self.output = ttk.Frame(pages, padding=10)
        self.review = ttk.Frame(pages, padding=14)
        self.troubleshooting = ttk.Frame(pages, padding=16)
        pages.add(self.setup, text='相机预览与标定')
        pages.add(self.output, text='彩色、深度与点云')
        pages.add(self.review, text='逐对验收')
        pages.add(self.troubleshooting, text='问题排查')
        self.build_setup()
        self.build_output()
        self.review_page = StereoReview(self.review, self)
        pages.bind('<<NotebookTabChanged>>', self.refresh_review_page)
        StereoTroubleshooting(self.troubleshooting, show_setup=lambda: pages.select(self.setup),
                              show_output=lambda: pages.select(self.output))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.connect_timer = self.root.after(20, self.connect)
        self.tick()

    def build_setup(self):
        parent = self.setup
        cameras = ttk.Frame(parent)
        cameras.pack(fill='x', pady=(0, 5))
        ttk.Label(cameras, text='双相机实时预览', font=('Microsoft YaHei UI', 11, 'bold')).pack(side='left')
        ttk.Button(cameras, text='双相机精度对比', command=self.show_comparison).pack(side='right', padx=(6, 0))
        self.swap = ttk.Button(cameras, text='交换左右', command=self.swap_cameras)
        self.swap.pack(side='right')
        self.scan = ttk.Button(cameras, text='重新扫描相机', command=self.connect)
        self.scan.pack(side='right', padx=(0, 6))
        row = self.preview_row = ttk.Frame(parent)
        row.pack(fill='x')
        self.preview_size = None
        self.previews = []
        for i, title in enumerate(('左相机', '右相机')):
            box = ttk.LabelFrame(row, text=title, padding=4)
            box.grid(row=0, column=i, sticky='nsew', padx=(0, 4) if i == 0 else (4, 0))
            row.columnconfigure(i, weight=1, uniform='camera')
            preview = tk.Label(box, text='等待画面', bg='#142333', fg='#e0e7ee', height=8)
            preview.pack(fill='both', expand=True)
            self.previews.append(preview)
        workflow = ttk.Frame(parent, padding=(10, 8), style='Stereo.Card.TFrame')
        workflow.pack(fill='x', pady=(9, 0))
        steps = (
            ('capture', '采一对棋盘图', self.capture_board, None),
            ('right_calibrate', '计算左右内参', self.calibrate_intrinsics, self.intrinsics_result),
            ('calibrate', '计算双目 R、t', self.calculate, self.extrinsics_result),
            ('acceptance_button', '验收双目标定', self.accept_calibration, None),
        )
        for index, (attribute, title, command, result) in enumerate(steps):
            workflow.columnconfigure(index, weight=1, uniform='workflow')
            cell = ttk.Frame(workflow, padding=(0, 0, 8, 0), style='Stereo.Card.TFrame')
            cell.grid(row=0, column=index, sticky='nsew')
            ttk.Label(cell, text=f'{index + 1}  {STAGES[index]}', foreground='#0F766E',
                      style='Stereo.Card.TLabel', font=('Microsoft YaHei UI', 10, 'bold')).pack(anchor='w')
            button = ttk.Button(cell, text=title, command=command)
            button.pack(anchor='w', pady=(3, 4))
            setattr(self, attribute, button)
            if result is not None:
                ttk.Label(cell, textvariable=result, justify='left', style='Stereo.Card.TLabel',
                          foreground='#355B7C').pack(anchor='w')
        files = ttk.Frame(parent)
        files.pack(fill='x', pady=(8, 5))
        for label, actions in (
            ('采样', ((None, '采样动画', self.show_sampling_guide),
                      ('import_samples', '载入采样…', self.restore_samples),
                      ('review_samples', '查看采样记录', self.show_samples),
                      (None, '清空本轮采样', self.clear_samples))),
            ('标定', (('inspect_button', '分步看图', self.show_inspector),
                      ('baseline_button', '单对查基线', self.check_baseline),
                      ('save_config', '保存标定…', self.save_calibration),
                      ('load_config', '载入标定…', self.load_calibration),
                      ('precision_button', '测深精度测试', self.show_precision),
                      (None, '查看逐对验收', lambda: self.pages.select(self.review)))),
        ):
            tools = ttk.Frame(files)
            tools.pack(fill='x', pady=2)
            ttk.Label(tools, text=label, width=7, foreground='#355B7C').pack(side='left')
            for attribute, title, command in actions:
                button = ttk.Button(tools, text=title, command=command)
                button.pack(side='left', padx=(0, 6))
                if attribute:
                    setattr(self, attribute, button)
        self.precision_button.configure(state='disabled')
        summary = ttk.Frame(parent)
        summary.pack(fill='both', expand=True)
        summary.columnconfigure((0, 1), weight=1, uniform='summary')
        sampling = ttk.LabelFrame(summary, text='采样质量', padding=(8, 4))
        validation = ttk.LabelFrame(summary, text='整轮验收结论', padding=(8, 4))
        sampling.grid(row=0, column=0, sticky='nsew', padx=(0, 4))
        validation.grid(row=0, column=1, sticky='nsew', padx=(4, 0))
        self.count_label = ttk.Label(sampling)
        self.round_status = ttk.Label(validation, text='待完成标定', font=('Microsoft YaHei UI', 12, 'bold'),
                                      foreground=verdict_color('待检查'))
        self.round_status.pack(anchor='w', pady=(0, 3))
        self.round_detail = ttk.Label(validation, text='先计算左右内参，再计算双目 R、t。', wraplength=365)
        sample_labels = (self.count_label, ttk.Label(sampling, textvariable=self.coverage_status, wraplength=365))
        results = (self.round_detail, ttk.Label(validation, textvariable=self.source_status, wraplength=365),
                   ttk.Label(validation, textvariable=self.use_recommendation, wraplength=365),
                   ttk.Label(validation, textvariable=self.calibration_status, wraplength=365),
                   ttk.Label(validation, textvariable=self.baseline_status, wraplength=365))
        for panel, labels in ((sampling, sample_labels), (validation, results)):
            for label in labels:
                label.pack(anchor='w')
            panel.bind('<Configure>', lambda event, items=labels: self.wrap_summary(event, items))

    @staticmethod
    def wrap_summary(event, labels):
        for label in labels:
            label.configure(wraplength=max(100, event.width - 23))

    def build_output(self):
        parent = self.output
        toolbar = ttk.Frame(parent, padding=(10, 8), style='Stereo.Card.TFrame')
        toolbar.pack(fill='x')
        self.shoot = ttk.Button(toolbar, text='拍一对并生成 3D', command=self.compute_scene)
        self.shoot.pack(side='left', padx=(0, 8))
        self.live_button = ttk.Button(toolbar, text='实时彩色＋点云', command=self.toggle_live)
        self.live_button.pack(side='left', padx=(0, 8))
        self.export = ttk.Button(toolbar, text='导出彩色点云 PLY', command=self.export_scene)
        self.export.pack(side='left')
        limits = ttk.Frame(toolbar, style='Stereo.Card.TFrame')
        limits.pack(side='right')
        ttk.Label(limits, text='测深范围（mm）', style='Stereo.Card.TLabel').pack(side='left', padx=(0, 5))
        ttk.Entry(limits, width=7, textvariable=self.near_limit).pack(side='left')
        ttk.Label(limits, text='到', style='Stereo.Card.TLabel').pack(side='left', padx=4)
        ttk.Entry(limits, width=7, textvariable=self.far_limit).pack(side='left')
        ttk.Label(parent, textvariable=self.stereo_quality, foreground='#355B7C',
                  wraplength=780).pack(fill='x', pady=(8, 0))
        ttk.Label(parent, textvariable=self.result_status, wraplength=800).pack(fill='x', pady=8)
        self.views = ttk.Notebook(parent)
        self.views.pack(fill='both', expand=True)
        self.labels = []
        for title in ('彩色图', '深度图（点击读毫米）', '彩色点云'):
            tab = ttk.Frame(self.views)
            self.views.add(tab, text=title)
            label = tk.Label(tab, text='等待生成', bg='#132131', fg='#e0e7ee')
            label.pack(expand=True)
            self.labels.append(label)
        self.live_tab = ttk.Frame(self.views)
        self.views.add(self.live_tab, text='彩色＋点云')
        self.live_labels = []
        for index, title in enumerate(('校正后的彩色图', '带颜色的点云')):
            pane = ttk.LabelFrame(self.live_tab, text=title, padding=5)
            pane.grid(row=0, column=index, sticky='nsew', padx=4, pady=8)
            self.live_tab.columnconfigure(index, weight=1, uniform='live')
            label = tk.Label(pane, text='等待实时画面', bg='#132131', fg='#e0e7ee')
            label.pack(expand=True)
            self.live_labels.append(label)
        self.live_tab.rowconfigure(0, weight=1)
        self.labels[1].bind('<Button-1>', self.read_depth)
        self.cloud_controls = ttk.Frame(parent)
        ttk.Button(self.cloud_controls, text='重置 3D 视角', command=self.reset_cloud_view).pack(side='left')
        ttk.Label(self.cloud_controls, text='拖动旋转 · 滚轮缩放 · 双击复位').pack(side='left', padx=8)
        for label in (self.labels[2], self.live_labels[1]):
            label.configure(cursor='fleur')
            label.bind('<ButtonPress-1>', self.start_cloud_drag)
            label.bind('<B1-Motion>', self.drag_cloud)
            label.bind('<ButtonRelease-1>', self.end_cloud_drag)
            label.bind('<MouseWheel>', self.zoom_cloud)
            label.bind('<Double-Button-1>', self.reset_cloud_view)
        self.views.bind('<<NotebookTabChanged>>', lambda _: self.show_scene())

    def submit(self, function, done, *args, on_error=None):
        self.future = self.worker.submit(function, *args)
        def poll():
            self.poll_timer = None
            if not self.future.done():
                self.poll_timer = self.root.after(60, poll)
                return
            task, self.future = self.future, None
            try:
                done(task.result())
            except (OSError, ValueError, cv2.error, subprocess.SubprocessError) as error:
                if on_error is not None:
                    on_error(error)
                    return
                self.calibration_status.set(str(error))
                self.result_status.set(str(error))
                if self.scene is None:
                    for label in self.labels:
                        label.configure(image='', text='等待有效的双目画面')
        self.poll_timer = self.root.after(60, poll)

    def connect(self):
        if self.future:
            return
        for camera in self.cameras:
            camera.close()
        self.cameras = ()
        self.last_frames = [None, None]
        for preview in self.previews:
            preview.configure(image='', text='正在扫描…', width=48, height=15)
        self.status.set('正在扫描 USB 摄像头…')
        self.submit(directshow_devices, self.open_devices)

    def open_devices(self, devices):
        cameras = external_usb_devices(devices)
        openaicam = external_usb_devices([(name, identifier) for name, identifier in devices
                                         if name.casefold() == 'openaicam'])
        if len(openaicam) == 2:
            cameras = openaicam
        if len(cameras) != 2:
            self.status.set(f'检测到 {len(cameras)} 台可用 USB 相机。请保留用于双目的两台，再扫描。')
            return
        if set(cameras) == set(self.device_ids):
            identifiers = self.device_ids
        else:
            default = startup_calibration()
            identifiers = preferred_order(default, cameras) or tuple(sorted(cameras))
        if identifiers != self.device_ids:
            self.measured_baseline = None
            self.clear_samples()
        self.device_ids = identifiers
        self.cameras = tuple(Camera(0, *SIZE, device_id=identifier) for identifier in identifiers)
        self.status.set('已区分两台相机，正在打开 1280×720 画面…')
        if self.startup_calibration_pending:
            self.startup_calibration_pending = False
            default = startup_calibration()
            if default is not None and self.rig is None and not self.pairs:
                self.load_calibration_file(default, remember=False)

    def swap_cameras(self):
        if len(self.cameras) != 2 or self.pairs or self.rig is not None or self.future is not None:
            return
        self.cameras = self.cameras[::-1]
        self.device_ids = self.device_ids[::-1]
        self.last_frames = [None, None]

    def fresh_pair(self):
        if len(self.cameras) != 2:
            return None
        frames = tuple(camera.fresh_frame() for camera in self.cameras)
        return frames if all(frame is not None for frame in frames) else None

    def tick(self):
        height_cap = min(220, max(110, self.root.winfo_height() - 640))
        preview_width = min(round(height_cap * 16 / 9), max(240, (self.preview_row.winfo_width() - 34) // 2))
        preview_size = (preview_width, round(preview_width * 9 / 16))
        resized = preview_size != self.preview_size
        self.preview_size = preview_size
        sides = []
        for i, camera in enumerate(self.cameras):
            frame = camera.fresh_frame()
            side = '左' if i == 0 else '右'
            sides.append(f'{side}：{camera.message}' if frame is None else f'{side}：实时 1280×720')
            if frame is None:
                self.previews[i].configure(image='', text=camera.message, width=0, height=8, wraplength=290)
                self.last_frames[i] = None
            elif resized or self.last_frames[i] is not frame:
                self.last_frames[i] = frame
                view = cv2.resize(frame, preview_size, interpolation=cv2.INTER_AREA)
                self.photos[i] = image_for_tk(view)
                self.previews[i].configure(image=self.photos[i], text='', width=0, height=0)
        if sides:
            self.status.set('   |   '.join(sides))
        frames = self.fresh_pair()
        ready = frames is not None and self.future is None
        self.capture.configure(state='normal' if ready else 'disabled')
        can_fit = self.future is None and len(self.pairs) >= MIN_PAIRS
        self.right_calibrate.configure(state='normal' if can_fit else 'disabled')
        self.calibrate.configure(state='normal' if can_fit and self.lens_models is not None else 'disabled')
        self.shoot.configure(state='normal' if ready and self.rig and not self.live else 'disabled')
        self.live_button.configure(state='normal' if self.live or (ready and self.rig) else 'disabled')
        self.export.configure(state='normal' if self.cloud is not None and len(self.cloud[0]) else 'disabled')
        self.scan.configure(state='disabled' if self.future is not None else 'normal')
        self.swap.configure(state='normal' if ready and not self.pairs and self.rig is None else 'disabled')
        self.save_config.configure(state='normal' if self.rig is not None and self.future is None else 'disabled')
        self.load_config.configure(state='normal' if ready else 'disabled')
        self.acceptance_button.configure(state='normal' if ready and self.rig is not None else 'disabled')
        self.baseline_button.configure(state='normal' if ready and self.rig is not None else 'disabled')
        self.import_samples.configure(state='normal' if self.future is None and not self.pairs else 'disabled')
        self.review_samples.configure(state='normal' if self.pairs and self.future is None else 'disabled')
        remaining = max(0, MIN_PAIRS - len(self.pairs))
        lens_status = ('已计算左右内参' if self.lens_models else '已载入左右内参' if self.rig else
                       f'再采 {remaining} 对可计算左右内参' if remaining else '可以计算左右内参')
        self.count_label.configure(text=f'棋盘图 {len(self.pairs)} 对 · 建议 {TARGET_PAIRS} 对 · 20 mm / 格\n{lens_status}')
        if self.live:
            if self.pages.select() == str(self.output):
                self.update_live(frames)
            else:
                self.stop_live()
        self.tick_timer = self.root.after(55, self.tick)

    def invalidate(self):
        self.stop_live()
        self.lens_models = None
        self.relative_pose = None
        self.acceptance_sample = None
        self.rig = None
        self.fit_source = None
        self.calibration_path = None
        self.depth_measurements = []
        self.depth_tolerance = None
        if self.precision_window is not None and self.precision_window.window.winfo_exists():
            self.precision_window.window.destroy()
        self.precision_window = None
        self.scene = None
        self.cloud = None
        self.cloud_controls.pack_forget()
        if hasattr(self, 'labels'):
            for label in (*self.labels, *self.live_labels):
                label.configure(image='', text='等待生成')
        self.result_status.set('先完成双目标定，再生成三种画面。')
        self.stereo_quality.set('完成双目标定后显示校正误差。')
        self.acceptance_status.set('标定完成后，换一个棋盘姿态验收。')
        self.baseline_status.set('')
        self.refresh_inspector()

    def clear_samples(self):
        if self.future:
            return
        saved = self.sample_archive is not None
        self.pairs.clear()
        self.sample_archive = None
        self.invalidate()
        self.refresh_coverage()
        self.refresh_sample_width()
        self.calibration_status.set('本轮列表已清空，原图仍在采样目录。' if saved else
                                    '请采不同的棋盘姿态，确保左右相机都能看到整块棋盘。')

    def refresh_coverage(self):
        progress = np.minimum(coverage(self.pairs) / COVERAGE_TARGETS, 1)
        readings = ['   '.join(f'{name} {value:.0%}' for name, value in zip(COVERAGE_NAMES, side))
                    for side in progress]
        side, metric = np.unravel_index(progress.argmin(), progress.shape)
        tip = ('各项已达到采样参考值。请继续用独立棋盘图验收。' if progress[side, metric] >= 1
               else f'下一对优先补{"左" if side == 0 else "右"}画面：{COVERAGE_TIPS[metric]}，两边都要看全。')
        self.coverage_status.set(f'左  {readings[0]}\n右  {readings[1]}\n{tip}')

    def show_sampling_guide(self):
        if self.sampling_guide is None or not self.sampling_guide.window.winfo_exists():
            self.sampling_guide = SamplingGuide(self.root, len(self.pairs), self.sample_widths)
        self.sampling_guide.window.lift()

    def refresh_sample_width(self, *, flash=False):
        self.sample_widths = tuple(board_metrics(corners)[2] for corners in self.pairs[-1]) if self.pairs else None
        message, short = '', ()
        if self.sample_widths is not None:
            left, right = self.sample_widths
            short = narrow_sides(self.sample_widths)
            result = f' · {"、".join(short)}不足 1/3，近拍请再靠近' if short else ' · 左右均达到 1/3'
            message = f'实拍第 {len(self.pairs)} 对 · 角点宽度 左 {left:.1%} / 右 {right:.1%}{result}'
        self.review_page.last_sample.configure(text=message, foreground='#a34713' if short else '#17663c')
        if self.sampling_guide is not None and self.sampling_guide.window.winfo_exists():
            self.sampling_guide.set_capture(len(self.pairs), self.sample_widths, flash=flash)

    def capture_board(self):
        frames = self.fresh_pair()
        if frames is None or self.future is not None:
            return
        self.calibration_status.set('正在检测角点并保存左右原图…')

        def save_pair(result):
            pair, self.sample_archive = result
            self.pairs.append(pair)
            self.invalidate()
            self.refresh_coverage()
            self.refresh_sample_width(flash=True)
            self.refresh_inspector(stage=0, latest=True)
            left = max(0, MIN_PAIRS - len(self.pairs))
            message = f'还需至少 {left} 对才能计算内参。' if left else '可点「计算左右内参」。'
            self.calibration_status.set(f'已保存第 {len(self.pairs)} 对原图。{message}')

        self.submit(capture_sample, save_pair, frames, tuple(self.pairs), self.sample_archive,
                    len(self.pairs) + 1, self.device_ids)

    def restore_samples(self):
        if self.pairs or self.future is not None:
            return
        initial = ARCHIVE_ROOT if ARCHIVE_ROOT.is_dir() else ARCHIVE_ROOT.parent
        name = filedialog.askdirectory(parent=self.root, title='选择双目采样文件夹', initialdir=initial)
        if not name:
            return
        archive = Path(name)

        def show(result):
            pairs, identifiers = result
            if self.rig is not None and self.fit_source is not None:
                if dataset_source(archive, pairs) != self.fit_source:
                    self.calibration_status.set('这个采样目录与标定文件记录的来源不一致。')
                    return
                self.pairs, self.sample_archive = pairs, archive
                self.refresh_coverage()
                self.refresh_sample_width()
                self.refresh_inspector()
                self.calibration_status.set(f'已关联标定来源，共 {len(pairs)} 对。')
                return
            self.pairs = pairs
            self.sample_archive = archive
            if identifiers != self.device_ids:
                self.measured_baseline = None
            self.device_ids = identifiers
            self.invalidate()
            self.refresh_coverage()
            self.refresh_sample_width()
            self.calibration_status.set(f'已载入 {len(pairs)} 对。保持相机位置不变即可继续采集。')

        self.submit(load_sample_session, show, archive, self.device_ids if self.cameras else ())

    def show_inspector(self):
        if self.inspector is None or not self.inspector.window.winfo_exists():
            self.inspector = StereoInspector(self, image_for_tk)
        self.inspector.window.lift()

    def open_review_sample(self, index, stage):
        self.show_inspector()
        self.inspector.refresh(stage=stage, sample_index=index)

    def refresh_review_page(self, _event=None):
        if self.pages.select() == str(self.review):
            self.review_page.refresh()

    def refresh_inspector(self, *, stage=None, latest=False):
        self.refresh_verdict_overview()
        if self.inspector is not None and self.inspector.window.winfo_exists():
            self.inspector.refresh(stage=stage, latest=latest)

    def refresh_verdict_overview(self):
        if self.lens_models is not None:
            lens_rms = tuple(model.rms_px for model in self.lens_models)
        else:
            lens_rms = self.rig.lens_rms if self.rig is not None else None
        self.intrinsics_result.set(f'左 RMS  {lens_rms[0]:.3f} px\n右 RMS  {lens_rms[1]:.3f} px'
                                   if lens_rms is not None else '')
        if self.relative_pose is not None:
            _, _, _, translation, rms = self.relative_pose
            baseline = np.linalg.norm(translation)
        elif self.rig is not None:
            rms, baseline = self.rig.rms, self.rig.baseline
        else:
            rms = baseline = None
        self.extrinsics_result.set(f'双目 RMS  {rms:.3f} px\n基线  {baseline:.1f} mm' if rms is not None else '')
        independent_pair = self.acceptance_sample[1] if self.acceptance_sample is not None else None
        verdict, detail = round_verdict(self.pairs, self.rig, independent_pair, self.measured_baseline)
        self.round_status.configure(text=verdict, foreground=verdict_color(verdict))
        self.round_detail.configure(text=detail)
        source = self.fit_source
        provenance = ''
        if source is not None:
            count = source['pairs']
            provenance = f'采样来源  {source["dataset"]}\n{count - 1} 对拟合，1 对留出。'
        elif self.rig is not None:
            provenance = '采样来源  旧标定文件未记录。'
        if self.calibration_path is not None:
            provenance += f'\n标定文件  {self.calibration_path.name}'
        self.source_status.set(provenance.strip())
        self.precision_button.configure(state='normal' if self.rig is not None else 'disabled')
        self.refresh_use_recommendation()
        self.refresh_review_page()

    def refresh_use_recommendation(self):
        if self.rig is None:
            self.use_recommendation.set('')
            return
        verdict = str(self.round_status['text'])
        summary = precision_summary(self.depth_measurements)
        tolerance = self.depth_tolerance
        if verdict.startswith('未通过'):
            advice = '当前不推荐使用，先处理验收失败项。'
        elif summary is not None and tolerance is not None and summary[1] > tolerance:
            advice = '已测距离存在超差，不建议用于该精度要求。'
        elif not verdict.startswith('通过'):
            advice = '可试拍，整轮验收待完成。'
        elif summary is None or tolerance is None:
            advice = '可试拍，待按毫米误差要求验证。'
        else:
            advice = '推荐用于已测试距离及设定的误差要求。'
        accuracy = '测深精度  暂无已知距离实测。'
        if summary is not None:
            accuracy = f'测深实测  {len(self.depth_measurements)} 次 · RMSE {summary[0]:.1f} mm · 最大偏差 {summary[1]:.1f} mm'
        self.use_recommendation.set(f'使用建议  {advice}\n{accuracy}')

    def show_precision(self):
        if self.rig is None:
            return
        if self.precision_window is None or not self.precision_window.window.winfo_exists():
            self.precision_window = StereoPrecision(self, image_for_tk)
        self.precision_window.window.lift()

    def show_intro(self):
        if self.intro is None or not self.intro.window.winfo_exists():
            try:
                self.intro = IntroVideo(self.root, INTRO_VIDEO, image_for_tk)
            except ValueError as error:
                messagebox.showerror('软件介绍视频', str(error), parent=self.root)
                return
        self.intro.window.lift()

    def show_comparison(self):
        if self.comparison is None or not self.comparison.window.winfo_exists():
            self.comparison = CameraComparison(self, image_for_tk)
        self.comparison.window.lift()

    def capture_comparison(self, comparison, device):
        if self.live or self.future is not None:
            comparison.status.configure(text='请先停止实时点云，或等当前采集完成。')
            return
        limits = self.depth_limits()
        if limits is None:
            comparison.status.configure(text=self.result_status.get())
            return
        if device == STEREO:
            frames = self.fresh_pair()
            if self.rig is None or frames is None:
                comparison.status.configure(text='双目拍摄需要载入标定参数，并看到左右实时画面。')
                return
            function, args = capture_stereo, (self.rig, frames, limits)
        else:
            function, args = capture_gemini, (limits,)
        comparison.busy(True)
        comparison.status.configure(text=f'正在拍摄 {device}，请保持棋盘和手机不动…')

        def done(result):
            if comparison.window.winfo_exists():
                comparison.show_shot(device, result)

        def failed(error):
            if comparison.window.winfo_exists():
                comparison.busy(False)
                comparison.status.configure(text=str(error))

        self.submit(lambda: complete_shot(function(*args)), done, on_error=failed)

    def capture_precision_scene(self, tester):
        frames = self.fresh_pair()
        if self.rig is None or frames is None or self.future is not None or self.live:
            tester.status.configure(text='需要两路实时画面。请等当前任务完成或先停止实时点云。')
            return
        limits = self.depth_limits()
        if limits is None:
            tester.status.configure(text=self.result_status.get())
            return
        tester.capture.configure(state='disabled')
        tester.record_button.configure(state='disabled')
        tester.scene = tester.selection = None
        tester.status.configure(text='正在生成测试图…')

        def update(result=None, error=None):
            if not tester.window.winfo_exists():
                return
            tester.capture.configure(state='normal')
            if error is not None:
                tester.status.configure(text=f'无法生成测试图。{error}')
            else:
                tester.set_scene(result)

        self.submit(reconstruct, update, self.rig, frames, limits,
                    on_error=lambda error: update(error=error))

    def show_samples(self):
        archive = self.sample_archive
        if archive is None:
            return
        window = tk.Toplevel(self.root)
        window.title('双目采样记录')
        section = ttk.Frame(window, padding=12)
        section.pack(fill='both', expand=True)
        table = ttk.Treeview(section, columns=('id', 'left', 'right', 'tilt', 'rms', 'p95'),
                             show='headings', height=12, selectmode='browse')
        for key, label, width in zip(table['columns'],
                                     ('序号', '左图宽度', '右图宽度', '倾斜指标 左 / 右',
                                      '纵向 RMS (px)', '纵向 P95 (px)'), (55, 100, 100, 124, 110, 110)):
            table.heading(key, text=label)
            table.column(key, width=width, anchor='center')
        table.grid(row=0, column=0, columnspan=2, sticky='nsew')
        scrollbar = ttk.Scrollbar(section, orient='vertical', command=table.yview)
        scrollbar.grid(row=0, column=2, sticky='ns')
        table.configure(yscrollcommand=scrollbar.set)
        section.rowconfigure(0, weight=1)
        section.columnconfigure(0, weight=1)
        for index, pair in enumerate(self.pairs, 1):
            left, right = (board_metrics(corners) for corners in pair)
            error = ('—', '—')
            if self.rig is not None:
                rig = self.rig
                try:
                    values = vertical_alignment(pair, rig.matrices, rig.distortions,
                                                rig.rectifications, rig.projections)
                    error = tuple(f'{value:.2f}' for value in values)
                except (ValueError, cv2.error):
                    error = ('无效', '无效')
            table.insert('', 'end', iid=f'{index:03}', values=(
                index, f'{left[2]:.0%}', f'{right[2]:.0%}', f'{left[3]:.2f} / {right[3]:.2f}', *error))

        def open_images():
            path = archive / table.selection()[0] if table.selection() else archive
            try:
                os.startfile(path)
            except OSError as error:
                location.set(f'打不开原图目录。{error}')

        ttk.Button(section, text='打开所选原图目录', command=open_images).grid(row=1, column=0, sticky='w', pady=8)
        location = tk.StringVar(master=window, value=str(archive))
        ttk.Label(section, textvariable=location, wraplength=610).grid(row=2, column=0, columnspan=3, sticky='w')

    def calibrate_intrinsics(self):
        if len(self.pairs) < MIN_PAIRS or self.future is not None:
            return
        self.invalidate()
        self.calibration_status.set('正在分别用左右棋盘图计算单目内参与畸变…')

        def show(models):
            self.lens_models = models
            self.calibration_status.set('可点「分步看图」查看去畸变效果。')
            self.refresh_inspector(stage=1)

        self.submit(fit_intrinsics, show, tuple(self.pairs))

    def calculate(self):
        if self.lens_models is None or self.future is not None:
            return
        self.calibration_status.set('正在固定内参计算双目相对姿态…')
        held_out = self.pairs[-1]
        lens_rms = tuple(model.rms_px for model in self.lens_models)

        def show(relative):
            self.relative_pose = relative
            self.refresh_inspector(stage=2)

            def rectify():
                return build_rig(*relative, lens_rms, test_pair=held_out)

            def ready(rig):
                self.fit_source = dataset_source(self.sample_archive, self.pairs)
                self.show_calibration(rig)

            self.submit(rectify, ready,
                        on_error=lambda error: self.calibration_status.set(f'外参已算出，但生成校正参数失败。{error}'))

        self.submit(fit_relative_pose, show, tuple(self.pairs), self.lens_models)

    def show_calibration(self, rig):
        self.rig = rig
        self.calibration_status.set('')
        quality = f'基线 {rig.baseline:.1f} mm · 留出棋盘校正后的纵向 RMS {rig.vertical_error:.2f} px'
        if rig.vertical_error > 2:
            quality += '。左右同名点的行偏差偏大，先检查相机固定和棋盘采样。'
        self.stereo_quality.set(quality)
        self.result_status.set('放置有纹理的静物，点击「拍一对并生成 3D」。')
        self.acceptance_status.set('请换一个棋盘位置或倾角，停稳后点击「验收双目标定」。')
        self.pages.select(self.setup)
        self.refresh_inspector()

    def accept_calibration(self):
        frames = self.fresh_pair()
        if frames is None or self.rig is None or self.future is not None:
            return
        self.acceptance_status.set('正在检测新拍棋盘，检查左右角点是否对到同一行…')

        def show(result):
            pair, (rms, p95, passed), visible = result
            self.acceptance_sample = (frames, pair)
            summary = (f'纵向 RMS {rms:.2f} px · 95% 的角点纵向偏差不超过约 {p95:.2f} px'
                       f'（阈值 {ACCEPTANCE_RMS_PX:g} / {ACCEPTANCE_P95_PX:g} px）。'
                       f'左右图都可见的角点 {visible}/{len(pair[0])}。')
            if passed:
                message = '校正验收通过。可到「彩色、深度与点云」用已知距离的静物验证。'
            else:
                message = '校正验收未通过。棋盘停稳后换个姿态复测，仍超出阈值时建议重新标定。'
            self.acceptance_status.set(f'{message}\n{summary}')
            self.show_inspector()
            self.refresh_inspector(stage=3, latest=True)

        def show_error(error):
            self.acceptance_status.set(f'没有得到验收结果。{error}')
            self.pages.select(self.review)

        self.submit(check_calibration_pair, show, self.rig, frames, tuple(self.pairs), on_error=show_error)

    def check_baseline(self):
        frames = self.fresh_pair()
        rig = self.rig
        if frames is None or rig is None or self.future is not None:
            return
        self.baseline_status.set('正在分别用左右图估算同一块棋盘的姿态…')

        def show(result):
            baseline, left_error, right_error = result
            self.baseline_status.set(
                f'单对基线 {baseline:.1f} mm（{baseline / SQUARE_MM:.2f} 格），'
                f'整轮基线 {rig.baseline:.1f} mm（{rig.baseline / SQUARE_MM:.2f} 格）。\n'
                f'单对姿态拟合 RMS：左 {left_error:.2f} px、右 {right_error:.2f} px。'
                '可换一个姿态再测，对照基线是否稳定。')

        self.submit(diagnose_baseline, show, rig, frames,
                    on_error=lambda error: self.baseline_status.set(f'未得到单对基线。{error}'))

    def save_calibration(self):
        name = filedialog.asksaveasfilename(parent=self.root, defaultextension='.json',
                                             initialfile='双目标定.json', filetypes=[('标定参数','*.json')])
        if name:
            report = {'source': self.fit_source, 'measured_baseline_mm': self.measured_baseline,
                      'depth_tolerance_mm': self.depth_tolerance, 'depth_measurements_mm': self.depth_measurements}
            if self.acceptance_sample is not None:
                report['acceptance_corners'] = [corners.tolist() for corners in self.acceptance_sample[1]]
            try:
                save_stereo_calibration(name, self.rig, self.device_ids, report=report)
            except (OSError, ValueError) as error:
                self.calibration_status.set(str(error))
            else:
                self.calibration_path = Path(name)
                self.refresh_verdict_overview()
                self.calibration_status.set(f'已保存双目标定。保持两台相机的相对位置和镜头设置即可复用。')

    def load_calibration(self):
        name = filedialog.askopenfilename(parent=self.root, title='选择当前固定机架的双目标定',
                                            filetypes=[('标定参数','*.json')])
        if name:
            self.load_calibration_file(Path(name), remember=True)

    def load_calibration_file(self, path, *, remember):
        def show(result):
            rig, source, archive, pairs, baseline, acceptance, tolerance, measurements = result
            self.invalidate()
            if pairs is not None:
                self.pairs, self.sample_archive = pairs, archive
            elif source is not None and dataset_source(self.sample_archive, self.pairs) != source:
                self.pairs, self.sample_archive = [], None
            self.fit_source = source
            self.calibration_path = path
            self.measured_baseline = baseline
            self.acceptance_sample = acceptance
            self.depth_tolerance, self.depth_measurements = tolerance, measurements
            self.refresh_coverage()
            self.refresh_sample_width()
            self.show_calibration(rig)
            if acceptance is not None:
                self.acceptance_status.set('已载入独立验收角点，可在逐对验收查看。')
            if remember:
                try:
                    remember_calibration(path)
                except OSError:
                    self.calibration_status.set('标定已载入，但无法记为下次启动的默认文件。')
            else:
                self.calibration_status.set('已自动载入默认标定。')

        def failed(error):
            prefix = '未能载入标定' if remember else '未能载入默认标定'
            self.calibration_status.set(f'{prefix}。{error}')

        self.submit(read_stereo_record, show, path, self.device_ids, on_error=failed)

    def depth_limits(self):
        try:
            limits = (float(self.near_limit.get()), float(self.far_limit.get()))
        except ValueError:
            limits = ()
        if not limits or not np.isfinite(limits).all() or not 0 < limits[0] < limits[1]:
            self.result_status.set('请输入有效的近端和远端距离，单位是 mm，远端须大于近端。')
            return None
        return limits

    def compute_scene(self):
        frames = self.fresh_pair()
        if frames is None or self.rig is None or self.future is not None or self.live:
            return
        limits = self.depth_limits()
        if limits is None:
            return
        self.scene = None
        self.cloud = None
        self.cloud_controls.pack_forget()
        for label in self.labels:
            label.configure(image='', text='正在计算')
        self.result_status.set('正在校正、匹配视差和生成点云…')
        self.submit(reconstruct, self.set_scene, self.rig, frames, limits)

    def set_scene(self, scene):
        self.scene = scene
        self.depth_image, self.near, self.far = depth_preview(scene)
        xyz = scene.xyz[scene.valid]
        colors = scene.color[scene.valid]
        step = max(1, (len(xyz) + 24999) // 25000)
        self.cloud = (xyz[::step], colors[::step])
        if not self.live or self.cloud_view.center is None:
            self.cloud_view.fit(self.cloud[0])
        self.show_scene()

    def toggle_live(self):
        if self.live:
            self.stop_live()
            return
        if self.rig is None or self.future is not None or self.fresh_pair() is None:
            return
        limits = self.depth_limits()
        if limits is None:
            return
        self.live = True
        self.live_generation += 1
        self.live_limits = limits
        self.live_last_pair = None
        self.live_previous_update = None
        self.live_fps = 0.
        self.live_next = 0.
        self.live_message = '正在计算第一对实时画面…'
        self.scene = self.cloud = None
        self.cloud_view.center = None
        for label in self.live_labels:
            label.configure(image='', text='等待实时画面')
        self.live_button.configure(text='停止实时')
        self.views.select(self.live_tab)
        self.result_status.set(self.live_message)

    def stop_live(self):
        if not self.live:
            return
        self.live = False
        self.live_generation += 1
        self.live_button.configure(text='实时彩色＋点云')
        if self.scene is not None:
            self.show_scene()
        else:
            self.result_status.set('实时已停止。')

    def update_live(self, frames):
        if frames is None:
            self.live_message = '等待两台相机的新画面，保留上一帧。'
            self.result_status.set(self.live_message)
            self.live_previous_update = None
            return
        now = monotonic()
        if self.future is not None or now < self.live_next:
            return
        if self.live_last_pair is not None and any(old is new for old, new in zip(self.live_last_pair, frames)):
            return
        self.live_last_pair = frames
        self.live_next = now + .15
        generation = self.live_generation

        def show(scene):
            if not self.live or generation != self.live_generation:
                return
            completed = monotonic()
            if self.live_previous_update is not None:
                rate = 1 / max(.001, completed - self.live_previous_update)
                self.live_fps = rate if not self.live_fps else .7 * self.live_fps + .3 * rate
            self.live_previous_update = completed
            rate_text = f'{self.live_fps:.1f} 次/秒' if self.live_fps else '统计刷新频率中'
            valid = np.count_nonzero(scene.valid)
            self.live_message = f'实时 · {rate_text} · {valid:,} 个有效点（{valid / scene.valid.size:.1%}）'
            if valid < 100:
                self.live_message += ' · 可靠匹配太少，请让有纹理的静物处于共同视野内。'
            self.set_scene(scene)

        def failed(error):
            if self.live and generation == self.live_generation:
                self.live_message = f'这帧计算失败。{error}'
                self.result_status.set(self.live_message)
                self.live_previous_update = None

        self.submit(lambda rig, images, limits: reconstruct(rig, images, limits, allow_sparse=True),
                    show, self.rig, frames, self.live_limits, on_error=failed)

    def show_scene(self):
        if self.scene is None:
            return
        index = self.views.index('current')
        cloud_tab = index == 2 or self.views.select() == str(self.live_tab)
        if cloud_tab:
            if not self.cloud_controls.winfo_manager():
                self.cloud_controls.pack(fill='x', pady=(6, 0))
        else:
            self.cloud_controls.pack_forget()
        valid = np.count_nonzero(self.scene.valid)
        if self.views.select() == str(self.live_tab):
            color = cv2.resize(self.scene.color, (374, 210), interpolation=cv2.INTER_AREA)
            cloud = self.render_cloud(374, 210)
            self.live_photos = [image_for_tk(image) for image in (color, cloud)]
            for label, photo in zip(self.live_labels, self.live_photos):
                label.configure(image=photo, text='')
            self.result_status.set(self.live_message if self.live else f'实时已停止。最后一帧有 {valid:,} 个有效点。')
            return
        if index == 0:
            frame = self.scene.color
            self.result_status.set('彩色图使用双目校正后的左图，与深度图像素对齐。')
        elif index == 1:
            frame = self.depth_image
            coverage = valid / self.scene.valid.size
            summary = (f'有效覆盖 {coverage:.1%}，搜索近端 {self.scene.search_near_mm:.0f} mm。'
                       f'红端约 {self.near:.0f} mm，蓝端约 {self.far:.0f} mm。黑色无有效深度。'
                       if valid else '这帧没有有效深度。')
            self.result_status.set(summary)
        else:
            frame = self.render_cloud()
            self.result_status.set(f'共 {valid:,} 个有效点。坐标单位为 mm。')
        self.view_photo = image_for_tk(cv2.resize(frame, (660, 371), interpolation=cv2.INTER_AREA))
        self.labels[index].configure(image=self.view_photo, text='')

    def render_cloud(self, width=660, height=371):
        return self.cloud_view.render(*self.cloud, width, height)

    def start_cloud_drag(self, event):
        self.cloud_drag = (event.x, event.y)

    def drag_cloud(self, event):
        if self.cloud_drag is None or self.scene is None:
            return
        x, y = self.cloud_drag
        self.cloud_drag = (event.x, event.y)
        self.cloud_view.rotate(event.x - x, event.y - y)
        self.show_scene()

    def end_cloud_drag(self, _event):
        self.cloud_drag = None

    def zoom_cloud(self, event):
        if self.scene is not None:
            self.cloud_view.magnify(event.delta / 120)
            self.show_scene()

    def reset_cloud_view(self, _event=None):
        self.cloud_drag = None
        self.cloud_view.reset()
        if self.scene is not None:
            self.cloud_view.fit(self.cloud[0])
            self.show_scene()

    def read_depth(self, event):
        if self.scene is None:
            return
        u = int(event.x * SIZE[0] / max(1, event.widget.winfo_width()))
        v = int(event.y * SIZE[1] / max(1, event.widget.winfo_height()))
        if 0 <= u < SIZE[0] and 0 <= v < SIZE[1]:
            distance = self.scene.depth[v, u]
            self.result_status.set(f'像素 ({u}, {v}) 的 Z 深度为 {distance:.1f} mm' if np.isfinite(distance)
                                   else f'像素 ({u}, {v}) 没有可靠深度。')

    def export_scene(self):
        scene = self.scene
        name = filedialog.asksaveasfilename(parent=self.root, defaultextension='.ply',
                                             initialfile='双目彩色点云.ply', filetypes=[('PLY 点云','*.ply')])
        if name:
            try:
                save_ply(name, scene)
            except OSError as error:
                self.result_status.set(str(error))
            else:
                self.result_status.set(f'已导出 {name}')

    def close(self):
        if self.sampling_guide is not None and self.sampling_guide.window.winfo_exists():
            self.sampling_guide.close()
        for timer in (self.connect_timer, self.tick_timer, self.poll_timer):
            if timer is not None:
                self.root.after_cancel(timer)
        for camera in self.cameras:
            camera.close()
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == '__main__':
    window = tk.Tk()
    StereoWorkbench(window)
    window.mainloop()
