"""Check depth in millimeters against independently measured references."""

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from stereo_record import positive_number


PREVIEW_SIZE = (600, 338)
PATCH_RADIUS = 10


def measured_depth(scene, u, v):
    height, width = scene.depth.shape
    if not PATCH_RADIUS <= u < width - PATCH_RADIUS or not PATCH_RADIUS <= v < height - PATCH_RADIUS:
        raise ValueError('选点太靠近画面边缘，请点目标表面内部。')
    area = np.s_[v-PATCH_RADIUS:v+PATCH_RADIUS+1, u-PATCH_RADIUS:u+PATCH_RADIUS+1]
    depths = scene.depth[area]
    valid = scene.valid[area] & np.isfinite(depths) & (depths > 0)
    coverage = np.mean(valid)
    if coverage < .25:
        raise ValueError(f'这块区域的有效深度只有 {coverage:.0%}。请点纹理清楚的表面。')
    return float(np.median(depths[valid])), coverage


def precision_summary(records):
    if not records:
        return None
    references, measurements = np.asarray(records).T
    errors = measurements - references
    return float(np.sqrt(np.mean(errors ** 2))), float(np.max(np.abs(errors)))


class StereoPrecision:
    def __init__(self, owner, photo_format):
        self.owner = owner
        self.photo_format = photo_format
        self.scene = None
        self.selection = None
        self.recorded = False
        self.window = tk.Toplevel(owner.root)
        self.window.title('已知距离 · 测深精度测试')
        self.window.minsize(750, 610)
        content = ttk.Frame(self.window, padding=12)
        content.pack(fill='both', expand=True)
        ttk.Label(content, text='测深精度测试', font=('Microsoft YaHei UI', 15, 'bold')).pack(anchor='w')
        ttk.Label(content, text='将有纹理的平面目标放在共同视野中，测量左相机到目标沿光轴方向的 Z 距离。'
                                '输入实测距离，拍照后点目标表面，再记录本次误差。',
                  wraplength=710, justify='left').pack(anchor='w', pady=(2, 7))
        inputs = ttk.Frame(content)
        inputs.pack(fill='x')
        self.reference = tk.StringVar(master=self.window)
        ttk.Label(inputs, text='实测 Z（mm）').pack(side='left')
        ttk.Entry(inputs, textvariable=self.reference, width=8).pack(side='left', padx=(4, 12))
        self.capture = ttk.Button(inputs, text='拍一对测试图', command=self.capture_pair)
        self.capture.pack(side='left', padx=(0, 8))
        self.record_button = ttk.Button(inputs, text='记录本次误差', command=self.record, state='disabled')
        self.record_button.pack(side='left')
        self.tolerance = tk.StringVar(master=self.window, value=f'{owner.depth_tolerance:g}'
                                      if owner.depth_tolerance is not None else '')
        ttk.Label(inputs, text='允许误差（mm，可选）').pack(side='left', padx=(12, 4))
        ttk.Entry(inputs, textvariable=self.tolerance, width=6).pack(side='left')
        ttk.Button(inputs, text='应用', command=self.apply_tolerance).pack(side='left', padx=4)
        self.preview = tk.Canvas(content, width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1],
                                 background='#142333', highlightthickness=0, cursor='crosshair')
        self.preview.pack(anchor='w', pady=(8, 2))
        self.preview.bind('<Button-1>', self.pick_point)
        self.status = ttk.Label(content, text='拍摄后在预览里点目标表面。', wraplength=710)
        self.status.pack(anchor='w', pady=(2, 5))
        result = ttk.Frame(content)
        result.pack(fill='both', expand=True)
        headings = {'index': '次数', 'ref': '实测 Z（mm）', 'measured': '软件 Z（mm）', 'error': '偏差（mm）'}
        self.table = ttk.Treeview(result, columns=tuple(headings), show='headings', height=4)
        for key, label in headings.items():
            self.table.heading(key, text=label)
            self.table.column(key, width=165 if key != 'index' else 70, anchor='center')
        self.table.tag_configure('out', foreground='#A82121')
        self.table.pack(side='left', fill='both', expand=True)
        scrollbar = ttk.Scrollbar(result, orient='vertical', command=self.table.yview)
        scrollbar.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=scrollbar.set)
        self.summary = ttk.Label(content, font=('Microsoft YaHei UI', 10, 'bold'), wraplength=710)
        self.summary.pack(anchor='w', pady=(5, 0))
        self.refresh()

    def capture_pair(self):
        self.owner.capture_precision_scene(self)

    def set_scene(self, scene):
        self.scene = scene
        self.selection = None
        self.recorded = False
        self.record_button.configure(state='disabled')
        self.preview.delete('all')
        self.photo = self.photo_format(cv2.resize(scene.color, PREVIEW_SIZE, interpolation=cv2.INTER_AREA))
        self.preview.create_image(0, 0, image=self.photo, anchor='nw')
        self.status.configure(text='请点击目标中央有纹理的平面，避开边缘。')

    def pick_point(self, event):
        if self.scene is None or self.recorded:
            return
        height, width = self.scene.depth.shape
        u = int(event.x * width / PREVIEW_SIZE[0])
        v = int(event.y * height / PREVIEW_SIZE[1])
        try:
            self.selection, coverage = measured_depth(self.scene, u, v)
        except ValueError as error:
            self.selection = None
            self.preview.delete('selection')
            self.record_button.configure(state='disabled')
            self.status.configure(text=str(error))
            return
        self.preview.delete('selection')
        self.preview.create_oval(event.x-6, event.y-6, event.x+6, event.y+6,
                                 outline='#FFE390', width=2, tags='selection')
        self.record_button.configure(state='normal')
        self.status.configure(text=f'软件 Z {self.selection:.1f} mm，取选点周围 21×21 像素中有效深度的中位数'
                                   f'（有效覆盖 {coverage:.0%}）。')

    def apply_tolerance(self):
        raw = self.tolerance.get().strip()
        tolerance = positive_number(raw)
        if raw and tolerance is None:
            self.status.configure(text='允许误差需大于 0 mm，也可以留空。')
            return False
        self.owner.depth_tolerance = tolerance
        self.refresh()
        self.owner.refresh_use_recommendation()
        return True

    def record(self):
        if self.selection is None or self.recorded:
            return
        reference = positive_number(self.reference.get())
        if reference is None:
            self.status.configure(text='请输入实际测量、且大于 0 的 Z 距离（mm）。')
            return
        if not self.apply_tolerance():
            return
        self.owner.depth_measurements.append((reference, self.selection))
        self.recorded = True
        self.record_button.configure(state='disabled')
        self.status.configure(text=f'已记录。偏差 {self.selection-reference:+.1f} mm。下一次请重新拍摄。')
        self.refresh()
        self.owner.refresh_use_recommendation()

    def refresh(self):
        records = self.owner.depth_measurements
        tolerance = self.owner.depth_tolerance
        self.table.delete(*self.table.get_children())
        for index, (reference, depth) in enumerate(records, 1):
            error = depth - reference
            tags = ('out',) if tolerance is not None and abs(error) > tolerance else ()
            row = self.table.insert('', 'end', values=(index, f'{reference:.1f}', f'{depth:.1f}', f'{error:+.1f}'), tags=tags)
            self.table.see(row)
        summary = precision_summary(records)
        text = '暂无实测记录。先放置已知距离的目标。'
        if summary is not None:
            rms, maximum = summary
            text = f'{len(records)} 次 · 测深 RMSE {rms:.1f} mm · 最大绝对偏差 {maximum:.1f} mm'
            if tolerance is not None:
                text += f' · {"已测范围达标" if maximum <= tolerance else "存在超差"}（门槛 {tolerance:g} mm）'
        self.summary.configure(text=text)
