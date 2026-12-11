"""Per-pair results and the overall verdict for a stereo calibration round."""

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from fixed_stereo import ACCEPTANCE_P95_PX, ACCEPTANCE_RMS_PX
from monocular import GRID, MIN_VIEWS, VERIFICATION_RMS_LIMIT
from stereo_inspector import (
    BASELINE_TOLERANCE_FRACTION, BASELINE_TOLERANCE_MM, STAGES, render_stage, verdict_color,
)
from stereo_samples import COVERAGE_TARGETS


def check_stage(stage, pair, models, relative, rig, *, measured_baseline=None):
    ready = (True, models is not None or rig is not None,
             relative is not None or rig is not None, rig is not None)
    if not ready[stage]:
        return '待计算', '完成对应的标定步骤后可查看这项。'
    try:
        _, status, detail = render_stage(stage, None, pair, models, relative, rig,
                                         independent=True, measured_baseline=measured_baseline,
                                         sample_only=True)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return '未通过', '角点或参数异常，无法完成这项检查。'
    if status.startswith('未通过'):
        return '未通过', f'{status}。{detail}'
    if status.startswith('通过') or status.startswith('极线达标'):
        return '通过', detail
    return '待检查', detail


def round_verdict(pairs, rig, independent_pair, measured_baseline):
    if rig is None:
        return '待完成标定', '先计算左右内参，再计算双目 R、t。'
    if not pairs:
        return '待载入采样', '标定参数已载入。整轮采样覆盖需要原始采样记录。'
    _, coverage, _ = render_stage(0, None, pairs[-1], samples=pairs)
    if independent_pair is not None:
        checks = [check_stage(stage, independent_pair, None, None, rig, measured_baseline=measured_baseline)
                  for stage in (1, 2, 3)]
        failed = [name for name, (result, _) in zip(STAGES[1:], checks) if result == '未通过']
        if failed:
            return '未通过整轮验收', f'独立验收未通过：{"、".join(failed)}。具体原因见「逐对验收」。'
    if not coverage.startswith('通过'):
        return '未通过整轮验收', '整轮采样覆盖不足。根据采样区提示补拍后重新计算。'
    if independent_pair is None:
        return '待独立验收', '已有标定参数。请用一对新棋盘图验收，逐对结果可在「逐对验收」查看。'
    if measured_baseline is None:
        return '待核对实物基线', '独立图的内参、极线和校正达标。请在「分步看图」输入实测基线。'
    return '通过整轮验收', '整轮采样覆盖达标，且独立图的内参、外参与校正检查通过。'


class StereoReview:
    def __init__(self, parent, owner):
        self.owner = owner
        self.standards_window = None
        heading = ttk.Frame(parent)
        heading.pack(fill='x')
        ttk.Label(heading, text='逐对验收', font=('Microsoft YaHei UI', 15, 'bold')).pack(side='left')
        ttk.Button(heading, text='查看判定标准', command=self.show_standards).pack(side='right')
        summary = ttk.Frame(parent, padding=(10, 8), style='Stereo.Card.TFrame')
        summary.pack(fill='x', pady=(6, 5))
        self.overall = ttk.Label(summary, style='Stereo.Card.TLabel', font=('Microsoft YaHei UI', 11, 'bold'))
        self.overall.pack(anchor='w')
        self.tally = ttk.Label(summary, style='Stereo.Card.TLabel')
        self.tally.pack(anchor='w', pady=(3, 0))
        ttk.Label(parent, text='点结果看数值，点编号看原图。整轮结论使用独立验收图。').pack(anchor='w', pady=(0, 6))
        headers = ttk.Frame(parent)
        headers.pack(fill='x', padx=(0, 18))
        for column, label in enumerate(('棋盘图对', *STAGES, '本对汇总')):
            headers.columnconfigure(column, weight=1, uniform='review')
            ttk.Label(headers, text=label, anchor='center', font=('Microsoft YaHei UI', 10, 'bold')
                      ).grid(row=0, column=column, sticky='ew', pady=(0, 3))
        viewport = ttk.Frame(parent)
        viewport.pack(fill='both', expand=True)
        self.canvas = tk.Canvas(viewport, highlightthickness=0, bg='#F4F7FA', height=300)
        scrollbar = ttk.Scrollbar(viewport, orient='vertical', command=self.canvas.yview)
        scrollbar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.body = ttk.Frame(self.canvas, style='Stereo.Card.TFrame')
        self.content = self.canvas.create_window((0, 0), window=self.body, anchor='nw')
        self.canvas.bind('<Configure>', lambda event: self.canvas.itemconfigure(self.content, width=event.width))
        self.body.bind('<Configure>', lambda _: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<MouseWheel>', self.scroll)
        self.body.bind('<MouseWheel>', self.scroll)
        for column in range(6):
            self.body.columnconfigure(column, weight=1, uniform='review')
        self.detail = ttk.Label(parent, wraplength=765, justify='left')
        self.detail.pack(fill='x', pady=(8, 2))
        self.last_sample = ttk.Label(parent, wraplength=765, justify='left')
        self.last_sample.pack(fill='x', pady=(3, 0))
        ttk.Label(parent, textvariable=owner.acceptance_status, wraplength=765, justify='left'
                  ).pack(fill='x', pady=(3, 0))

    def scroll(self, event):
        self.canvas.yview_scroll(-int(event.delta / 120), 'units')

    def refresh(self):
        owner = self.owner
        verdict = str(owner.round_status['text'])
        self.overall.configure(text=f'整轮结论  {verdict}', foreground=verdict_color(verdict))
        for widget in self.body.winfo_children():
            widget.destroy()
        if owner.pairs:
            self.detail.configure(text='第 1 项检查本对角点是否齐全，整轮采样覆盖请看首页。')
        else:
            self.detail.configure(text='采集或载入棋盘图后，这里会列出每一对的四项检查。')
        fitted = owner.lens_models is not None or owner.rig is not None
        observations = []
        for index, pair in enumerate(owner.pairs):
            role = '采样'
            if fitted:
                role = '留出' if index == len(owner.pairs) - 1 else '拟合'
            observations.append((f'{index+1:02d}  {role}', pair))
        if owner.acceptance_sample is not None:
            observations.append(('独立验收', owner.acceptance_sample[1]))
        totals = dict.fromkeys(('通过', '未通过', '待检查'), 0)
        for index, (role, pair) in enumerate(observations):
            checks = [check_stage(stage, pair, owner.lens_models, owner.relative_pose, owner.rig,
                                  measured_baseline=owner.measured_baseline) for stage in range(4)]
            failed = [stage for stage, (status, _) in enumerate(checks) if status == '未通过']
            pending = [stage for stage, (status, _) in enumerate(checks) if status != '通过']
            verdict = '未通过' if failed else '待检查' if pending else '通过'
            if index < len(owner.pairs):
                totals[verdict] += 1
            first = (failed or pending or [0])[0]
            button = ttk.Button(self.body, text=role,
                                command=lambda row=index, stage=first: owner.open_review_sample(row, stage))
            button.grid(row=index, column=0, padx=4, pady=2, sticky='ew')
            button.bind('<MouseWheel>', self.scroll)
            for column, (status, details) in enumerate(checks, 1):
                self.result_cell(index, column, status, f'{role} · {STAGES[column-1]}\n{details}')
            summary = '、'.join(STAGES[stage] for stage in failed or pending)
            self.result_cell(index, 5, verdict, f'{role} · {verdict}' + (f'：{summary}' if summary else ' · 四项达标'))
        self.tally.configure(text=f'采样与留出图共 {len(owner.pairs)} 对'
                                  f'   ·   四项通过 {totals["通过"]} 对'
                                  f'   ·   未通过 {totals["未通过"]} 对'
                                  f'   ·   待检查 {totals["待检查"]} 对')
        self.canvas.yview_moveto(0)

    def show_standards(self):
        if self.standards_window is not None and self.standards_window.winfo_exists():
            self.standards_window.lift()
            return
        window = self.standards_window = tk.Toplevel(self.owner.root)
        window.title('双目标定 · 判定标准')
        window.transient(self.owner.root)
        window.minsize(610, 390)
        content = ttk.Frame(window, padding=16)
        content.pack(fill='both', expand=True)
        ttk.Label(content, text='通过和未通过怎么判', font=('Microsoft YaHei UI', 15, 'bold')).pack(anchor='w')
        count = GRID[0] * GRID[1]
        horizontal, vertical, width, tilt = COVERAGE_TARGETS
        rms, p95 = ACCEPTANCE_RMS_PX, ACCEPTANCE_P95_PX
        descriptions = (
            f'单对图要求左右各有 {count}/{count} 个棋盘角点。整轮至少 {MIN_VIEWS + 1} 对，'
            f'每台相机的棋盘中心横向跨度 ≥ {horizontal:.0%}、纵向跨度 ≥ {vertical:.0%}，'
            f'最大角点宽度 ≥ {width:.1%}，最大倾斜指标 ≥ {tilt:.2f}。',
            f'用固定内参把本对棋盘角点重新投影到原图，左右各自的 RMS 都须 ≤ {VERIFICATION_RMS_LIMIT:.2f} px。',
            f'安装以横向偏移为主，本对极线误差 RMS ≤ {rms:g} px、P95 ≤ {p95:g} px。'
            f'填入实测基线后，计算值与实测差须 ≤ {BASELINE_TOLERANCE_MM:g} mm 与实测值 '
            f'{BASELINE_TOLERANCE_FRACTION:.0%} 中较大者。没填实测值时，本对可显示极线通过，整轮仍需核对基线。',
            f'校正后，对应角点的纵向 RMS ≤ {rms:g} px、P95 ≤ {p95:g} px，'
            f'且 {count}/{count} 个角点同时落在左右校正图内。',
        )
        for index, (stage, text) in enumerate(zip(STAGES, descriptions), 1):
            ttk.Label(content, text=f'{index}  {stage}', foreground='#0F766E',
                      font=('Microsoft YaHei UI', 10, 'bold')).pack(anchor='w', pady=(8, 2))
            ttk.Label(content, text=text, wraplength=570, justify='left').pack(anchor='w')
        ttk.Separator(content).pack(fill='x', pady=8)
        ttk.Label(content, text='整轮通过须整批采样覆盖达标、实测基线核对通过，且新拍的独立图通过第 2–4 项。'
                               '上方逐对通过数用于定位问题，P95 表示约 95% 的偏差在该值以内。',
                  wraplength=570, justify='left').pack(anchor='w')
        ttk.Button(content, text='关闭', command=window.destroy).pack(anchor='e', pady=(8, 0))

    def result_cell(self, row, column, result, detail):
        label = ttk.Label(self.body, text=result, foreground=verdict_color(result),
                          style='Stereo.Card.TLabel', anchor='center', cursor='hand2')
        label.grid(row=row, column=column, sticky='nsew', pady=2)
        label.bind('<Button-1>', lambda _: self.detail.configure(text=detail))
        label.bind('<MouseWheel>', self.scroll)
