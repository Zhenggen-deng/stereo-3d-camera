"""Animated checkerboard placements for the fixed stereo calibration workbench."""

from dataclasses import dataclass
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from stereo_samples import MIN_BOARD_WIDTH, narrow_sides


@dataclass(frozen=True)
class Placement:
    title: str
    x: float
    y: float
    width: float
    edge: str = ''
    instruction: str = ''


PLACEMENTS = (
    Placement('中等距离 · 正中', .50, .50, .32, instruction='把棋盘放在两边都看得见的位置，整块板放平。'),
    Placement('中等距离 · 偏左', .32, .50, .32, instruction='保持距离，把整块棋盘往画面左侧移。'),
    Placement('中等距离 · 偏右', .68, .50, .32, instruction='保持距离，把整块棋盘往画面右侧移。'),
    Placement('中等距离 · 偏上', .50, .29, .32, instruction='把棋盘移到画面上方，四周仍留出一圈空隙。'),
    Placement('中等距离 · 偏下', .50, .71, .32, instruction='把棋盘移到画面下方，别让任何一边出框。'),
    Placement('倾斜 · 抬左边', .49, .50, .33, '左边', '右边留在支撑面上，把整块板的左边朝镜头抬起。'),
    Placement('倾斜 · 抬右边', .51, .50, .33, '右边', '左边留在支撑面上，把整块板的右边朝镜头抬起。'),
    Placement('倾斜 · 抬远边', .53, .48, .33, '远边', '面向棋盘，靠你的一边留在支撑面上，把离你远的一边抬起。'),
    Placement('倾斜 · 抬近边', .48, .52, .33, '近边', '离你远的一边留在支撑面上，把靠你的一边抬起。'),
    Placement('偏左上 · 再抬左边', .38, .37, .33, '左边', '把棋盘移到左上区域，再抬左边。两边看全后停稳。'),
    Placement('偏右下 · 再抬近边', .61, .64, .33, '近边', '把棋盘移到右下区域，再抬近边。两边看全后停稳。'),
    Placement('近拍 · 正中偏左', .46, .50, .45, instruction='垫高棋盘，让它靠近镜头。看实拍提示，左右都争取达到三分之一。'),
    Placement('近拍 · 正中偏右', .58, .48, .46, '远边', '保持近距离，稍往右移并抬远边，仍要看全棋盘。'),
    Placement('远拍 · 补一个尺寸', .53, .55, .25, instruction='把棋盘放远一点，补一对尺寸更小的图。角点清楚就可保留。'),
    Placement('留出检查 · 新位置新倾角', .62, .35, .34, '右边', '摆一个前面没用过的姿态。若在第 15 对计算，软件留出这一对检查。'),
)

EDGES = {'远边': (0, 1), '右边': (1, 2), '近边': (2, 3), '左边': (3, 0)}
BOARD_GRID = np.float32([(col, row) for row in range(8) for col in range(11)]).reshape(-1, 1, 2)
BOARD_CORNERS = np.float32(((0, 0), (10, 0), (10, 7), (0, 7)))


def placement_corners(placement, side):
    """Normalized schematic quadrilateral for one of the two preview frames."""
    center = np.array((placement.x + (.026 if side == 0 else -.026), placement.y))
    half_width = placement.width / 2
    half_height = half_width * 7 / 10 * 16 / 9
    relative = np.array(((-half_width, -half_height), (half_width, -half_height),
                         (half_width, half_height), (-half_width, half_height)))
    if placement.edge:
        lifted = list(EDGES[placement.edge])
        resting = [index for index in range(4) if index not in lifted]
        edge_is_horizontal = placement.edge in ('远边', '近边')
        along = 0 if edge_is_horizontal else 1
        across = 1 - along
        relative[lifted, along] *= 1.20
        relative[resting, along] *= .86
        relative[lifted, across] *= .71
    return (relative + center).astype(np.float32)


class SamplingGuide:
    def __init__(self, parent, count, widths):
        self.window = tk.Toplevel(parent)
        self.window.title('双目标定 · 15 对采样动画')
        self.window.geometry('940x550')
        self.window.minsize(650, 460)
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.capture_count = count
        self.widths = widths
        self.index = min(count, len(PLACEMENTS) - 1)
        self.from_index = self.index
        self.started = 0.
        self.flash_until = 0.
        self.anim_timer = self.play_timer = None
        self.follow = tk.BooleanVar(self.window, True)
        self.title = tk.StringVar(self.window)
        self.instructions = tk.StringVar(self.window)
        self.capture_status = tk.StringVar(self.window)

        bar = ttk.Frame(self.window, padding=(14, 10))
        bar.pack(fill='x')
        ttk.Button(bar, text='上一对', command=lambda: self.navigate(-1)).pack(side='left')
        ttk.Button(bar, text='下一对', command=lambda: self.navigate(1)).pack(side='left', padx=5)
        ttk.Button(bar, text='从头播放', command=self.play).pack(side='left', padx=5)
        ttk.Button(bar, text='暂停', command=self.stop_play).pack(side='left')
        self.steps = ttk.Combobox(bar, values=[f'{i + 1:02d}  {step.title}' for i, step in enumerate(PLACEMENTS)],
                                  state='readonly', width=25)
        self.steps.pack(side='left', padx=(10, 5))
        self.steps.bind('<<ComboboxSelected>>', lambda _: self.select_manually(self.steps.current()))
        ttk.Checkbutton(bar, text='跟随实拍', variable=self.follow, command=self.follow_capture).pack(side='left')
        ttk.Label(self.window, textvariable=self.title, font=('Microsoft YaHei UI', 17, 'bold')
                  ).pack(anchor='w', padx=16)
        self.canvas = tk.Canvas(self.window, bg='#14212d', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=14, pady=(8, 6))
        self.canvas.bind('<Configure>', lambda _: self.queue_draw())
        ttk.Label(self.window, textvariable=self.instructions, wraplength=620).pack(anchor='w', padx=16)
        ttk.Label(self.window, text='两边都看全，停稳后点主窗口「采一对棋盘图」。相机保持固定。',
                  foreground='#43576b').pack(anchor='w', padx=16, pady=(4, 0))
        self.sample_label = ttk.Label(self.window, textvariable=self.capture_status, wraplength=620)
        self.sample_label.pack(anchor='w', padx=16, pady=(5, 12))
        self.set_capture(count, widths)
        self.show(self.index)

    def set_capture(self, count, widths, *, flash=False):
        self.capture_count = count
        self.widths = widths
        short = narrow_sides(widths) if widths is not None else ()
        self.flash_until = time.monotonic() + 2.2 if flash and short else 0.
        if widths is None:
            self.capture_status.set('尚无实拍样本。上方棋盘是摆放示例。')
        else:
            left, right = widths
            result = (f'{"、".join(short)}不足 1/3。需要近拍时，把棋盘再靠近两台相机。'
                      if short else '左右均达到 1/3。')
            self.capture_status.set(f'实拍第 {count} 对 · 角点宽度 左 {left:.1%} / 右 {right:.1%}。{result}')
        self.sample_label.configure(foreground='#a34713' if short else '#17663c')
        self.follow_capture()
        self.queue_draw()

    def follow_capture(self):
        if self.follow.get():
            self.stop_play()
            self.show(min(self.capture_count, len(PLACEMENTS) - 1))

    def select_manually(self, index):
        self.stop_play()
        self.follow.set(False)
        self.show(index)

    def navigate(self, step):
        self.select_manually(max(0, min(self.index + step, len(PLACEMENTS) - 1)))

    def show(self, index):
        if self.index != index:
            self.from_index, self.index = self.index, index
            self.started = time.monotonic()
        placement = PLACEMENTS[index]
        self.steps.current(index)
        self.title.set(f'第 {index + 1} / {len(PLACEMENTS)} 对   {placement.title}')
        self.instructions.set(placement.instruction)
        self.queue_draw()

    def play(self):
        self.stop_play()
        self.follow.set(False)
        self.show(0)
        self.play_timer = self.window.after(2500, self.advance)

    def advance(self):
        self.play_timer = None
        if self.index + 1 < len(PLACEMENTS):
            self.show(self.index + 1)
            self.play_timer = self.window.after(2500, self.advance)

    def stop_play(self):
        if self.play_timer is not None:
            self.window.after_cancel(self.play_timer)
            self.play_timer = None

    def queue_draw(self):
        if self.anim_timer is not None:
            self.window.after_cancel(self.anim_timer)
        self.anim_timer = None
        self.draw()

    def draw(self):
        now = time.monotonic()
        progress = min(1., (now - self.started) / .65)
        mix = 1 - (1 - progress)**3
        height, width = self.canvas.winfo_height(), self.canvas.winfo_width()
        self.canvas.delete('all')
        if min(height, width) < 40:
            return
        margin, gap = 20, 22
        panel_width = min((width - 2 * margin - gap) / 2, (height - 65) * 16 / 9)
        panel_height = panel_width * 9 / 16
        start = (width - 2 * panel_width - gap) / 2
        y = 38
        placement = PLACEMENTS[self.index]
        panel_scale = np.array((panel_width, panel_height), dtype=np.float32)
        for side in (0, 1):
            x = start + side * (panel_width + gap)
            short = self.widths is not None and self.widths[side] < MIN_BOARD_WIDTH
            flashing = short and now < self.flash_until and int(now * 7) % 2 == 0
            edge = '#ffb266' if flashing else '#576e80'
            self.canvas.create_rectangle(x, y, x + panel_width, y + panel_height,
                                         fill='#263644', outline=edge, width=4 if flashing else 1)
            name = ('左相机示意', '右相机示意')[side]
            self.canvas.create_text(x, y - 12, text=name, fill='#deedf4', anchor='w')
            for fraction in (1 / 3, 2 / 3):
                xx = x + panel_width * fraction
                yy = y + panel_height * fraction
                self.canvas.create_line(xx, y, xx, y + panel_height, fill='#415768', dash=(3, 4))
                self.canvas.create_line(x, yy, x + panel_width, yy, fill='#415768', dash=(3, 4))
            old = placement_corners(PLACEMENTS[self.from_index], side)
            new = placement_corners(placement, side)
            quad = (old + (new - old) * mix) * panel_scale + np.array((x, y), dtype=np.float32)
            self.canvas.create_polygon(*quad.ravel(), fill='#eff3f6', outline='#b9d5e3', width=5)
            mapping = cv2.getPerspectiveTransform(BOARD_CORNERS, quad)
            grid = cv2.perspectiveTransform(BOARD_GRID, mapping).reshape(8, 11, 2)
            for row in range(7):
                for col in range(row % 2, 10, 2):
                    square = grid[[row, row, row + 1, row + 1], [col, col + 1, col + 1, col]]
                    self.canvas.create_polygon(*square.ravel(), fill='#19232d')
            if placement.edge:
                first, second = EDGES[placement.edge]
                a, b = quad[first], quad[second]
                self.canvas.create_line(*a, *b, fill='#ffd07b', width=4)
                mid = (a + b) / 2
                self.canvas.create_oval(mid[0] - 5, mid[1] - 5, mid[0] + 5, mid[1] + 5,
                                       fill='#ffd07b', outline='')
            if self.widths is not None:
                width_text = f'上一对实拍 {self.widths[side]:.1%}'
                if short:
                    width_text += ' · 不足 1/3'
                self.canvas.create_text(x, y + panel_height + 15, text=width_text, anchor='w',
                                        fill='#ffbf87' if short else '#b4ded1')
        if progress < 1. or now < self.flash_until:
            self.anim_timer = self.window.after(35, self.draw)
        else:
            self.anim_timer = None

    def close(self):
        self.stop_play()
        if self.anim_timer is not None:
            self.window.after_cancel(self.anim_timer)
        self.window.destroy()
