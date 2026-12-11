"""Troubleshooting cases from the stereo calibration experiment."""

import tkinter as tk
from tkinter import ttk


CASES = (
    ('1 · 硬件与采样', '相机或棋盘在采样时动了',
     '同一轮采样要求两台相机的相对位置固定。纸面翘曲、相机松动、棋盘还在移动时拍摄，都可能影响拟合。',
     '把棋盘纸贴平在硬板上，锁紧两台相机。每次只移动或倾斜棋盘，停稳后采一对。相机相对位置变过就另开一轮，旧样本留档。',
     '这些是要逐项排除的原因。已有实验记录不足以认定其中某一项是失败主因。'),
    ('1 · 硬件与采样', '覆盖 100%，校正仍未通过',
     '100% 表示软件的采样覆盖指标达到参考值，单张棋盘仍可能偏小，角点也可能模糊或反光。',
     '打开「采样动画」看摆放顺序。补拍不同位置、距离和倾角，检查左右都看全。近拍让两图棋盘角点宽度各接近画面宽的 1/3。',
     '通过前的 13 对覆盖显示 100%，留出图纵向 RMS 仍有 8.955 px。'),
    ('2 · 单目内参', '左右单独标定都好，合起来却失败',
     '单目 RMS 只衡量各自如何拟合棋盘。双目还要求左右图的同名角点来自同一个物理角点。',
     '打开「分步看图」，先看左右角点编号，再看去畸变效果。换过相机、分辨率或镜头设置时，用当前设备重新算内参。',
     '早期左、右单目 RMS 约 0.15–0.17 px，但其中一轮算出的基线是 296.7 mm。'),
    ('3 · 双目外参', '重投影 RMS 不大，基线却离实物很远',
     '双目重投影 RMS 的单位是像素。基线是平移向量 t 的长度，单位是毫米。',
     '核对棋盘格长、左右设备、同名角点和每一对的拍摄姿态。用镜头中心间的实测距离比基线，也可从「单对查基线」看多姿态是否稳定。',
     '早期两套 11 对计算得到 296.7 mm 和 186.4 mm。通过轮为 89.6 mm，接近该机架实测约 90 mm。'),
    ('3 · 双目外参', '补了 3 对近图，结果反而变差',
     '新增图对外参的约束更强，也可能把不同步、角点问题或板面弯曲带进拟合。',
     '保留两轮记录，打开「查看采样记录」核对新增对的角点与左右原图。单独比较补拍前后的基线和留出图误差。',
     '早期补到 18 对后，双目 RMS 3.247 px、留出图纵向 RMS 29.599 px。具体异常样本待核实。'),
    ('4 · 双目校正', 'RMS 看起来很好，水平对齐验收却失败',
     '拟合时的重投影误差和校正后同名角点的上下行差，是两个不同的量。',
     '换一个没参与拟合的棋盘姿态，停稳后点「验收双目标定」。在「分步看图」里看同色角点是否同一行。',
     '早期 15 对的双目 RMS 0.430 px，独立验收纵向 RMS 3.30 px。通过轮独立验收为 RMS 0.56 px、P95 0.84 px、54/54 可见。门槛为 1 px / 2 px，且角点需全可见。'),
    ('5 · 深度与点云', '深度图大面积黑，盒子只剩边缘',
     '黑色区域无有效匹配。先看校正是否通过，再看两图共同视野、盒面纹理、反光和测深范围。',
     '用已知距离的静止盒子，先看深度图，再查彩色点云能否形成平面。记录有效覆盖和读数，最后与实测距离对比。',
     '通过轮盒面内侧选区覆盖约 61%，中心 Z ≈ 308 mm，90% 的有效点距拟合平面不到 1.6 mm。绝对测距误差待实测核对。'),
)


class StereoTroubleshooting:
    def __init__(self, parent, *, show_setup, show_output):
        self.checked = set()
        self.show_setup = show_setup
        self.show_output = show_output
        parent.columnconfigure(1, weight=1)
        ttk.Label(parent, text='实验问题排查', font=('Microsoft YaHei UI', 15, 'bold')).grid(
            row=0, column=0, columnspan=2, sticky='w', pady=(0, 12))
        sidebar = ttk.Frame(parent)
        sidebar.grid(row=1, column=0, sticky='nsew', padx=(0, 16))
        self.progress = ttk.Label(sidebar)
        self.progress.pack(anchor='w', pady=(0, 8))
        self.list = tk.Listbox(sidebar, width=36, height=len(CASES), exportselection=False,
                               activestyle='none', relief='flat', highlightthickness=1,
                               selectborderwidth=5,
                               bg='#F1F5F9', fg='#233952', selectbackground='#115E59',
                               selectforeground='#FFFFFF', highlightbackground='#B7C9DB',
                               highlightcolor='#0F766E', font=('Microsoft YaHei UI', 10))
        self.list.pack(fill='x')
        self.refresh_list(0)
        self.list.bind('<<ListboxSelect>>', self.show_case)

        detail = ttk.Frame(parent, padding=(16, 5, 12, 8), style='Stereo.Card.TFrame')
        detail.grid(row=1, column=1, sticky='nsew')
        self.category = ttk.Label(detail, style='Stereo.Card.TLabel', foreground='#0F766E',
                                  font=('Microsoft YaHei UI', 10, 'bold'))
        self.category.pack(anchor='w')
        self.heading = ttk.Label(detail, style='Stereo.Card.TLabel', font=('Microsoft YaHei UI', 14, 'bold'))
        self.heading.pack(anchor='w', pady=(3, 12))
        self.texts = []
        for section in ('怎么看', '下一步怎么查', '本项目的实测记录'):
            ttk.Label(detail, text=section, style='Stereo.Card.TLabel',
                      font=('Microsoft YaHei UI', 10, 'bold')).pack(anchor='w', pady=(6, 2))
            label = ttk.Label(detail, style='Stereo.Card.TLabel', justify='left', wraplength=430)
            label.pack(anchor='w', pady=(0, 8))
            self.texts.append(label)
        footer = ttk.Frame(detail, style='Stereo.Card.TFrame')
        footer.pack(fill='x', pady=(8, 0))
        self.mark = ttk.Button(footer, command=self.toggle_checked)
        self.mark.pack(side='left', padx=(0, 8))
        self.back = ttk.Button(footer, command=self.open_pane)
        self.back.pack(side='left')
        detail.bind('<Configure>', self.resize_text)
        self.show_case()

    def resize_text(self, event):
        for label in (self.heading, *self.texts):
            label.configure(wraplength=max(100, event.width - 34))

    def refresh_list(self, selected):
        self.list.delete(0, tk.END)
        for index, (_, title, *_) in enumerate(CASES):
            self.list.insert(tk.END, f'{"☑" if index in self.checked else "☐"}  {title}')
        self.list.selection_set(selected)
        self.list.activate(selected)
        self.progress.configure(text=f'本次已排查 {len(self.checked)} / {len(CASES)} 项（手动记录）')

    def show_case(self, _event=None):
        selection = self.list.curselection()
        if not selection:
            return
        self.index = selection[0]
        category, title, *sections = CASES[self.index]
        self.category.configure(text=category)
        self.heading.configure(text=title)
        for label, content in zip(self.texts, sections):
            label.configure(text=content)
        self.mark.configure(text='取消已排查' if self.index in self.checked else '标为已排查')
        self.back.configure(text='转到测深与点云' if self.index == len(CASES) - 1 else '返回相机预览与标定')

    def toggle_checked(self):
        self.checked.symmetric_difference_update((self.index,))
        self.refresh_list(self.index)
        self.show_case()

    def open_pane(self):
        if self.index == len(CASES) - 1:
            self.show_output()
        else:
            self.show_setup()
