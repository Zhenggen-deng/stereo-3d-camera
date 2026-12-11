"""In-app playback for the bundled, silent stereo introduction."""

from time import monotonic
import tkinter as tk
from tkinter import ttk
import webbrowser

import cv2


REPOSITORY_URL = 'https://github.com/Zhenggen-deng/stereo-3d-camera'


class IntroVideo:
    def __init__(self, parent, filename, photo_format):
        self.photo_format = photo_format
        self.video = cv2.VideoCapture(str(filename))
        self.fps = self.video.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.video.isOpened() or self.fps <= 0 or self.frame_count < 1:
            self.video.release()
            raise ValueError('无法读取内置介绍视频。请确认视频文件已安装。')
        self.position = 0
        self.timer = None
        self.playing = False
        self.started = 0.
        self.window = tk.Toplevel(parent)
        self.window.title('双目三维相机 · 软件介绍')
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.window.bind('<Destroy>', self.on_destroy)
        content = ttk.Frame(self.window, padding=12)
        content.pack(fill='both', expand=True)
        heading = ttk.Frame(content)
        heading.pack(fill='x', pady=(0, 7))
        ttk.Label(heading, text='双目三维相机 · 软件介绍', font=('Microsoft YaHei UI', 13, 'bold')).pack(side='left')
        ttk.Button(heading, text='打开 GitHub 仓库', command=lambda: webbrowser.open(REPOSITORY_URL)).pack(side='right')
        self.picture = ttk.Label(content, anchor='center')
        self.picture.pack(fill='both', expand=True)
        controls = ttk.Frame(content)
        controls.pack(fill='x', pady=(7, 0))
        self.play_button = ttk.Button(controls, text='播放', command=self.toggle)
        self.play_button.pack(side='left')
        ttk.Button(controls, text='重播', command=self.restart).pack(side='left', padx=5)
        self.seek_value = tk.DoubleVar(master=self.window)
        seek = ttk.Scale(controls, from_=0, to=self.frame_count - 1, variable=self.seek_value)
        seek.pack(side='left', fill='x', expand=True, padx=6)
        seek.bind('<ButtonRelease-1>', self.seek)
        seek.bind('<KeyRelease>', self.seek)
        self.progress = ttk.Label(controls, width=14, anchor='e')
        self.progress.pack(side='right')
        if self.read_frame():
            self.toggle()

    @staticmethod
    def stamp(seconds):
        minutes, elapsed = divmod(int(seconds), 60)
        return f'{minutes:02}:{elapsed:02}'

    def read_frame(self):
        ok, image = self.video.read()
        if not ok:
            return False
        self.position = max(0, int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        width = min(image.shape[1], 960)
        height = round(width * image.shape[0] / image.shape[1])
        self.photo = self.photo_format(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
        self.picture.configure(image=self.photo)
        self.seek_value.set(self.position)
        shown = (self.position + 1) / self.fps
        total = self.frame_count / self.fps
        self.progress.configure(text=f'{self.stamp(shown)} / {self.stamp(total)}')
        return True

    def toggle(self):
        if self.playing:
            self.pause()
        elif self.position >= self.frame_count - 1:
            self.restart()
        else:
            self.playing = True
            self.play_button.configure(text='暂停')
            self.started = monotonic() - self.position / self.fps
            self.schedule()

    def pause(self):
        self.playing = False
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text='播放')

    def schedule(self):
        target_time = self.started + (self.position + 1) / self.fps
        self.timer = self.window.after(max(1, round((target_time - monotonic()) * 1000)), self.advance)

    def advance(self):
        self.timer = None
        if self.read_frame() and self.position < self.frame_count - 1:
            self.schedule()
        else:
            self.pause()

    def go_to(self, frame):
        self.video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        self.read_frame()

    def seek(self, _event):
        frame = round(self.seek_value.get())
        was_playing = self.playing
        self.pause()
        self.go_to(frame)
        if was_playing and self.position < self.frame_count - 1:
            self.toggle()

    def restart(self):
        self.pause()
        self.go_to(0)
        self.toggle()

    def close(self):
        self.pause()
        self.window.destroy()

    def on_destroy(self, event):
        if event.widget is self.window:
            if self.timer is not None:
                self.window.after_cancel(self.timer)
                self.timer = None
            self.video.release()
