"""USB camera capture for Windows via DirectShow."""

import os
import re
import subprocess
from threading import Event, Thread
import time

import cv2
import numpy as np


def directshow_devices():
    from imageio_ffmpeg import get_ffmpeg_exe

    result = subprocess.run([get_ffmpeg_exe(), '-hide_banner', '-list_devices', 'true',
                             '-f', 'dshow', '-i', 'dummy'], stderr=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=6)
    lines = result.stderr.decode('utf-8', errors='replace')
    return re.findall(r'\] "([^"\r\n]+)" \(video\)\r?\n[^\r\n]*Alternative name "([^"\r\n]+)"', lines)


def external_usb_devices(devices):
    return [identifier for name, identifier in devices
            if 'usb#' in identifier.casefold()
            and not name.casefold().startswith(('integrated camera', 'integrated webcam', '内置'))]


class Camera:
    def __init__(self, index, width, height, *, device_name=None, device_id=None):
        self.key = index, width, height
        self.device_name = device_name
        self.device_id = device_id
        self.latest = None
        self.message = '正在打开相机…'
        self.stop = Event()
        self.process = None
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()

    @property
    def source(self):
        index, width, height = self.key
        return f'USB 相机 {index}，请求模式 {width}×{height}'

    def fresh_frame(self):
        sample = self.latest
        if sample is None or self.stop.is_set() or not self.thread.is_alive():
            return None
        timestamp, frame = sample
        return frame if time.monotonic() - timestamp < .75 else None

    def close(self):
        self.stop.set()
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()

    def read(self):
        if os.name == 'nt':
            try:
                self.read_directshow()
            except (ImportError, OSError, ValueError, cv2.error, subprocess.SubprocessError):
                pass
        if self.latest is not None:
            if not self.stop.is_set():
                self.message = '相机已中断，保留最后一帧。请检查 USB 后重新打开。'
            return
        if self.device_name is not None or self.device_id is not None:
            if not self.stop.is_set() and self.message == '正在打开相机…':
                self.message = 'OpenAICam 未返回所选模式的画面。请检查 USB 或关闭正在占用相机的软件。'
            return
        self.read_opencv()

    def read_directshow(self):
        from imageio_ffmpeg import get_ffmpeg_exe

        index, width, height = self.key
        ffmpeg = get_ffmpeg_exe()
        options = {'creationflags': subprocess.CREATE_NO_WINDOW, 'stdin': subprocess.DEVNULL}
        devices = directshow_devices()
        names = [name for name, _ in devices]
        if self.stop.is_set():
            return
        if self.device_id is not None:
            matches = [(name, identifier) for name, identifier in devices if identifier == self.device_id]
            if not matches:
                self.message = '此相机未连接。请检查 USB 接口，再扫描设备。'
                return
            name, source = matches[0]
        elif self.device_name is not None:
            matches = [name for name in names if name.casefold() == self.device_name.casefold()]
            if len(matches) != 1:
                self.message = ('没有检测到 OpenAICam。请插入旧相机后重新连接。' if not matches else
                                '检测到多台同名相机。请只保留旧相机，再重新连接。')
                return
            name = matches[0]
            source = name
        else:
            if index >= len(names):
                return
            name = names[index]
            source = name
        cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
               '-f', 'dshow', '-video_size', f'{width}x{height}', '-framerate', '30',
               '-vcodec', 'mjpeg', '-i', f'video={source}', '-an', '-c:v', 'copy',
               '-f', 'mpjpeg', 'pipe:1']
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **options)
        self.process = process
        try:
            stream = process.stdout
            while not self.stop.is_set():
                boundary = stream.readline(256)
                if not boundary:
                    break
                if not boundary.startswith(b'--'):
                    continue
                length = None
                while True:
                    header = stream.readline(1024)
                    if not header:
                        return
                    if header in (b'\n', b'\r\n'):
                        break
                    if header.lower().startswith(b'content-length:'):
                        length = int(header.split(b':', 1)[1])
                if length is None or not 0 < length <= 16 * 1024 * 1024:
                    break
                jpeg = stream.read(length)
                if len(jpeg) != length:
                    break
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None and frame.shape[1::-1] == (width, height):
                    self.latest = time.monotonic(), frame
                    self.message = f'{name}，实际分辨率 {width}×{height}'
        finally:
            if process.poll() is None:
                process.terminate()
            process.stdout.close()
            process.wait(timeout=5)
            self.process = None

    def read_opencv(self):
        index, width, height = self.key
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            if self.stop.is_set():
                return
            capture = cv2.VideoCapture(index, backend)
            try:
                if not capture.isOpened():
                    continue
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, 30)
                deadline = time.monotonic() + 3
                while not self.stop.is_set():
                    ok, frame = capture.read()
                    now = time.monotonic()
                    if ok and frame is not None:
                        actual = frame.shape[1::-1]
                        if actual != (width, height):
                            self.message = f'相机返回 {actual[0]}×{actual[1]}，未达到所选分辨率。'
                            break
                        self.latest = now, frame
                        self.message = f'相机 {index}，实际分辨率 {width}×{height}'
                        deadline = now + 3
                    elif time.monotonic() >= deadline:
                        break
                    else:
                        self.stop.wait(.05)
            finally:
                capture.release()
            if self.latest is not None:
                break
        if not self.stop.is_set():
            if self.latest is not None:
                self.message = '相机已中断，保留最后一帧。请检查 USB 后重新打开。'
            elif self.message == '正在打开相机…':
                self.message = '相机没有返回所选模式的图像。请检查 USB 与相机编号。'
