"""Perspective view of camera-space XYZ points with an orbiting viewpoint."""

import cv2
import numpy as np


class PointCloudView:
    def __init__(self):
        self.center = None
        self.radius = 1.
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.zoom = np.deg2rad(18), np.deg2rad(-10), 1.

    def fit(self, points):
        if len(points):
            low, high = np.percentile(points, (3, 97), axis=0)
            self.center = (low + high) / 2
            self.radius = max(1., float(np.linalg.norm(high - low) / 2))
        else:
            self.center = None

    def rotate(self, dx, dy):
        self.yaw = (self.yaw + dx * .012) % (2 * np.pi)
        self.pitch = float(np.clip(self.pitch + dy * .012, -np.pi / 2, np.pi / 2))

    def magnify(self, steps):
        self.zoom = float(np.clip(self.zoom * 1.15 ** steps, .25, 5.))

    def render(self, points, colors, width, height):
        image = np.full((height, width, 3), (28, 20, 15), np.uint8)
        if self.center is None or not len(points):
            return image
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        yaw = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
        pitch = np.array(((1, 0, 0), (0, cp, -sp), (0, sp, cp)))
        rotation = pitch @ yaw
        camera = (points - self.center) @ rotation.T
        distance = camera[:, 2] + 2.6 * self.radius
        front = np.flatnonzero(distance > self.radius * .02)
        lens = min(width, height) * self.zoom
        px = camera[front, :2] * (lens / distance[front, None]) + (width / 2, height / 2)
        inside = np.all((px >= 0) & (px < (width, height)), axis=1)
        pixels = px[inside].astype(np.int32)
        indices = front[inside]
        order = np.argsort(distance[indices])
        flat = pixels[order, 0] + width * pixels[order, 1]
        unique, nearest = np.unique(flat, return_index=True)
        image.reshape(-1, 3)[unique] = colors[indices[order[nearest]]]

        # Project unit axes into the current view as a small orientation guide.
        origin = (43, height - 36)
        for axis, vector, color in zip('XYZ', rotation.T, ((110, 147, 255), (145, 231, 132), (250, 195, 122))):
            end = tuple(np.rint(np.asarray(origin) + vector[:2] * 23).astype(int))
            cv2.arrowedLine(image, origin, end, color, 1, cv2.LINE_AA, tipLength=.22)
            cv2.putText(image, axis, (end[0] + 2, end[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
        return image
