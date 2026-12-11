"""Shared disparity matcher for rectified image pairs."""

import cv2
import numpy as np


def stereo_match(left, right, minimum, count):
    block = 5
    matcher = cv2.StereoSGBM_create(
        minDisparity=minimum, numDisparities=count, blockSize=block,
        P1=8 * block ** 2, P2=32 * block ** 2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=70, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return matcher.compute(left, right).astype(np.float32) / 16
