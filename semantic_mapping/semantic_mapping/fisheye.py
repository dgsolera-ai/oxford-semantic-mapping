"""Experimental rectification; labels return to ORIGINAL fisheye coordinates."""
import cv2
import numpy as np


class FisheyeRectifier:
    def __init__(self, calibration, balance=0.0):
        if not 0 <= balance <= 1:
            raise ValueError('balance must be in [0,1]')
        self.width, self.height = int(calibration['width']), int(calibration['height'])
        size = (self.width, self.height)
        K = np.array([[calibration['fx'], 0, calibration['cx']],
                      [0, calibration['fy'], calibration['cy']], [0, 0, 1]], dtype=np.float64)
        D = np.asarray(calibration['k'], dtype=np.float64).reshape(4, 1)
        R = np.eye(3)
        P = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, R, balance=balance)
        self.map_x, self.map_y = cv2.fisheye.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_32FC1)
        grid = np.stack(np.meshgrid(np.arange(self.width), np.arange(self.height)), axis=-1).astype(np.float64)
        inverse = cv2.fisheye.undistortPoints(grid.reshape(-1, 1, 2), K, D, R=R, P=P).reshape(self.height, self.width, 2)
        finite = np.isfinite(inverse).all(axis=2)
        safe = np.where(finite[..., None], inverse, -1e6)
        self.back_x, self.back_y = safe[..., 0].astype(np.float32), safe[..., 1].astype(np.float32)
        source_valid = ((self.map_x >= 0) & (self.map_x <= self.width - 1) &
                        (self.map_y >= 0) & (self.map_y <= self.height - 1)).astype(np.uint8)
        self.valid = finite & (self.back_x >= 0) & (self.back_x <= self.width - 1) & (self.back_y >= 0) & (self.back_y <= self.height - 1)
        self.valid &= cv2.remap(source_valid, self.back_x, self.back_y, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

    def rectify(self, rgb):
        if rgb.shape[:2] != (self.height, self.width):
            raise ValueError('Image dimensions do not match the calibration')
        return cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def restore_labels(self, labels):
        if labels.shape != (self.height, self.width) or labels.dtype != np.uint8:
            raise ValueError('Rectified labels must be HxW uint8 at calibrated size')
        restored = cv2.remap(labels, self.back_x, self.back_y, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        restored[~self.valid] = 0
        return restored
