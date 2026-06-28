#!/usr/bin/env python3
"""3D point-cloud augmentation for MB-Loc training.

Portions adapted from DiffLoc (CVPR 2024):
  Repository: https://github.com/liw95/DiffLoc
  Authors: Wen Li, Yuyang Yang, Shangshu Yu, Guosheng Hu, Chenglu Wen, Ming Cheng, Cheng Wang
  License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

Original work Copyright contributors to DiffLoc. Modifications for MB-Loc are
subject to the same Apache 2.0 terms where applicable.
"""

import math
import random
import numpy as np
from scipy.spatial.transform import Rotation as R


class AugmentParams(object):
    def __init__(self, p_flipx=0., p_flipy=0.,
                 p_transx=0., trans_xmin=0., trans_xmax=0.,
                 p_transy=0., trans_ymin=0., trans_ymax=0.,
                 p_transz=0., trans_zmin=0., trans_zmax=0.,
                 p_rot_roll=0., rot_rollmin=0., rot_rollmax=0.,
                 p_rot_pitch=0., rot_pitchmin=0, rot_pitchmax=0.,
                 p_rot_yaw=0., rot_yawmin=0., rot_yawmax=0.,
                 p_scale=0., scale_min=1.0, scale_max=1.0):

        self.p_transx = p_transx; self.trans_xmin = trans_xmin; self.trans_xmax = trans_xmax
        self.p_transy = p_transy; self.trans_ymin = trans_ymin; self.trans_ymax = trans_ymax
        self.p_transz = p_transz; self.trans_zmin = trans_zmin; self.trans_zmax = trans_zmax

        self.p_rot_roll = p_rot_roll; self.rot_rollmin = rot_rollmin; self.rot_rollmax = rot_rollmax
        self.p_rot_pitch = p_rot_pitch; self.rot_pitchmin = rot_pitchmin; self.rot_pitchmax = rot_pitchmax
        self.p_rot_yaw = p_rot_yaw; self.rot_yawmin = rot_yawmin; self.rot_yawmax = rot_yawmax

        self.p_scale = p_scale; self.scale_min = scale_min; self.scale_max = scale_max


class Augmentor(object):
    def __init__(self, params: AugmentParams):
        self.params = params

    @staticmethod
    def translation(pointcloud: np.ndarray, x: float, y: float, z: float):
        pointcloud[:, 0] += x
        pointcloud[:, 1] += y
        pointcloud[:, 2] += z
        return pointcloud

    @staticmethod
    def rotation(pointcloud: np.ndarray, roll: float, pitch: float, yaw: float):
        roll, pitch, yaw = math.radians(roll), math.radians(pitch), math.radians(yaw)
        rot_matrix = R.from_euler('zyx', [yaw, pitch, roll], degrees=False).as_matrix()
        pointcloud[:, :3] = (rot_matrix @ pointcloud[:, :3].transpose()).transpose()
        return pointcloud, rot_matrix

    @staticmethod
    def scale_cloud(pointcloud: np.ndarray, scale_min: float, scale_max: float):
        pointcloud[:, :3] = pointcloud[:, :3] * np.random.uniform(scale_min, scale_max)
        return pointcloud

    def doAugmentation(self, pointcloud):
        # 1. Scale
        if random.uniform(0, 1) < self.params.p_scale:
            pointcloud = self.scale_cloud(pointcloud, self.params.scale_min, self.params.scale_max)

        # 2. Translation
        trans_x = random.uniform(self.params.trans_xmin, self.params.trans_xmax) if random.uniform(0, 1) < self.params.p_transx else 0
        trans_y = random.uniform(self.params.trans_ymin, self.params.trans_ymax) if random.uniform(0, 1) < self.params.p_transy else 0
        trans_z = random.uniform(self.params.trans_zmin, self.params.trans_zmax) if random.uniform(0, 1) < self.params.p_transz else 0
        pointcloud = self.translation(pointcloud, trans_x, trans_y, trans_z)

        # 3. Rotation
        rot_roll = random.uniform(self.params.rot_rollmin, self.params.rot_rollmax) if random.uniform(0, 1) < self.params.p_rot_roll else 0
        rot_pitch = random.uniform(self.params.rot_pitchmin, self.params.rot_pitchmax) if random.uniform(0, 1) < self.params.p_rot_pitch else 0
        rot_yaw = random.uniform(self.params.rot_yawmin, self.params.rot_yawmax) if random.uniform(0, 1) < self.params.p_rot_yaw else 0

        pointcloud, rotation_matrix = self.rotation(pointcloud, rot_roll, rot_pitch, rot_yaw)

        aug_translation = np.array([trans_x, trans_y, trans_z])
        return pointcloud, rotation_matrix, aug_translation
