# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr


# import os
# import random
# import json
# import open3d as o3d
# from utils.system_utils import searchForMaxIteration
# from scene.dataset_readers import sceneLoadTypeCallbacks
# from scene.gaussian_model import GaussianModel
# from arguments import ModelParams
# from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
# import numpy as np
# import torch
#
#
#
# class Scene:
#
#     gaussians : GaussianModel
#
#     def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
#         """b
#         :param path: Path to colmap scene main folder.
#         """
#         self.model_path = args.model_path # ./output/20-1
#         self.loaded_iter = None
#         self.gaussians = gaussians
#         self.source_path = args.source_path #/home/share_data/20/scene
#
#
#         if load_iteration:
#             if load_iteration == -1:
#                 self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
#             else:
#                 self.loaded_iter = load_iteration
#             print("Loading trained model at iteration {}".format(self.loaded_iter))
#         self.train_cameras = {}
#
#         # 替换原来的场景类型检测逻辑
#         # if os.path.exists(os.path.join(args.source_path, "cameras.json")):
#         #     # 检测自定义数据格式
#         #     print("Found cameras.json file, assuming Custom data set!")
#         #     scene_info = sceneLoadTypeCallbacks["Custom"](args.source_path, args.images, args.eval,
#         #                                                   getattr(args, 'llffhold', 8),
#         #                                                   getattr(args, 'undistort', True))
#         if os.path.exists(os.path.join(args.source_path, "cameras.json")):
#             # 🆕 使用我们的真实点云数据集
#             print("🎯 Detected Real PointCloud Dataset format")
#             scene_info = readRealPointCloudDatasetInfo(args.source_path, args.white_background, args.eval)
#         elif os.path.exists(os.path.join(args.source_path, "sparse")):
#             # COLMAP数据格式
#             scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval)
#         elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
#             # Blender数据格式
#             print("Found transforms_train.json file, assuming Blender data set!")
#             scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
#         else:
#             assert False, "Could not recognize scene type! Expected cameras.json (Custom), sparse/ (Colmap), or transforms_train.json (Blender)"
#
#         if not self.loaded_iter:
#             with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
#                 dest_file.write(src_file.read())
#             json_cams = []
#             camlist = []
#
#             if scene_info.train_cameras:
#                 camlist.extend(scene_info.train_cameras)
#             for id, cam in enumerate(camlist):
#                 json_cams.append(camera_to_JSON(id, cam))
#             with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
#                 json.dump(json_cams, file)
#
#         if shuffle:
#             random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
#
#
#         self.cameras_extent = scene_info.nerf_normalization["radius"]
#         print(f"cameras_extent {self.cameras_extent}")
#
#         self.multi_view_num = args.multi_view_num
#         for resolution_scale in resolution_scales:
#             print("Loading Training Cameras")
#             self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
#
#             print("computing nearest_id")
#             self.world_view_transforms = []
#             camera_centers = []
#             center_rays = []
#
#             for id, cur_cam in enumerate(self.train_cameras[resolution_scale]):
#                 self.world_view_transforms.append(cur_cam.world_view_transform)
#                 camera_centers.append(cur_cam.camera_center)
#                 R = torch.tensor(cur_cam.R).float().cuda()
#                 T = torch.tensor(cur_cam.T).float().cuda()
#                 center_ray = torch.tensor([0.0,0.0,1.0]).float().cuda()
#                 center_ray = center_ray@R.transpose(-1,-2)
#                 center_rays.append(center_ray)
#             self.world_view_transforms = torch.stack(self.world_view_transforms)
#             camera_centers = torch.stack(camera_centers, dim=0)
#             center_rays = torch.stack(center_rays, dim=0)
#             center_rays = torch.nn.functional.normalize(center_rays, dim=-1)
#             diss = torch.norm(camera_centers[:,None] - camera_centers[None], dim=-1).detach().cpu().numpy()
#             tmp = torch.sum(center_rays[:,None]*center_rays[None], dim=-1)
#             angles = torch.arccos(tmp)*180/3.14159
#             angles = angles.detach().cpu().numpy()
#             with open(os.path.join(self.model_path, "multi_view.json"), 'w') as file:
#                 for id, cur_cam in enumerate(self.train_cameras[resolution_scale]):
#                     sorted_indices = np.lexsort((angles[id], diss[id]))
#                     # sorted_indices = np.lexsort((diss[id], angles[id]))
#                     mask = (angles[id][sorted_indices] < args.multi_view_max_angle) & \
#                         (diss[id][sorted_indices] > args.multi_view_min_dis) & \
#                         (diss[id][sorted_indices] < args.multi_view_max_dis)
#                     sorted_indices = sorted_indices[mask]
#                     multi_view_num = min(self.multi_view_num, len(sorted_indices))
#                     json_d = {'ref_name' : cur_cam.image_name, 'nearest_name': []}
#                     for index in sorted_indices[:multi_view_num]:
#                         cur_cam.nearest_id.append(index)
#                         cur_cam.nearest_names.append(self.train_cameras[resolution_scale][index].image_name)
#                         json_d["nearest_name"].append(self.train_cameras[resolution_scale][index].image_name)
#                     json_str = json.dumps(json_d, separators=(',', ':'))
#                     file.write(json_str)
#                     file.write('\n')
#                     # print(f"frame {cur_cam.image_name}, neareast {cur_cam.nearest_names}, \
#                     #       angle {angles[id][cur_cam.nearest_id]}, diss {diss[id][cur_cam.nearest_id]}")
#
#         # if os.path.exists(self.pcd_dir):  # 检查点云目录是否存在 # 从第一个训练相机的点云初始化
#         #     train_cams = self.getTrainCameras()
#         #     first_cam = train_cams[0]
#         #     pcd_path = os.path.join(self.pcd_dir, f"{os.path.splitext(first_cam.image_name)[0]}.pcd")
#         #     print(pcd_path)
#         #     exit()
#         #     if os.path.exists(pcd_path):
#         #         init_pcd = o3d.io.read_point_cloud(pcd_path)
#         #         self.gaussians.create_from_pcd(init_pcd)
#         #     else:
#         #         print(f"Warning: No PCD file found at {pcd_path}, using original point cloud")
#         #         self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
#         # else:
#         #     self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
#
#         if self.loaded_iter:
#
#             self.gaussians.load_ply(os.path.join(self.model_path,
#                                                  "point_cloud",
#                                                  "iteration_" + str(self.loaded_iter),
#                                                  "point_cloud.ply"))
#         else:
#             self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
#
#
#     def save(self, iteration, mask=None):
#         point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
#         self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"), mask)
#
#     def getTrainCameras(self, scale=1.0):
#         # # 为每个相机绑定点云路径
#         # for cam in self.train_cameras[scale]:
#         #     pcd_path = os.path.join(self.pcd_dir, f"{os.path.splitext(cam.image_name)[0]}.pcd")
#         #     if os.path.exists(pcd_path):
#         #         cam.pcd_path = pcd_path  # 动态添加属性
#         return self.train_cameras[scale]


import os
import random
import json
import torch
import numpy as np
from utils.system_utils import searchForMaxIteration
from .dataset_readers import readColmapSceneInfo, readCamerasFromTransforms, readNerfSyntheticInfo
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from .pointcloud_real import readRealPointCloudDatasetInfo


class Scene:
    gaussians: GaussianModel

    def __init__(self, args: ModelParams, gaussians: GaussianModel, load_iteration=None, shuffle=True,
                 resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        # ========== 场景类型检测和加载 ==========
        if os.path.exists(os.path.join(args.source_path, "cameras.json")):
            print("🎯 Detected Real PointCloud Dataset format")
            scene_info = readRealPointCloudDatasetInfo(args.source_path, args.white_background, args.eval)
        else:
            assert False, ("Could not recognize scene type!\n"
                           "Expected cameras.json + pointscloud/ (Real Point Cloud)")

        if not self.loaded_iter:
            with open(scene_info['ply_path'], 'rb') as src_file, open(os.path.join(self.model_path, "points3D.ply"),
                                                                      'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info['test_cameras']:
                camlist.extend(scene_info['test_cameras'])
            if scene_info['train_cameras']:
                camlist.extend(scene_info['train_cameras'])
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info['train_cameras'])
            random.shuffle(scene_info['test_cameras'])

        self.cameras_extent = scene_info['nerf_normalization']["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info['train_cameras'],
                                                                            resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info['test_cameras'], resolution_scale,
                                                                           args)

        # ========== 生成multi_view.json ==========
        self.generate_multi_view_json(args)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                 "point_cloud",
                                                 "iteration_" + str(self.loaded_iter),
                                                 "point_cloud.ply"))
        else:
            self.gaussians.create_from_ply(scene_info['point_cloud'], self.cameras_extent)

    def generate_multi_view_json(self, args):
        """直接从源路径读取图像文件，按时间戳排序生成邻居关系"""

        # 读取所有图像文件
        image_files = []
        for file in os.listdir(args.source_path):
            if file.endswith(('.jpg', '.png', '.jpeg')):
                try:
                    timestamp = float(file.replace('.jpg', '').replace('.png', '').replace('.jpeg', ''))
                    image_files.append({'name': file, 'timestamp': timestamp})
                except ValueError:
                    continue

        # 按时间戳排序
        image_files.sort(key=lambda x: x['timestamp'])
        total_images = len(image_files)

        print(f"Found {total_images} images, generating multi_view.json...")

        multi_view_json_lines = []
        half_num = args.multi_view_num // 2  # 4

        for i, current_image in enumerate(image_files):
            neighbors = []

            # 前4个邻居（循环边界）
            for offset in range(-half_num, 0):
                neighbor_idx = (i + offset) % total_images
                neighbors.append(image_files[neighbor_idx]['name'])

            # 后4个邻居（循环边界）
            for offset in range(1, half_num + 1):
                neighbor_idx = (i + offset) % total_images
                neighbors.append(image_files[neighbor_idx]['name'])

            json_d = {
                'ref_name': current_image['name'],
                'nearest_name': neighbors
            }

            multi_view_json_lines.append(json.dumps(json_d, separators=(',', ':')))

        # 写入文件
        with open(os.path.join(self.model_path, "multi_view.json"), 'w') as file:
            for line in multi_view_json_lines:
                file.write(line + '\n')

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]