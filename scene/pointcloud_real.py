#!/usr/bin/env python3
"""
真实点云数据集加载器 - 替换COLMAP
支持PLY点云 + cameras.json格式
"""

import os
import json
import open3d as o3d
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from plyfile import PlyData
import glob
from typing import Dict, List, Tuple, Optional
from scene.pc_registrate import match_point_clouds
from utils.graphics_utils import BasicPointCloud
from scene.dataset_readers import storePly, fetchPly
from utils.camera_utils import Camera
from scene.cameras import Camera as SceneCamera


class RealPointCloudDataset:
    """真实点云数据集类"""

    def __init__(self, dataset_path: str, white_background: bool = False, eval: bool = False):
        """
        Args:
            dataset_path: 数据集根目录
            white_background: 是否使用白色背景
        """
        self.dataset_path = Path(dataset_path)
        self.white_background = white_background
        self.eval = eval

        # Camera类需要的配置
        self.ncc_scale = 1.0
        self.preload_img = True

        # 加载相机参数
        self.cameras_data = self._load_cameras_json()
        # 加载图像和点云
        self.train_cameras = self._load_cameras_and_pointclouds()

        # 🔑 添加测试相机（可以为空或者是训练相机的子集）
        self.test_cameras = []

        self.point_cloud = BasicPointCloud(points=np.array([]), normals=np.array([]), colors=np.array([]))  # 默认空点云

    def add_point_cloud(self, pcd: o3d.geometry.PointCloud):
        """将外部点云添加到数据集中"""
        points = np.asarray(pcd.points).astype(np.float32)
        if pcd.has_colors():
            colors = np.asarray(pcd.colors).astype(np.float32)
        else:
            colors = np.zeros_like(points)  # 如果没有颜色，使用零填充
        if pcd.has_normals():
            normals = np.asarray(pcd.normals).astype(np.float32)
        else:
            normals = np.zeros_like(points)  # 如果没有法线，使用零填充

        self.point_cloud = BasicPointCloud(
            points=points,
            colors=colors,
            normals=normals
        )
    def _load_cameras_json(self) -> dict:
        """加载cameras.json文件"""
        cameras_file = self.dataset_path / "cameras.json"

        try:
            with open(cameras_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if "cameras" not in data:
                raise KeyError("cameras.json must contain 'cameras' field")

            print(f"📷 Loaded {len(data['cameras'])} camera parameters")
            return data["cameras"]

        except Exception as e:
            raise Exception(f"Failed to load {cameras_file}: {e}")

    def _load_cameras_and_pointclouds(self) -> List[SceneCamera]:
        """加载相机和对应的点云"""
        train_cameras = []
        # test_cameras = []

        images_dir = self.dataset_path / "images"
        pointclouds_dir = self.dataset_path / "pointscloud"

        for cam_idx, cam_data in enumerate(self.cameras_data):
            image_name = cam_data["image_name"]
            image_path = images_dir / image_name

            # 检查图像文件存在性
            if not image_path.exists():
                print(f"⚠️  Image not found: {image_name}, skipping...")
                continue

            # 检查对应的点云文件
            base_name = Path(image_name).stem
            pointcloud_path = pointclouds_dir / f"{base_name}.ply"

            if not pointcloud_path.exists():
                print(f"⚠️  Pointcloud not found: {base_name}.ply, skipping...")
                continue

            # 创建相机对象
            try:
                camera = self._create_camera_from_data(cam_data, image_path, cam_idx)
                train_cameras.append(camera)

            except Exception as e:
                print(f"❌ Failed to create camera for {image_name}: {e}")
                continue

        return train_cameras

    def _create_camera_from_data(self, cam_data: dict, image_path: Path, cam_idx: int) -> SceneCamera:
        """从相机参数创建Camera对象"""

        # 提取内参
        intrinsics = cam_data["intrinsics"]
        fx = intrinsics["fx"]
        fy = intrinsics["fy"]
        cx = intrinsics["cx"]
        cy = intrinsics["cy"]

        # 提取外参
        extrinsics = cam_data["extrinsics"]
        R = np.array(extrinsics["R"], dtype=np.float32)  # 世界到相机的旋转
        t = np.array(extrinsics["t"], dtype=np.float32)  # 世界到相机的平移

        # 图像尺寸
        image_width = cam_data["width"]
        image_height = cam_data["height"]

        # 加载图像
        image = Image.open(image_path)

        # 转换为numpy数组
        if image.mode != 'RGB':
            image = image.convert('RGB')

        image_np = np.array(image, dtype=np.float32) / 255.0  # 归一化到[0,1]

        # 处理背景
        if self.white_background:
            image_np = image_np + (1.0 - image_np)  # 白色背景

        # 转换为tensor
        gt_image = torch.from_numpy(image_np).permute(2, 0, 1)  # [H,W,3] -> [3,H,W]

        # 计算FoV
        FovY = 2 * np.arctan(image_height / (2 * fy))
        FovX = 2 * np.arctan(image_width / (2 * fx))

        # 创建相机对象
        camera = SceneCamera(
            colmap_id=cam_idx,
            R=R,
            T=t,
            FoVx=FovX,
            FoVy=FovY,
            image_width=image_width,
            image_height=image_height,
            image_path=str(image_path),
            image_name=image_path.name,
            uid=cam_idx,
            scale=1.0,                           # 缩放（默认）
            ncc_scale=1.0,                       # NCC缩放（默认）
            preload_img=True,                    # 预加载图像
            data_device="cuda"
        )

        return camera

    def _load_single_pointcloud(self, ply_path: Path) -> Dict:
        """加载单个PLY点云文件"""
        try:
            ply_data = PlyData.read(str(ply_path))
            vertex = ply_data['vertex']

            # 提取坐标
            points = np.stack([
                vertex['x'].astype(np.float32),
                vertex['y'].astype(np.float32),
                vertex['z'].astype(np.float32)
            ], axis=1)

            # 提取颜色 (u1 -> float32, [0,255] -> [0,1])
            colors = np.stack([
                vertex['red'].astype(np.float32),
                vertex['green'].astype(np.float32),
                vertex['blue'].astype(np.float32)
            ], axis=1) / 255.0

            # 提取法线（即使是0也读取）
            normals = np.stack([
                vertex['nx'].astype(np.float32),
                vertex['ny'].astype(np.float32),
                vertex['nz'].astype(np.float32)
            ], axis=1)

            return {
                "points": points,
                "colors": colors,
                "normals": normals
            }

        except Exception as e:
            raise Exception(f"Failed to load PLY file {ply_path}: {e}")

    def _merge_all_pointclouds(self) -> BasicPointCloud:
        """合并所有点云作为场景的初始点云"""
        pointclouds_dir = self.dataset_path / "pointscloud"
        ply_files = sorted(pointclouds_dir.glob("*.ply"))

        if not ply_files:
            raise FileNotFoundError(f"No PLY files found in {pointclouds_dir}")

        all_points = []
        all_colors = []
        all_normals = []

        print(f"🔄 Merging {len(ply_files)} point clouds...")

        for ply_file in ply_files:
            try:
                pcd_data = self._load_single_pointcloud(ply_file)
                all_points.append(pcd_data["points"])
                all_colors.append(pcd_data["colors"])
                all_normals.append(pcd_data["normals"])

            except Exception as e:
                print(f"⚠️  Failed to load {ply_file}: {e}")
                continue

        if not all_points:
            raise Exception("No valid point clouds loaded!")

        # 合并所有点云
        merged_points = np.vstack(all_points)
        merged_colors = np.vstack(all_colors)
        merged_normals = np.vstack(all_normals)

        print(f"✅ Merged point cloud: {len(merged_points)} points")

        # 可选：下采样点云
        # if len(merged_points) > 100000:
        #     print("🔽 Downsampling large point cloud...")
        #     indices = np.random.choice(len(merged_points), 1000000, replace=False)
        #     merged_points = merged_points[indices]
        #     merged_colors = merged_colors[indices]
        #     merged_normals = merged_normals[indices]
        #     print(f"   Downsampled to {len(merged_points)} points")

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(merged_points)
        pcd.colors = o3d.utility.Vector3dVector(merged_colors)
        pcd.normals = o3d.utility.Vector3dVector(merged_normals)

        # output_path = self.dataset_path / "points3D.ply"
        o3d.io.write_point_cloud(str(output_path), pcd)

        return BasicPointCloud(
            points=merged_points,
            colors=merged_colors,
            normals=merged_normals
        )

    def get_point_cloud_for_frame(self, frame_idx: int) -> Optional[BasicPointCloud]:
        """获取特定帧对应的点云（用于逐帧处理）"""
        if frame_idx >= len(self.cameras_data):
            return None

        # 获取对应的点云文件
        cam_data = self.cameras_data[frame_idx]
        image_name = cam_data["image_name"]
        base_name = Path(image_name).stem

        pointclouds_dir = self.dataset_path / "pointclouds"
        pointcloud_path = pointclouds_dir / f"{base_name}.ply"

        if not pointcloud_path.exists():
            return None

        try:
            pcd_data = self._load_single_pointcloud(pointcloud_path)
            return BasicPointCloud(
                points=pcd_data["points"],
                colors=pcd_data["colors"],
                normals=pcd_data["normals"]
            )
        except Exception as e:
            print(f"⚠️  Failed to load point cloud for frame {frame_idx}: {e}")
            return None


def readRealPointCloudDatasetInfo(path, white_background, eval):
    """
    PGSR兼容的数据集读取函数
    替换原始的readColmapSceneInfo函数
    """
    print(f"🚀 Initializing RealPointCloudDataset from: {path}")
    pc_path = os.path.join(path, "fused2.ply")
    dense_pc_path = os.path.join(path, "merged.ply")
    # colmap点云与真实点云配准
    source = o3d.io.read_point_cloud(pc_path)
    target = o3d.io.read_point_cloud(dense_pc_path)

    # 粗配准（可选：基于特征）
    trans_init = np.eye(4)  # 或用RANSAC得到

    # ICP 精细配准
    reg_p2p = o3d.pipelines.registration.registration_icp(
        source, target, max_correspondence_distance=0.1, init=trans_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint())
    #print(reg_p2p.transformation)

    # 应用变换
    source_aligned = source.transform(reg_p2p.transformation)
    # o3d.visualization.draw_geometries([source, target])
    # o3d.io.write_point_cloud("source_aligned.ply", source)
    results = match_point_clouds(source_aligned, target, path)
    pcd = o3d.io.read_point_cloud(results['output_file'])

    # dense_pc_path = os.path.join(path, "merged.ply")
    # ply = o3d.io.read_point_cloud(dense_pc_path)

    dataset = RealPointCloudDataset(path, white_background, eval)
    if len(dataset.train_cameras) == 0:
        raise ValueError("❌ No training cameras available!")
    dataset.add_point_cloud(pcd)

    scene_info = {
        "point_cloud": dataset.point_cloud,
        "train_cameras": dataset.train_cameras,
        "test_cameras": dataset.test_cameras,
        "nerf_normalization": {"translate": np.array([0.0, 0.0, 0.0]), "radius": 1.0},
        "ply_path": str(dataset.dataset_path / "points3D.ply")
    }

    print("✅ Scene info created successfully")
    return scene_info