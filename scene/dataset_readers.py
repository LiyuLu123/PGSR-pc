#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
import json
import numpy as np
from PIL import Image
import open3d as o3d
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
from scene.gaussian_model import BasicPointCloud
from pathlib import Path
from plyfile import PlyData, PlyElement
import struct


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: float
    FovX: float
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    def intensity_to_rgb(intensity):
        """将强度值转换为RGB颜色"""
        # 归一化强度到 [0, 1]
        intensity_norm = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-8)

        # 使用 colormap 转换为 RGB (这里使用简单的灰度)
        rgb = np.stack([intensity_norm, intensity_norm, intensity_norm], axis=1)
        return rgb.astype(np.float32)

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}


def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx + 1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos


def read_pointcloud_with_intensity(pointcloud_path):
    """
    读取不带颜色和法线的点云，并将强度转换为RGB颜色
    :param pointcloud_path: 点云文件路径
    :return: BasicPointCloud对象，包括位置、颜色和法线
    """
    file_ext = os.path.splitext(pointcloud_path)[1].lower()

    if file_ext == '.ply':
        return read_ply_pointcloud(pointcloud_path)
    else:
        return read_text_xyzi_pointcloud(pointcloud_path)


def read_ply_pointcloud(pointcloud_path):
    """读取PLY格式点云"""
    try:
        plydata = PlyData.read(pointcloud_path)
        vertices = plydata['vertex']

        # 提取坐标
        points = np.column_stack([
            vertices['x'].astype(np.float32),
            vertices['y'].astype(np.float32),
            vertices['z'].astype(np.float32)
        ])
        available_fields = vertices.data.dtype.names
        # 尝试读取颜色
        if all(field in available_fields for field in ['red', 'green', 'blue']):
            print("📊 Found RGB color data")
            colors = np.column_stack([
                vertices['red'].astype(np.float32),
                vertices['green'].astype(np.float32),
                vertices['blue'].astype(np.float32)
            ])
            # 如果颜色值在0-255范围，归一化到0-1
            if colors.max() > 1.0:
                colors = colors / 255.0

        elif 'intensity' in available_fields:
            print("📊 Found intensity data, converting to RGB")
            intensity = vertices['intensity'].astype(np.float32)
            colors = intensity_to_rgb(intensity)

        elif any(field in available_fields for field in ['r', 'g', 'b']):
            print("📊 Found r,g,b color data")
            colors = np.column_stack([
                vertices['r'].astype(np.float32),
                vertices['g'].astype(np.float32),
                vertices['b'].astype(np.float32)
            ])
            if colors.max() > 1.0:
                colors = colors / 255.0

        else:
            print("📊 No color data found, using default gray")
            colors = np.ones((len(points), 3), dtype=np.float32) * 0.5

        # 尝试读取法线
        if all(field in available_fields for field in ['nx', 'ny', 'nz']):
            print("📊 Found normal data")
            normals = np.column_stack([
                vertices['nx'].astype(np.float32),
                vertices['ny'].astype(np.float32),
                vertices['nz'].astype(np.float32)
            ])
        elif all(field in available_fields for field in ['normal_x', 'normal_y', 'normal_z']):
            print("📊 Found normal_x,y,z data")
            normals = np.column_stack([
                vertices['normal_x'].astype(np.float32),
                vertices['normal_y'].astype(np.float32),
                vertices['normal_z'].astype(np.float32)
            ])
        else:
            print("📊 No normal data found, using zeros")
            normals = np.zeros((len(points), 3), dtype=np.float32)

        print(f"✅ Successfully loaded PLY: {len(points)} points")
        return BasicPointCloud(points=points, colors=colors, normals=normals)


    except Exception as e:
        print(f"Error reading PLY file {pointcloud_path}: {e}")
        raise

def read_text_xyzi_pointcloud(pointcloud_path):
    """读取文本格式XYZI点云"""
    points = []
    intensity = []

    try:
        # 尝试不同编码
        encodings = ['utf-8', 'latin-1', 'cp1252', 'ascii']
        file_content = None

        for encoding in encodings:
            try:
                with open(pointcloud_path, 'r', encoding=encoding) as file:
                    file_content = file.readlines()
                break
            except UnicodeDecodeError:
                continue

        if file_content is None:
            raise Exception(f"Could not read file with any encoding: {pointcloud_path}")

        for line in file_content:
            values = line.strip().split()
            if len(values) < 4:
                continue  # 跳过无效行

            # 读取x, y, z, intensity
            x, y, z = map(float, values[:3])
            i = float(values[3])  # 强度

            points.append([x, y, z])
            intensity.append(i)

        points = np.array(points, dtype=np.float32)
        intensity = np.array(intensity, dtype=np.float32)

        # 将强度转换为颜色
        colors = intensity_to_rgb(intensity)
        normals = np.zeros((points.shape[0], 3), dtype=np.float32)

        return BasicPointCloud(points=points, colors=colors, normals=normals)

    except Exception as e:
        print(f"Error reading text point cloud {pointcloud_path}: {e}")
        raise
def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['r'], vertices['g'], vertices['b']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('r', 'u1'), ('g', 'u1'), ('b', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readColmapSceneInfo(path, images, eval, llffhold=8):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readColmapCameras(cam_extrinsics, cam_intrinsics, os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key=lambda x: x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0", "points3D.ply")
    bin_path = os.path.join(path, "sparse/0", "points3D.bin")
    txt_path = os.path.join(path, "sparse/0", "points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                                        image_path=image_path, image_name=image_name, width=image.size[0],
                                        height=image.size[1]))

    return cam_infos


def readNerfSyntheticInfo(path, white_background, eval, llffhold=8, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)

    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")

        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


# ========== 真实点云支持代码开始 ==========

def readRealPointCloudSceneInfo(path, images, eval=False, llffhold=8):
    """
    读取真实点云场景信息

    数据结构要求：
    path/
    ├── cameras.json          # 相机参数文件
    ├── images/               # 已去畸变的图像
    │   ├── 001.jpg
    │   └── ...
    └── pointclouds/          # 每张图片对应的真实点云
        ├── 001.ply
        └── ...
    """
    print("Reading Real Point Cloud Scene Info...")

    # 1. 读取相机参数
    cameras_file = os.path.join(path, "cameras.json")
    if not os.path.exists(cameras_file):
        raise FileNotFoundError(f"cameras.json not found in {path}")

    with open(cameras_file, 'r') as f:
        cameras_data = json.load(f)

    if 'cameras' in cameras_data:
        cameras_data = cameras_data['cameras']

    print(f"Found {len(cameras_data)} cameras in cameras.json")

    # 2. 读取相机信息
    reading_dir = "images" if images is None else images
    images_folder = os.path.join(path, reading_dir)

    if not os.path.exists(images_folder):
        raise FileNotFoundError(f"Images folder not found: {images_folder}")

    cam_infos_unsorted = readRealPointCloudCameras(cameras_data, images_folder)
    cam_infos = sorted(cam_infos_unsorted, key=lambda x: x.image_name)

    # 3. 设置训练/测试集
    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    print(f"Using {len(train_cam_infos)} cameras for training, {len(test_cam_infos)} for testing")

    # 4. 计算场景归一化参数
    nerf_normalization = getNerfppNorm(train_cam_infos)

    # 5. 读取并合并真实点云
    pointclouds_folder = os.path.join(path, "pointclouds")
    if not os.path.exists(pointclouds_folder):
        raise FileNotFoundError(f"Point clouds folder not found: {pointclouds_folder}")

    try:
        pcd = readAndMergeRealPointClouds(cameras_data, pointclouds_folder)
        print(f"Successfully merged point clouds: {len(pcd.points)} points")
    except Exception as e:
        print(f"Error loading point clouds: {e}")
        raise

    # 6. 保存合并后的点云
    merged_ply_path = os.path.join(path, "merged_real_pointcloud.ply")
    saveRealPointCloudPLY(pcd, merged_ply_path)

    # 7. 创建场景信息
    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=merged_ply_path
    )

    return scene_info


def readRealPointCloudCameras(cameras_data, images_folder):
    """读取真实点云相机信息"""
    cam_infos = []

    for idx, cam_data in enumerate(cameras_data):
        sys.stdout.write(f'\rReading camera {idx + 1}/{len(cameras_data)}: {cam_data["image_name"]}')
        sys.stdout.flush()

        # 图像路径
        image_path = os.path.join(images_folder, cam_data['image_name'])
        if not os.path.exists(image_path):
            print(f"\nWarning: Image not found: {image_path}")
            continue

        # 读取图像获取尺寸
        try:
            pil_image = Image.open(image_path)
            width, height = pil_image.size
        except Exception as e:
            print(f"\nError reading image {image_path}: {e}")
            continue

        # 相机内参
        intrinsics = cam_data['intrinsics']
        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']

        # 计算视场角
        FovX = focal2fov(fx, width)
        FovY = focal2fov(fy, height)

        # 相机外参
        extrinsics = cam_data['extrinsics']
        R = np.array(extrinsics['R'], dtype=np.float32)
        T = np.array(extrinsics['t'], dtype=np.float32)

        # 创建相机信息
        cam_info = CameraInfo(
            uid=idx,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            image=pil_image,
            image_path=image_path,
            image_name=cam_data['image_name'],
            width=width,
            height=height
        )

        cam_infos.append(cam_info)

    sys.stdout.write('\n')
    return cam_infos


def readAndMergeRealPointClouds(cameras_data, pointclouds_folder):
    """读取并合并真实点云（更新强度到RGB）"""
    print("Loading and merging real point clouds...")

    all_points = []
    all_colors = []
    all_normals = []

    for idx, cam_data in enumerate(cameras_data):
        sys.stdout.write(f'\rProcessing point cloud {idx+1}/{len(cameras_data)}')
        sys.stdout.flush()

        # 查找对应的点云文件
        image_name = cam_data['image_name']
        base_name = os.path.splitext(image_name)[0]

        # 尝试多种命名方式
        pointcloud_candidates = [
            os.path.join(pointclouds_folder, f"{base_name}.ply"),
            os.path.join(pointclouds_folder, f"{base_name}.pcd"),
            os.path.join(pointclouds_folder, f"{idx:06d}.ply"),
            os.path.join(pointclouds_folder, f"{idx:06d}.pcd")
        ]

        pointcloud_path = None
        for candidate in pointcloud_candidates:
            if os.path.exists(candidate):
                pointcloud_path = candidate
                break

        if pointcloud_path is None:
            print(f"\nWarning: No point cloud found for {image_name}")
            continue

        # 读取点云（假设现在返回 RGB 颜色）
        pcd = read_pointcloud_with_intensity(pointcloud_path)

        all_points.append(pcd.points)
        all_colors.append(pcd.colors)
        all_normals.append(pcd.normals)

    sys.stdout.write('\n')

    if not all_points:
        raise ValueError("No valid point clouds found!")

    # 合并所有点云
    print("Merging all point clouds...")
    merged_points = np.vstack(all_points)
    merged_colors = np.vstack(all_colors)
    merged_normals = np.vstack(all_normals)

    return BasicPointCloud(
        points=merged_points,
        colors=merged_colors,
        normals=merged_normals
    )


def loadSinglePointCloud(file_path):
    """加载单个点云文件"""
    if file_path.endswith('.ply'):
        return loadPLYPointCloud(file_path)
    elif file_path.endswith('.pcd'):
        return loadPCDPointCloud(file_path)
    else:
        raise ValueError(f"Unsupported point cloud format: {file_path}")


def loadPLYPointCloud(file_path):
    """加载PLY格式点云"""
    plydata = PlyData.read(file_path)
    vertices = plydata['vertex']

    # 提取坐标
    points = np.column_stack([vertices['x'], vertices['y'], vertices['z']])

    # 提取颜色
    if all(field in vertices.dtype.names for field in ['red', 'green', 'blue']):
        colors = np.column_stack([vertices['red'], vertices['green'], vertices['blue']])
        if colors.max() > 1:
            colors = colors / 255.0
    else:
        colors = np.ones((len(points), 3)) * 0.5

    # 提取法向量
    if all(field in vertices.dtype.names for field in ['nx', 'ny', 'nz']):
        normals = np.column_stack([vertices['nx'], vertices['ny'], vertices['nz']])
    else:
        normals = np.zeros_like(points)

    return points.astype(np.float32), colors.astype(np.float32), normals.astype(np.float32)


def loadPCDPointCloud(file_path):
    """加载PCD格式点云"""
    try:
        pcd = o3d.io.read_point_cloud(file_path)

        points = np.asarray(pcd.points, dtype=np.float32)
        colors = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else np.ones((len(points), 3)) * 0.5
        normals = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else np.zeros_like(points)

        return points, colors, normals
    except ImportError:
        raise ImportError("open3d is required for PCD files. Install: pip install open3d")


def downsamplePointCloud(points, colors, normals, voxel_size=0.02):
    max_points=30000    #取消下采样
    """点云下采样"""
    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        pcd.normals = o3d.utility.Vector3dVector(normals)

        # 统计滤波去除离群点
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        # 体素下采样
        if len(pcd.points) > max_points:
            pcd = pcd.voxel_down_sample(voxel_size)

        # 随机下采样
        if len(pcd.points) > max_points:
            indices = np.random.choice(len(pcd.points), max_points, replace=False)
            pcd = pcd.select_by_index(indices)

        return (np.asarray(pcd.points, dtype=np.float32),
                np.asarray(pcd.colors, dtype=np.float32),
                np.asarray(pcd.normals, dtype=np.float32))

    except ImportError:
        # 简单随机下采样
        if len(points) > max_points:
            indices = np.random.choice(len(points), max_points, replace=False)
            return points[indices], colors[indices], normals[indices]
        return points, colors, normals


def saveRealPointCloudPLY(pcd, output_path):
    """保存合并后的点云为PLY格式"""
    points = pcd.points
    colors = pcd.colors
    normals = pcd.normals

    # 确保颜色在0-255范围
    colors_255 = np.clip(colors * 255, 0, 255).astype(np.uint8)

    vertices = np.array([
        (points[i, 0], points[i, 1], points[i, 2],
         normals[i, 0], normals[i, 1], normals[i, 2],
         colors_255[i, 0], colors_255[i, 1], colors_255[i, 2])
        for i in range(len(points))
    ], dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
    ])

    vertex_element = PlyElement.describe(vertices, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(output_path)

    print(f"Saved merged point cloud to: {output_path}")


# ========== 真实点云支持代码结束 ==========
