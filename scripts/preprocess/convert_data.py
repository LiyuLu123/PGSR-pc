#!/usr/bin/env python3
"""
将激光雷达+相机数据转换为PGSR Real Point Cloud格式

输入数据格式：
input_folder/
├── IMG_001.jpg          # 已去畸变的图像
├── IMG_001.pcd          # 点云文件（全局坐标系）
└── ...

外参文件格式（可选）：
cameras.txt/json         # 包含所有相机参数的JSON文件

输出PGSR格式：
output_folder/
├── cameras.json         # 所有相机参数
├── images/              # 图像文件
└── pointclouds/         # 点云文件（PLY格式）
"""

import os
import json
import numpy as np
import glob
import shutil
from pathlib import Path
import logging
from typing import Dict, List, Optional, Tuple
import open3d as o3d
from plyfile import PlyData, PlyElement



class DatasetConverter:
    """LiDAR-Camera数据集到PGSR格式的转换器"""

    def load_calibration_params(self, json_path: str):
        """从JSON文件加载标定参数"""
        with open(json_path, 'r') as f:
            data = json.load(f)

        if "intrinsics" in data:
            intrinsics = data["intrinsics"]["matrix"]
            camera_matrix = np.array(intrinsics)
        elif "default_intrinsics" in data:
            intr = data["default_intrinsics"]
            camera_matrix = np.array([
                [intr["fx"], 0.0, intr["cx"]],
                [0.0, intr["fy"], intr["cy"]],
                [0.0, 0.0, 1.0]
            ])

        # 加载外参
        if "extrinsics" in data:
            extrinsics = data["extrinsics"]["matrix"]
            T_camera_to_lidar = np.array(extrinsics)
        else:
            # 如果没有提供外参，使用默认值
            T_camera_to_lidar = np.array([
                [-0.652455, -0.719251, -0.238706, -0.00339664],
                [0.332555, 0.0112989, -0.943016, -0.0144729],
                [0.680962, -0.694658, 0.231819, -0.0489158],
                [0, 0, 0, 1]
            ])
        return camera_matrix, T_camera_to_lidar
    def __init__(self, input_folder: str, output_folder: str,
                 img_width: int = 1957, img_height: int = 1065):
        """
        初始化转换器

        Args:
            input_folder: 输入数据文件夹
            output_folder: 输出数据文件夹
            img_width: 图像宽度
            img_height: 图像高度
        """
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.img_width = img_width
        self.img_height = img_height

        camera_defaulat_path = os.path.join(self.input_folder, 'camera_defaulat.json')
        self.camera_matrix, self.T_camera_to_lidar = self.load_calibration_params(camera_defaulat_path)
        self._setup_logging()

    def load_camera_params_from_json(self, json_path: str) -> Tuple[Dict[str, dict], dict]:
        """
        从JSON文件加载相机参数

        Args:
            json_path: JSON文件路径

        Returns:
            (相机参数字典, 共享内参)
        """

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load JSON file {json_path}: {e}")

        if "cameras" not in data:
            raise ValueError("JSON file must contain 'cameras' field")

        cameras = data["cameras"]
        if not cameras:
            raise ValueError("No cameras found in JSON file")

        # 建立图片名到相机参数的映射
        camera_map = {}
        for cam in cameras:
            if "image_name" not in cam:
                continue
            camera_map[cam["image_name"]] = cam

        # 获取共享内参（使用第一个相机的内参）
        first_cam = cameras[0]
        self.img_width = first_cam.get("width", self.img_width)
        self.img_height = first_cam.get("height", self.img_height)
        if "intrinsics" in first_cam:
            shared_intrinsics = first_cam["intrinsics"].copy()
        else:
            # 如果JSON中没有内参，使用默认内参
            fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
            cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]
            shared_intrinsics = {
                "fx": float(fx), "fy": float(fy),
                "cx": float(cx), "cy": float(cy)
            }

        return camera_map, shared_intrinsics,self.img_width, self.img_height

    def find_image_files(self) -> List[Path]:
        """查找所有图像文件"""
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
        image_files = []

        for ext in extensions:
            image_files.extend(self.input_folder.glob(ext))

        image_files = sorted(image_files)

        if not image_files:
            raise ValueError(f"No image files found in {self.images_folder}")

        return image_files

    def parse_pose_file(self, pose_file: Path) -> np.ndarray:
        """
        解析位姿文件（.cam格式）

        Args:
            pose_file: 位姿文件路径

        Returns:
            4x4变换矩阵
        """
        try:
            with open(pose_file, 'r') as f:
                line = f.readline().strip()

            if not line:
                raise ValueError(f"Empty pose file: {pose_file}")

            values = list(map(float, line.split()))

            if len(values) != 12:
                raise ValueError(f"Expected 12 values in pose file, got {len(values)}")

            # 提取平移和旋转
            tx, ty, tz = values[0:3]
            r00, r01, r02 = values[3:6]
            r10, r11, r12 = values[6:9]
            r20, r21, r22 = values[9:12]

            # 构建4x4变换矩阵
            pose = np.array([
                [r00, r01, r02, tx],
                [r10, r11, r12, ty],
                [r20, r21, r22, tz],
                [0, 0, 0, 1]
            ])

            return pose

        except Exception as e:
            raise ValueError(f"Failed to parse pose file {pose_file}: {e}")

    def compute_camera_pose_from_lidar(self, T_world2lidar: np.ndarray) -> Tuple[List[List[float]], List[float]]:
        """
        从雷达位姿计算相机位姿（PGSR格式）

        Args:
            T_world2lidar: 雷达在世界坐标系中的位姿矩阵

        Returns:
            (旋转矩阵R, 平移向量t) - 世界到相机的变换
        """
        # 计算相机位姿
        T_lidar_to_camera = self.T_camera_to_lidar
        camera_pose = T_world2lidar @ T_lidar_to_camera

        # 转换为PGSR格式（世界到相机的变换）
        R_world_to_cam = camera_pose[:3, :3].T
        t_world_to_cam = -R_world_to_cam @ camera_pose[:3, 3]

        return R_world_to_cam.tolist(), t_world_to_cam.tolist()

    def convert_pcd_to_ply(self, pcd_file: Path, ply_file: Path) -> bool:
        """
        将PCD文件转换为PLY格式

        Args:
            pcd_file: 输入PCD文件路径
            ply_file: 输出PLY文件路径

        Returns:
            转换是否成功
        """

        try:
            # 读取PCD文件
            pcd = o3d.io.read_point_cloud(str(pcd_file))

            if len(pcd.points) == 0:
                self.logger.warning(f"Empty point cloud: {pcd_file}")
                return False

            points = np.asarray(pcd.points, dtype=np.float32)
            colors = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else np.ones((len(points), 3)) * 0.5
            normals = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else np.zeros_like(points)

            # 确保颜色在0-255范围
            if colors.max() <= 1.0:
                colors_255 = np.clip(colors * 255, 0, 255).astype(np.uint8)
            else:
                colors_255 = np.clip(colors, 0, 255).astype(np.uint8)

            # 创建PLY数据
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
            ply_data.write(str(ply_file))

            return True

        except Exception as e:
            return False

    def create_output_directories(self):
        """创建输出目录"""
        self.output_folder.mkdir(parents=True, exist_ok=True)
        (self.output_folder / "images").mkdir(exist_ok=True)
        (self.output_folder / "pointclouds").mkdir(exist_ok=True)

    def convert_with_json_params(self, json_path: str) -> bool:
        """
        使用JSON参数文件进行转换

        Args:
            json_path: JSON参数文件路径

        Returns:
            转换是否成功
        """

        # 加载相机参数
        camera_map, shared_intrinsics, width, height = self.load_camera_params_from_json(json_path)

        # 创建输出目录
        self.create_output_directories()

        # 查找图像文件
        image_files = self.find_image_files()

        cameras_data = []
        processed_count = 0

        for idx, img_path in enumerate(image_files):
            img_name = img_path.name
            base_name = img_path.stem

            # 检查是否有对应的相机参数
            if img_name not in camera_map:
                continue

            # 检查PCD文件
            pcd_file = self.input_folder / f"{base_name}.pcd"
            if not pcd_file.exists():
                continue

            try:
                # 获取相机参数
                cam_param = camera_map[img_name]

                # 创建相机数据
                cam_data = {
                    "camera_id": processed_count,
                    "image_name": img_name,
                    "width": width,
                    "height": height,
                    "intrinsics": shared_intrinsics,
                    "extrinsics": cam_param.get("extrinsics", {})
                }

                # 验证外参完整性
                if "R" not in cam_data["extrinsics"] or "t" not in cam_data["extrinsics"]:
                    continue

                cameras_data.append(cam_data)

                # 复制图像文件
                dst_img_path = self.output_folder / "images" / img_name
                shutil.copy2(img_path, dst_img_path)

                # 转换点云文件
                dst_pcd_path = self.output_folder / "pointclouds" / f"{base_name}.ply"
                self.convert_pcd_to_ply(pcd_file, dst_pcd_path)
                processed_count += 1

            except Exception as e:
                continue

        if processed_count == 0:
            return False

        # 保存相机参数
        cameras_json = {"cameras": cameras_data}
        cameras_json_path = self.output_folder / "cameras.json"

        with open(cameras_json_path, 'w', encoding='utf-8') as f:
            json.dump(cameras_json, f, indent=2, ensure_ascii=False)

        return True

    def convert_with_pose_files(self) -> bool:
        """
        使用传统的位姿文件进行转换（.cam文件）

        Returns:
            转换是否成功
        """

        # 创建输出目录
        self.create_output_directories()

        # 查找图像文件
        image_files = self.find_image_files()

        cameras_data = []
        processed_count = 0

        for idx, img_path in enumerate(image_files):
            img_name = img_path.name
            base_name = img_path.stem

            # 检查必需文件
            cam_file = img_path.with_suffix(img_path.suffix + '.cam')
            pcd_file = self.input_folder / f"{base_name}.pcd"

            try:
                # 解析雷达位姿
                T_world2lidar = self.parse_pose_file(cam_file)

                # 计算相机位姿
                R, t = self.compute_camera_pose_from_lidar(T_world2lidar)

                # 提取相机内参
                fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
                cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]

                # 创建相机参数
                cam_data = {
                    "camera_id": processed_count,
                    "image_name": img_name,
                    "width": self.img_width,
                    "height": self.img_height,
                    "intrinsics": {
                        "fx": float(fx), "fy": float(fy),
                        "cx": float(cx), "cy": float(cy)
                    },
                    "extrinsics": {
                        "R": R,
                        "t": t
                    }
                }
                cameras_data.append(cam_data)

                # 复制图像文件
                dst_img_path = self.output_folder / "images" / img_name
                shutil.copy2(img_path, dst_img_path)

                # 转换点云文件
                dst_pcd_path = self.output_folder / "pointclouds" / f"{base_name}.ply"
                self.convert_pcd_to_ply(pcd_file, dst_pcd_path)
                processed_count += 1

            except Exception as e:
                continue

        if processed_count == 0:
            return False

        # 保存相机参数
        cameras_json = {"cameras": cameras_data}
        cameras_json_path = self.output_folder / "cameras.json"

        with open(cameras_json_path, 'w', encoding='utf-8') as f:
            json.dump(cameras_json, f, indent=2, ensure_ascii=False)

        return True

    def convert(self, json_params_path: Optional[str] = None) -> bool:
        """
        执行数据集转换

        Args:
            json_params_path: JSON参数文件路径（可选）

        Returns:
            转换是否成功
        """

        try:
            if json_params_path and os.path.exists(json_params_path):
                return self.convert_with_json_params(json_params_path)


        except Exception as e:
            return False


def validate_dataset(dataset_path: str) -> bool:
    """
    验证转换后的数据集

    Args:
        dataset_path: 数据集路径

    Returns:
        验证是否通过
    """
    dataset_path = Path(dataset_path)

    # 检查基本结构
    required_files = ["cameras.json"]
    required_dirs = ["images", "pointclouds"]

    for file in required_files:
        if not (dataset_path / file).exists():
            print(f"❌ Missing required file: {file}")
            return False

    for dir_name in required_dirs:
        if not (dataset_path / dir_name).exists():
            print(f"❌ Missing required directory: {dir_name}")
            return False

    # 检查cameras.json
    try:
        with open(dataset_path / "cameras.json", 'r') as f:
            cameras_data = json.load(f)

        if "cameras" not in cameras_data:
            print("❌ cameras.json missing 'cameras' field")
            return False

        cameras = cameras_data["cameras"]
        print(f"✅ Found {len(cameras)} cameras in cameras.json")

        # 检查文件一致性
        image_dir = dataset_path / "images"
        pointcloud_dir = dataset_path / "pointclouds"

        image_files = list(image_dir.glob("*"))
        pointcloud_files = list(pointcloud_dir.glob("*.ply"))

        print(f"✅ Found {len(image_files)} images")
        print(f"✅ Found {len(pointcloud_files)} point clouds")

        if len(cameras) != len(image_files):
            print(f"⚠️  Camera count ({len(cameras)}) != Image count ({len(image_files)})")

        return True

    except Exception as e:
        print(f"❌ Error validating cameras.json: {e}")
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Convert LiDAR-Camera data to PGSR Real Point Cloud format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 使用JSON参数文件转换
  python convert_data.py --input ./raw_data --output ./pgsr_data --json-params cameras.json

  # 使用.cam位姿文件转换（传统方式）
  python convert_data.py --input ./raw_data --output ./pgsr_data

  # 转换后验证数据集
  python convert_data.py --validate ./pgsr_data
        """
    )

    parser.add_argument("--input", help="Input folder containing camera data")
    parser.add_argument("--output", help="Output folder for PGSR dataset")
    parser.add_argument("--width", type=int, default=1957, help="Image width (default: 1957)")
    parser.add_argument("--height", type=int, default=1065, help="Image height (default: 1065)")
    parser.add_argument("--json-params", help="JSON file containing camera parameters")

    args = parser.parse_args()

    # 验证数据集

    # 检查必需参数
    if not args.input or not args.output:
        parser.error("--input and --output are required for conversion")

    # 检查输入文件夹
    if not os.path.exists(args.input):
        print(f"❌ Input folder does not exist: {args.input}")
        return

    # 执行转换
    converter = DatasetConverter(
        input_folder=args.input,
        output_folder=args.output,
        img_width=args.width,
        img_height=args.height
    )

    success = converter.convert(json_params_path=args.json_params)

    if success:
        print(f"\n🎉 Conversion successful!")
        print(f"📂 Dataset saved to: {args.output}")
        print(f"🚀 Train PGSR with: python train.py -s {args.output} -m ./output_model")

        # 自动验证
        print(f"\n🔍 Validating converted dataset...")
        if validate_dataset(args.output):
            print("✅ Dataset validation passed!")
        else:
            print("⚠️  Dataset validation failed, but conversion completed")
    else:
        print(f"\n❌ Conversion failed!")
        print(f"📝 Check the log messages above for details")


if __name__ == "__main__":
    main()