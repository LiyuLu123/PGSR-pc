#!/usr/bin/env python3
"""
将激光雷达+相机数据转换为PGSR Real Point Cloud格式

输入数据格式（你的原始数据）：
input_folder/
├── IMG_001.jpg          # 已去畸变的图像
├── IMG_001.jpg.cam      # 雷达位姿文件
├── IMG_001.pcd          # 点云文件（全局坐标系）
├── IMG_001.pcd.cam      # 点云位姿文件
└── ...

输出PGSR格式：
output_folder/
├── cameras.json         # 所有相机参数
├── images/              # 图像文件
│   ├── IMG_001.jpg
│   └── ...
└── pointclouds/         # 点云文件
    ├── IMG_001.ply
    └── ...
"""

import os
import json
import numpy as np
import glob
import shutil
from pathlib import Path


def convert_lidar_camera_to_pgsr(input_folder, output_folder,
                                 img_width=1920, img_height=1080,
                                 camera_matrix=None, T_ItoC=None):
    """
    转换激光雷达+相机数据为PGSR格式

    Args:
        input_folder: 原始数据文件夹
        output_folder: 输出PGSR数据集文件夹
        img_width, img_height: 图像尺寸
        camera_matrix: 相机内参矩阵（去畸变后）
        T_ItoC: 相机到雷达外参矩阵
    """
    print(f"Converting LiDAR-Camera dataset:")
    print(f"  Input:  {input_folder}")
    print(f"  Output: {output_folder}")

    # 默认参数（根据你提供的数据）
    if camera_matrix is None:
        camera_matrix = np.array([
            [874.9433240951822, 0.0, 931.2087330172046],
            [0.0, 881.4792867500203, 550.2041345793941],
            [0.0, 0.0, 1.0]
        ])

    if T_ItoC is None:
        T_ItoC = np.array([
            [-0.652455, -0.719251, -0.238706, -0.00339664],
            [0.332555, 0.0112989, -0.943016, -0.0144729],
            [0.680962, -0.694658, 0.231819, -0.0489158],
            [0, 0, 0, 1]
        ])

        # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(os.path.join(output_folder, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "pointclouds"), exist_ok=True)

    # 收集所有图像文件
    image_files = sorted(glob.glob(os.path.join(input_folder, "*.jpg")))
    print(f"Found {len(image_files)} image files")

    if len(image_files) == 0:
        raise ValueError(f"No .jpg files found in {input_folder}")

    cameras_data = []
    processed_count = 0

    # 处理每张图片
    for idx, img_path in enumerate(image_files):
        img_name = os.path.basename(img_path)
        base_name = os.path.splitext(img_name)[0]

        print(f"Processing {idx + 1}/{len(image_files)}: {img_name}")

        # 检查必需文件
        cam_file = img_path + ".cam"
        pcd_file = os.path.join(input_folder, base_name + ".pcd")

        if not os.path.exists(cam_file):
            print(f"  Warning: No .cam file for {img_name}, skipping")
            continue

        if not os.path.exists(pcd_file):
            print(f"  Warning: No .pcd file for {img_name}, skipping")
            continue

        try:
            # 解析雷达位姿
            lidar_pose = parse_pose_file(cam_file)

            # 计算相机位姿
            T_CtoI = np.linalg.inv(T_ItoC)  # 雷达到相机的变换
            camera_pose = lidar_pose @ T_CtoI  # 相机在世界坐标系中的位姿

            # 转换为PGSR格式（世界到相机的变换）
            R_world_to_cam = camera_pose[:3, :3].T
            t_world_to_cam = -R_world_to_cam @ camera_pose[:3, 3]

            # 提取相机内参
            fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
            cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]

            # 创建相机参数
            cam_data = {
                "camera_id": processed_count,
                "image_name": img_name,
                "width": img_width,
                "height": img_height,
                "intrinsics": {
                    "fx": float(fx),
                    "fy": float(fy),
                    "cx": float(cx),
                    "cy": float(cy)
                },
                "extrinsics": {
                    "R": R_world_to_cam.tolist(),
                    "t": t_world_to_cam.tolist()
                }
            }
            cameras_data.append(cam_data)

            # 复制图像文件
            dst_img_path = os.path.join(output_folder, "images", img_name)
            shutil.copy2(img_path, dst_img_path)

            # 转换并复制点云文件
            dst_pcd_path = os.path.join(output_folder, "pointclouds", base_name + ".ply")
            convert_pcd_to_ply(pcd_file, dst_pcd_path)

            processed_count += 1
            print(f"  ✓ Processed successfully")

        except Exception as e:
            print(f"  ✗ Error processing {img_name}: {e}")
            continue

    if processed_count == 0:
        raise ValueError("No files were successfully processed!")

        # 保存相机参数
    cameras_json = {"cameras": cameras_data}
    cameras_json_path = os.path.join(output_folder, "cameras.json")
    with open(cameras_json_path, 'w') as f:
        json.dump(cameras_json, f, indent=2)

    print(f"\n✅ Conversion completed!")
    print(f"   Processed: {processed_count}/{len(image_files)} files")
    print(f"   Output dataset: {output_folder}")
    print(f"   Cameras file: {cameras_json_path}")
    print(f"\n🚀 Ready for PGSR training!")


def parse_pose_file(pose_file):
    """
    解析位姿文件（.cam格式）
    格式：tx ty tz r00 r01 r02 r10 r11 r12 r20 r21 r22
    """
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


def convert_pcd_to_ply(pcd_file, ply_file):
    """将PCD文件转换为PLY格式"""
    try:
        import open3d as o3d
        from plyfile import PlyData, PlyElement

        # 读取PCD文件
        pcd = o3d.io.read_point_cloud(pcd_file)

        if len(pcd.points) == 0:
            raise ValueError(f"Empty point cloud: {pcd_file}")

        points = np.asarray(pcd.points, dtype=np.float32)
        colors = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else np.ones((len(points), 3)) * 0.5
        normals = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else np.zeros_like(points)

        # 确保颜色在0-255范围
        colors_255 = np.clip(colors * 255, 0, 255).astype(np.uint8)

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
        ply_data.write(ply_file)

    except ImportError:
        raise ImportError("Required packages missing. Install: pip install open3d plyfile")
    except Exception as e:
        raise Exception(f"Failed to convert {pcd_file} to {ply_file}: {e}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert LiDAR-Camera data to PGSR Real Point Cloud format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""  
Examples:  
  python scripts/convert_data.py --input /path/to/camera_data --output /path/to/pgsr_dataset  
  python scripts/convert_data.py --input ./raw_data --output ./pgsr_data --width 1920 --height 1080  
        """
    )

    parser.add_argument("--input", required=True,
                        help="Input folder containing camera data")
    parser.add_argument("--output", required=True,
                        help="Output folder for PGSR dataset")
    parser.add_argument("--width", type=int, default=1920,
                        help="Image width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080,
                        help="Image height (default: 1080)")

    args = parser.parse_args()

    # 检查输入文件夹
    if not os.path.exists(args.input):
        print(f"❌ Input folder does not exist: {args.input}")
        return

        # 执行转换
    try:
        convert_lidar_camera_to_pgsr(
            input_folder=args.input,
            output_folder=args.output,
            img_width=args.width,
            img_height=args.height
        )
        print(f"\n✅ Success! Now you can train PGSR with:")
        print(f"   python train.py -s {args.output} -m ./output_model")

    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        return


if __name__ == "__main__":
    main()