import numpy as np
import os
from scipy.spatial.transform import Rotation


def create_colmap_data(images_data, cameras_data, points3d_data, output_dir):
    """
    创建COLMAP格式的数据文件

    Args:
        images_data: 图像数据 [{image_path, R, T, camera_id}, ...]
        cameras_data: 相机数据 [{camera_id, fx, fy, cx, cy, k1, k2, p1, p2, width, height}, ...]
        points3d_data: 点云数据 [{x, y, z, r, g, b}, ...]
        output_dir: 输出目录
    """

    # 创建输出目录
    sparse_dir = os.path.join(output_dir, "sparse", "0")
    os.makedirs(sparse_dir, exist_ok=True)

    # 1. 创建cameras.txt
    with open(os.path.join(sparse_dir, "cameras.txt"), "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(cameras_data)}\n")

        for cam in cameras_data:
            f.write(f"{cam['camera_id']} OPENCV {cam['width']} {cam['height']} "
                    f"{cam['fx']} {cam['fy']} {cam['cx']} {cam['cy']} "
                    f"{cam['k1']} {cam['k2']} {cam['p1']} {cam['p2']}\n")

    # 2. 创建images.txt
    with open(os.path.join(sparse_dir, "images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(images_data)}\n")

        for i, img in enumerate(images_data, 1):
            # 将旋转矩阵转换为四元数
            if img['R'].shape == (3, 3):
                rot = Rotation.from_matrix(img['R'])
                quat = rot.as_quat()  # [x, y, z, w]
                qw, qx, qy, qz = quat[3], quat[0], quat[1], quat[2]  # COLMAP格式
            else:
                qw, qx, qy, qz = img['R']  # 如果已经是四元数

            tx, ty, tz = img['T']

            f.write(f"{i} {qw} {qx} {qy} {qz} {tx} {ty} {tz} "
                    f"{img['camera_id']} {os.path.basename(img['image_path'])}\n")
            f.write("\n")  # 空行表示没有2D特征点

    # 3. 创建points3D.txt
    with open(os.path.join(sparse_dir, "points3D.txt"), "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        f.write(f"# Number of points: {len(points3d_data)}\n")

        for i, point in enumerate(points3d_data, 1):
            f.write(f"{i} {point['x']} {point['y']} {point['z']} "
                    f"{point['r']} {point['g']} {point['b']} 0.0\n")


# 使用示例
if __name__ == "__main__":
    # 你的数据格式示例
    images_data = [
        {
            'image_path': 'path/to/image1.jpg',
            'R': np.array([[...], [...], [...]]),  # 3x3旋转矩阵
            'T': np.array([tx, ty, tz]),  # 平移向量
            'camera_id': 1
        },
        # ... 更多图像
    ]

    cameras_data = [
        {
            'camera_id': 1,
            'fx': 1000.0, 'fy': 1000.0,
            'cx': 960.0, 'cy': 540.0,
            'k1': 0.0, 'k2': 0.0, 'p1': 0.0, 'p2': 0.0,
            'width': 1920, 'height': 1080
        },
        # ... 更多相机
    ]

    points3d_data = [
        {'x': 1.0, 'y': 2.0, 'z': 3.0, 'r': 255, 'g': 128, 'b': 64},
        # ... 更多点
    ]

    create_colmap_data(images_data, cameras_data, points3d_data, "output_scene")