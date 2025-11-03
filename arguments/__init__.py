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

from argparse import ArgumentParser, Namespace
import sys
import os


class GroupParams:
    """参数组类 - 用于存储解析后的参数"""
    pass
    # def __init__(self, args=None, group=None):
    #     if args is not None and group is not None:
    #         # 从group对象和args中复制属性
    #         for key, value in vars(group).items():
    #             if key.startswith('_'):
    #                 # 处理带下划线的属性名（如_source_path -> source_path）
    #                 clean_key = key[1:]  # 移除下划线
    #                 if hasattr(args, clean_key):
    #                     # 同时设置带下划线和不带下划线的版本
    #                     setattr(self, key, getattr(args, clean_key))
    #                     setattr(self, clean_key, getattr(args, clean_key))
    #                 else:
    #                     setattr(self, key, value)
    #                     setattr(self, clean_key, value)  # 也设置不带下划线的版本
    #             else:
    #                 # 普通属性
    #                 if hasattr(args, key):
    #                     setattr(self, key, getattr(args, key))
    #                 else:
    #                     setattr(self, key, value)
    #
    #         # 🆕 确保关键参数存在
    #         if not hasattr(self, 'source_path') and hasattr(self, '_source_path'):
    #             self.source_path = self._source_path
    #         if not hasattr(self, 'model_path') and hasattr(self, '_model_path'):
    #             self.model_path = self._model_path
    #         if not hasattr(self, 'images') and hasattr(self, '_images'):
    #             self.images = self._images
    #
    # def __setattr__(self, name, value):
    #     """允许动态设置属性"""
    #     super().__setattr__(name, value)
    #
    # def __getattr__(self, name):
    #     """处理不存在的属性访问，返回None而不是抛出异常"""
    #     return None

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.llffhold = 8  # 对自定义数据无效
        # 新增的自定义数据参数
        self.data_format = "auto"  # auto, colmap, custom, blender
        self.undistort = True      # 是否对图像进行去畸变
        self.ncc_scale = 1
        self.preload_img = True
        self.ncc_scale = 1.0
        self.multi_view_num = 8
        self.multi_view_max_angle = 30
        self.multi_view_min_dis = 0.01
        self.multi_view_max_dis = 1.0
        super().__init__(parser, "Loading Parameters", sentinel)
        
    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 70_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.001
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.scale_loss_weight = 100.0
        
        self.wo_image_weight = False
        self.single_view_weight = 0.015
        self.single_view_weight_from_iter =10_000

        self.use_virtul_cam = False
        self.virtul_cam_prob = 0.5
        self.use_multi_view_trim = True
        self.multi_view_ncc_weight = 0.15
        self.multi_view_geo_weight = 0.03
        self.multi_view_weight_from_iter = 10_000
        self.multi_view_patch_size = 3
        self.multi_view_sample_num = 102400
        self.multi_view_pixel_noise_th = 1.0
        self.wo_use_geo_occ_aware = False

        self.opacity_cull_threshold = 0.005
        self.densify_abs_grad_threshold = 0.0008
        self.abs_split_radii2D_threshold = 20
        self.max_abs_split_points = 50_000
        self.max_all_points = 1986496
        self.exposure_compensation = False
        self.random_background = False
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
