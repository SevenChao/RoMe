#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机去畸变脚本
读取相机标定文件，对指定目录下的所有图片进行去畸变处理
"""

import json
import cv2
import numpy as np
import os
import glob
from pathlib import Path


def load_calibration(calib_file):
    """加载相机标定参数
    
    Args:
        calib_file (str): 标定文件路径
        
    Returns:
        tuple: (内参矩阵, 畸变系数, 图像尺寸)
    """
    with open(calib_file, 'r', encoding='utf-8') as f:
        calib_data = json.load(f)
    
    # 提取原始内参和畸变系数
    camera_data = calib_data['camera-front-wide']
    param = camera_data['param']
    
    # 内参矩阵
    cam_matrix = np.array(param['cam_matrix']['data'], dtype=np.float64)
    
    # 畸变系数（前8个系数）
    dist_coeffs = np.array(param['cam_dist']['data'][:8], dtype=np.float64)
    
    # 图像尺寸
    height = param['height']
    width = param['width']
    
    print(f"相机内参矩阵:\n{cam_matrix}")
    print(f"畸变系数: {dist_coeffs}")
    print(f"图像尺寸: {width} x {height}")
    
    return cam_matrix, dist_coeffs, (width, height)


def compute_undistort_maps(cam_matrix, dist_coeffs, image_size):
    """计算去畸变映射表
    
    Args:
        cam_matrix (ndarray): 相机内参矩阵
        dist_coeffs (ndarray): 畸变系数
        image_size (tuple): 图像尺寸 (width, height)
        
    Returns:
        tuple: (映射表x, 映射表y, 新相机矩阵, 有效区域)
    """
    width, height = image_size
    print(f"相机矩阵:\n {cam_matrix}")
    # 计算映射表
    map1, map2 = cv2.initUndistortRectifyMap(
        cam_matrix, dist_coeffs, None, cam_matrix, (width, height), cv2.CV_32FC1
    )
    print(f"新相机矩阵:\n{cam_matrix}")
    
    return map1, map2, cam_matrix


def undistort_image(image_path, map1, map2, output_dir=None):
    """对单张图片进行去畸变（使用映射表）
    
    Args:
        image_path (str): 输入图片路径
        map1 (ndarray): 映射表x
        map2 (ndarray): 映射表y
        output_dir (str): 输出目录，None则覆盖原文件
        
    Returns:
        bool: 去畸变是否成功
    """
    try:
        # 读取图像并转换为单通道
        image_raw = cv2.imread(image_path)
        image = cv2.cvtColor(image_raw, cv2.COLOR_BGR2GRAY)

        if image is None:
            print(f"无法读取图片: {image_path}")
            return False
        
        # 应用映射表进行去畸变
        undistorted = cv2.remap(image, map1, map2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        # 确定输出路径
        if output_dir is None:
            output_path = image_path
        else:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            output_path = os.path.join(output_dir, os.path.basename(image_path))
        
        # 保存去畸变后的图片
        cv2.imwrite(output_path, undistorted)
        print(f"已保存去畸变图片: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"处理图片 {image_path} 时出错: {str(e)}")
        return False


def find_images(image_dir, extensions=None):
    """查找目录下的所有图片文件
    
    Args:
        image_dir (str): 图片目录
        extensions (list): 支持的图片扩展名
        
    Returns:
        list: 图片文件路径列表
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    image_files = []
    for ext in extensions:
        pattern = os.path.join(image_dir, f'*{ext}')
        image_files.extend(glob.glob(pattern))
        
        # 也检查大写扩展名
        pattern = os.path.join(image_dir, f'*{ext.upper()}')
        image_files.extend(glob.glob(pattern))
    
    # 去重并排序
    image_files = sorted(list(set(image_files)))
    
    return image_files


def main():
    """主函数"""
    # 配置参数
    calib_file = "/mnt/d/work/data/GACRT026_1758521322/test_part/calib_extract/calib_camera_front_wide_to_car.json"
    image_dir = "/mnt/d/work/data/GACRT026_1758521322/test_part/raw_images_seg_mask2former/front_wide"
    output_dir = "/mnt/d/work/data/GACRT026_1758521322/test_part/images_seg_mask2former/front_wide"
    
    print("=== 相机去畸变处理 ===")
    
    # 检查文件是否存在
    if not os.path.exists(calib_file):
        print(f"错误: 标定文件不存在: {calib_file}")
        return
    
    if not os.path.exists(image_dir):
        print(f"错误: 图片目录不存在: {image_dir}")
        return
    
    # 加载相机标定参数
    print("\n1. 加载相机标定参数...")
    cam_matrix, dist_coeffs, image_size = load_calibration(calib_file)
    
    # 计算去畸变映射表
    print("\n2. 计算去畸变映射表...")
    map1, map2, new_cam_matrix = compute_undistort_maps(cam_matrix, dist_coeffs, image_size)
    
    # 查找图片文件
    print("\n3. 查找图片文件...")
    image_files = find_images(image_dir)
    
    if not image_files:
        print(f"在目录 {image_dir} 中未找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片")
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"\n4. 创建输出目录: {output_dir}")
    
    # 批量去畸变
    print("\n5. 开始批量去畸变...")
    success_count = 0
    failed_count = 0
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] 处理: {os.path.basename(image_path)}")
        
        if undistort_image(image_path, map1, map2, output_dir):
            success_count += 1
        else:
            failed_count += 1
    
    # 总结
    print("\n=== 处理完成 ===")
    print(f"成功处理: {success_count} 张图片")
    print(f"处理失败: {failed_count} 张图片")
    print(f"去畸变图片保存至: {output_dir}")
    
    # 生成去畸变配置文件
    print("\n6. 生成去畸变后的相机参数...")
    
    new_calib = {
        "camera-front-wide-undistort": {
            "param": {
                "cam_matrix": {
                    "cols": 3,
                    "rows": 3,
                    "data": new_cam_matrix.tolist(),
                    "type": 6,
                    "continuous": True
                },
                "cam_dist": {
                    "cols": 8,
                    "rows": 1,
                    "data": [0.0] * 8,  # 去畸变后畸变系数为0
                    "type": 6,
                    "continuous": True
                },
                "height": image_size[1],
                "width": image_size[0]
            },
            "param_type": "intrinsic",
            "sensor_name": "camera-front-wide-undistort"
        }
    }
    
    new_calib_file = os.path.join(output_dir, "camera_undistort_calib.json")
    with open(new_calib_file, 'w', encoding='utf-8') as f:
        json.dump(new_calib, f, indent=2, ensure_ascii=False)
    
    print(f"去畸变后的相机参数已保存: {new_calib_file}")
    print(f"新的内参矩阵:\n{new_cam_matrix}")


if __name__ == "__main__":
    main()