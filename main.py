import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import trimesh
import multiprocessing as mp
from tqdm import tqdm
from typing import Tuple

import time

def normalize_disparity_map(disparity_map):
    '''Normalize disparity map for visualization 
    disparity should be larger than zero
    '''
    return np.maximum(disparity_map, 0.0) / (disparity_map.max() + 1e-10)


def visualize_disparity_map(disparity_map, gt_map, save_path=None):
    '''Visualize or save disparity map and compare with ground truth
    '''
    # Normalize disparity maps
    disparity_map = normalize_disparity_map(disparity_map)
    gt_map = normalize_disparity_map(gt_map)
    # Visualize or save to file
    if save_path is None:
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imshow(concat_map, 'gray')
        plt.show()
    else:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imsave(save_path, concat_map, cmap='gray')


def task1_compute_disparity_map_simple(
    ref_img: np.ndarray,        # shape (H, W)
    sec_img: np.ndarray,        # shape (H, W)
    window_size: int, 
    disparity_range: Tuple[int, int],   # (min_disparity, max_disparity)
    matching_function: str      # can be 'SSD', 'SAD', 'normalized_correlation'
):
    '''Assume image planes are parallel to each other
    Compute disparity map using simple stereo system following the steps:
    1. For each row, scan all pixels in that row
    2. Generate a window for each pixel in ref_img
    3. Search for a disparity (d) within (min_disparity, max_disparity) in sec_img 
    4. Select the best disparity that minimize window difference between ref_img[row, col] and sec_img[row, col - d]
    '''

    height, width = ref_img.shape
    disparity_map = np.zeros_like(ref_img, dtype=np.float32)
    min_disparity, max_disparity = disparity_range
    half_window = window_size // 2
    
    for y in range(half_window, height - half_window):
        for x in range(half_window, width - half_window):
            ref_window = ref_img[y - half_window:y + half_window + 1, 
                                x - half_window:x + half_window + 1].astype(np.float32)
            
            best_cost = np.inf
            best_disparity = 0
            
            # 在视差范围内搜索最佳匹配
            for d in range(min_disparity, min(max_disparity + 1, x + 1)):
                if x - d < half_window or x - d >= width - half_window:
                    continue
                
                # 提取第二图像中的窗口
                sec_window = sec_img[y - half_window:y + half_window + 1, 
                                   x - d - half_window:x - d + half_window + 1].astype(np.float32)
                
                if matching_function == 'SSD':
                    # Sum of Squared Differences
                    cost = np.sum((ref_window - sec_window) ** 2)
                elif matching_function == 'SAD':
                    # Sum of Absolute Differences
                    cost = np.sum(np.abs(ref_window - sec_window))
                elif matching_function == 'normalized_correlation':
                    # Normalized Correlation
                    ref_mean = np.mean(ref_window)
                    sec_mean = np.mean(sec_window)
                    numerator = np.sum((ref_window - ref_mean) * (sec_window - sec_mean))
                    denominator = np.sqrt(np.sum((ref_window - ref_mean) ** 2) * 
                                        np.sum((sec_window - sec_mean) ** 2))
                    # 避免除零错误
                    if denominator > 1e-10:
                        cost = -numerator / denominator
                    else:
                        cost = np.inf
                else:
                    raise ValueError(f"Unknown matching function: {matching_function}")
                
                if cost < best_cost:
                    best_cost = cost
                    best_disparity = d
            
            disparity_map[y, x] = best_disparity
    
    print("Disparity stats: min=", disparity_map.min(),
        "max=", disparity_map.max(),
        "mean=", disparity_map.mean())
    return disparity_map * 16 # cv2 result is the true pixel value * 16

def task1_simple_disparity(ref_img, sec_img, gt_map, img_name='tsukuba'):
    '''Compute disparity maps for different settings
    '''
    # window_sizes = [5, 9, 15]
    window_sizes = [9]
    # disparity_ranges = [(0, 8), (0, 16), (0, 32), (0,48)]
    disparity_ranges = [(0,16)]
    
    # matching_functions = ['SSD', 'SAD', 'normalized_correlation']
    matching_functions = ['SAD']
    
    disparity_maps = []
    
    # Generate disparity maps for different settings
    for window_size in window_sizes:
        for disparity_range in disparity_ranges:
            for matching_function in matching_functions:
                print(f"Computing disparity map for window_size={window_size}, disparity_range={disparity_range}, matching_function={matching_function}")
                
                start_time = time.time()
                disparity_map = task1_compute_disparity_map_simple(
                    ref_img, sec_img, 
                    window_size, disparity_range, matching_function)
                end_time = time.time()
                
                elapsed_time = end_time - start_time
                print(f"算法运行时间: {elapsed_time:.2f} 秒")


                disparity_maps.append((disparity_map, window_size, matching_function, disparity_range))
                dmin, dmax = disparity_range
                visualize_disparity_map(
                    disparity_map, gt_map, 
                    save_path=f"output/task1_{img_name}_{window_size}_{dmin}_{dmax}_{matching_function}.png")
    return disparity_maps


def task2_compute_depth_map(disparity_map, baseline, focal_length):
    '''Compute depth map by z = fB / (x - x')
    Note that a disparity less or equal to zero should be ignored (set to zero) 
    '''
    depth_map = np.zeros_like(disparity_map, dtype = np.float32)
    valid_mask = disparity_map > 1e-5
    depth_map[valid_mask] = baseline * focal_length / (disparity_map[valid_mask])
    return depth_map


def task2_visualize_pointcloud(
    ref_img: np.ndarray,        # shape (H, W, 3) 
    disparity_map: np.ndarray,  # shape (H, W)
    save_path: str = 'output/task2_tsukuba.ply'
):
    '''Visualize 3D pointcloud from disparity map following the steps:
    1. Calculate depth map from disparity
    2. Set pointcloud's XY as image's XY and and pointcloud's Z as depth
    3. Set pointcloud's color as ref_img's color
    4. Save pointcloud to ply files for visualizationh. We recommend to open ply file with MeshLab
    5. Adjust the baseline and focal_length for better performance
    6. You may need to cut some outliers for better performance
    '''
    baseline = 100
    focal_length = 200
    depth_map = task2_compute_depth_map(disparity_map, baseline, focal_length)
    # deal with outliers
    filtered_depth_map = depth_map.copy()
    # 设置合理的深度范围
    max_depth = baseline * focal_length / 1.0  # 最小视差为1时的最大深度
    basic_valid_mask = (disparity_map > 1e-5) & (depth_map < max_depth * 0.8)
    
    # 对于有效深度值，检测并替换outliers
    height, width = depth_map.shape
    window_size = 3  # 3x3窗口用于中值滤波
    half_window = window_size // 2
    
    # 创建标记数组，标识哪些点可能是outliers
    outlier_mask = np.zeros_like(basic_valid_mask, dtype=bool)
    
    # 检测outliers：与周围像素差异过大的点
    for y in range(half_window, height - half_window):
        for x in range(half_window, width - half_window):
            if basic_valid_mask[y, x]:
                # 获取周围像素的深度值
                neighbor_depths = []
                for dy in range(-half_window, half_window + 1):
                    for dx in range(-half_window, half_window + 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if basic_valid_mask[ny, nx]:
                            neighbor_depths.append(depth_map[ny, nx])
                
                if len(neighbor_depths) >= 2:
                    median_depth = np.median(neighbor_depths)
                    current_depth = depth_map[y, x]
                    # 如果当前深度与中值差异超过一定阈值，则认为是outlier
                    if abs(current_depth - median_depth) > current_depth * 0.3:  # 30%的阈值
                        outlier_mask[y, x] = True
    
    #  替换outliers为周围像素的中值
    for y in range(half_window, height - half_window):
        for x in range(half_window, width - half_window):
            if outlier_mask[y, x]:
                # 收集周围有效像素的深度值
                neighbor_depths = []
                for dy in range(-half_window, half_window + 1):
                    for dx in range(-half_window, half_window + 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if basic_valid_mask[ny, nx] and not outlier_mask[ny, nx]:
                            neighbor_depths.append(filtered_depth_map[ny, nx])
                
                if len(neighbor_depths) > 0:
                    filtered_depth_map[y, x] = np.median(neighbor_depths)
                else:
                    # 如果周围没有有效像素，则标记为无效
                    basic_valid_mask[y, x] = False


    height, width = disparity_map.shape

    x_c, y_c = np.meshgrid(np.arange(width), np.arange(height))
    # valid_mask = (disparity_map > 0)
    valid_mask = basic_valid_mask & ~outlier_mask
    x_points = x_c[valid_mask]
    y_points = y_c[valid_mask]
    z_points = filtered_depth_map[valid_mask]
    # Points
    points = np.stack([x_points, -y_points, -z_points], axis=1)

    # Colors
    
    colors = ref_img[valid_mask]

    # Save pointcloud to ply file
    pointcloud = trimesh.PointCloud(points, colors)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pointcloud.export(save_path, file_type='ply')

def task3_compute_disparity_map_dp(ref_img, sec_img):
    ''' Conduct stereo matching with dynamic programming
    '''
    start_time = time.time()

    height, width = ref_img.shape
    max_disparity = 16
    min_disparity = 0

    disparity_map_dp = np.zeros((height, width), dtype=np.float32)
    
    # penalty parameters
    range_color = ref_img.max() - ref_img.min() + 1e-10
    penalty_ignore = 0.05
    window_half = 5
    
    gid = cv2.getGaussianKernel(2 * window_half + 1, window_half / 2)
    Gaussian = gid * gid.T
    def penalty_diff(y, x1, x2):
        # Check boundary conditions
        if (x1-window_half < 0 or x1+window_half >= width or 
            x2-window_half < 0 or x2+window_half >= width or
            y-window_half < 0 or y+window_half >= height):
            return 1e13  # High cost for invalid regions
            
        ref_window = ref_img[y-window_half : y+window_half+1, x1-window_half : x1+window_half+1].astype(np.float32)
        sec_window = sec_img[y-window_half : y+window_half+1, x2-window_half : x2+window_half+1].astype(np.float32)
        # return np.mean(np.abs(ref_window - sec_window)) /range_color
        return np.sum(Gaussian * np.abs(ref_window - sec_window)) / range_color

    dir = np.array([[0,1], [1,1], [1,0]])
    # Process each row independently
    for y in range(window_half, height - window_half):
        
        DP = np.full((width - window_half * 2 + 1, width - window_half * 2 + 1, 3), 1e13, dtype = np.float32)
        ori = np.zeros((width - window_half * 2 + 1, width - window_half * 2 + 1, 3), dtype = np.int32)
        # sec image, ref_image
        # DP[i, j, state, 。。。]  sec用掉了i， ref用了j，状态state
        # j >= i
        DP[0, 0, 1] = 0
        for j in range(1, window_half) :
            DP[0, j, 0] = j * penalty_ignore
        
        for i in range(1, width - window_half * 2 + 1):
            for j in range(i, min(i + max_disparity + 1, width - window_half * 2 + 1)):
                # calc i + window_half, j + window_half
                # DP 0 state
                match_loss = penalty_diff(y, j + window_half - 1, i + window_half - 1)
                cost = [DP[i, j-1, 0] + penalty_ignore, DP[i-1, j-1, 1] + match_loss, 1e13]
                q = np.argmin(cost)
                DP[i, j, 0] = cost[q]
                ori[i, j, 0] = q

                # DP 1 state
                cost = [DP[i, j-1, 0] + penalty_ignore, DP[i-1, j-1, 1] + match_loss, DP[i-1, j, 2] + penalty_ignore]
                q = np.argmin(cost)
                DP[i, j, 1] = cost[q]
                ori[i, j, 1] = q

                # DP 2 state
                cost = [1e13, DP[i-1, j-1, 1] + match_loss, DP[i-1, j, 2] + penalty_ignore]
                q = np.argmin(cost)
                DP[i, j, 2] = cost[q]
                ori[i, j, 2] = q
        
        i_cur = width - window_half * 2
        j_cur = width - window_half * 2
        state = int(np.argmin(DP[i_cur, j_cur]))
        while True:
            if i_cur == 0 or j_cur == 0:
                break
            if state == 1:
                disparity_map_dp[y, i_cur + window_half - 1] = j_cur - i_cur
            state = ori[i_cur, j_cur, state]
            # if state > 3:
            #     break
            i_cur = i_cur - dir[state, 0]
            j_cur = j_cur - dir[state, 1]
    end_time = time.time()
    print(f"Task3 DP算法运行时间: {end_time - start_time:.2f} 秒")
    
    return disparity_map_dp * 16  # 与task1保持一致，乘以16

def main(tasks): 
    
    # Read images and ground truth disparity maps
    moebius_img1 = cv2.imread("data/moebius1.png")
    moebius_img1_gray = cv2.cvtColor(moebius_img1, cv2.COLOR_BGR2GRAY)
    moebius_img2 = cv2.imread("data/moebius2.png")
    moebius_img2_gray = cv2.cvtColor(moebius_img2, cv2.COLOR_BGR2GRAY)
    moebius_gt = cv2.imread("data/moebius_gt.png", cv2.IMREAD_GRAYSCALE)

    tsukuba_img1 = cv2.imread("data/tsukuba1.jpg")
    tsukuba_img1_gray = cv2.cvtColor(tsukuba_img1, cv2.COLOR_BGR2GRAY)
    tsukuba_img2 = cv2.imread("data/tsukuba2.jpg")
    tsukuba_img2_gray = cv2.cvtColor(tsukuba_img2, cv2.COLOR_BGR2GRAY)
    tsukuba_gt = cv2.imread("data/tsukuba_gt.jpg", cv2.IMREAD_GRAYSCALE)
    
    # Task 0: Visualize cv2 Results
    if '0' in tasks:   
        # Compute disparity maps using cv2
        stereo = cv2.StereoBM.create(numDisparities=64, blockSize=15)
        moebius_disparity_cv2 = stereo.compute(moebius_img1_gray, moebius_img2_gray)
        visualize_disparity_map(moebius_disparity_cv2, moebius_gt)
        tsukuba_disparity_cv2 = stereo.compute(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_cv2, tsukuba_gt)

        print(tsukuba_disparity_cv2.shape, tsukuba_disparity_cv2.min(), tsukuba_disparity_cv2.max(), tsukuba_disparity_cv2.mean())
        
        if '2' in tasks:
            print('Running task2 with cv2 results ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_cv2, save_path='output/task2_tsukuba_cv2.ply')

    ######################################################################
    # Note. Running on moebius may take a long time with your own code   #
    # In this homework, you are allowed only to deal with tsukuba images #
    ######################################################################

    # Task 1: Simple Disparity Algorithm
    if '1' in tasks:
        print('Running task1 ...')
        disparity_maps = task1_simple_disparity(tsukuba_img1_gray, tsukuba_img2_gray, tsukuba_gt, img_name='tsukuba')
        
        #####################################################
        # If you want to run on moebius images,             #
        # parallelizing with multiprocessing is recommended #
        #####################################################
        # task1_simple_disparity(moebius_img1_gray, moebius_img2_gray, moebius_gt, img_name='moebius')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task1 ...')
            for (disparity_map, window_size, matching_function, disparity_range) in disparity_maps:
                dmin, dmax = disparity_range
                task2_visualize_pointcloud(
                    tsukuba_img1, disparity_map, 
                    save_path=f'output/task2_tsukuba_{window_size}_{dmin}_{dmax}_{matching_function}.ply')      
        
    # Task 3: Non-local constraints
    if '3' in tasks:
        print('----------------- Task 3 -----------------')
        tsukuba_disparity_dp = task3_compute_disparity_map_dp(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_dp, tsukuba_gt, save_path='output/task3_tsukuba.png')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task3 ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_dp, save_path='output/task2_tsukuba_dp.ply')

if __name__ == '__main__':
    # Set tasks to run
    parser = argparse.ArgumentParser(description='Homework 4')
    parser.add_argument('--tasks', type=str, default='0123')
    args = parser.parse_args()

    main(args.tasks)
