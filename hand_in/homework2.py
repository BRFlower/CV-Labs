# This is a raw framework for image stitching using Harris corner detection.
# For libraries you can use modules in numpy, scipy, cv2, os, etc.
import numpy as np
from scipy import ndimage, spatial
import cv2
from os import listdir
import matplotlib.pyplot as plt
import random

IMGDIR = 'Problem2Images'

# def pad_convolve_2d(input, kernel):
#     if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
#         raise ValueError('Kernel size must be odd.')
#     padded_img = np.pad(input, pad_width=((kernel.shape[0]//2, kernel.shape[0]//2), (kernel.shape[1]//2, kernel.shape[1]//2)), mode='constant', constant_values=0)
#     return np.convolve_2d(padded_img, kernel)

def gradient_x(img):
    # convert img to grayscale
    # should we use int type to calclate gradient?
    # should we conduct some pre-processing to remove noise? which kernel should we pply?
    # which kernel should we choose to calculate gradient_x?
    # TODO

    # kernel = np.array([[-1, 0, 1],
    #                 [-2, 0, 2],
    #                 [-1, 0, 1]])
    
    # return pad_convolve_2d(img, kernel)
    grad_x = ndimage.sobel(img, axis=1, mode='reflect')
    return grad_x

def gradient_y(img):
    # TODO
    # kernel = np.array([[-1, -2, -1],
    #                 [0, 0, 0],
    #                 [1, 2, 1]])
    
    # return pad_convolve_2d(img, kernel)
    grad_y = ndimage.sobel(img, axis=0, mode='reflect')
    return grad_y

# def gaussian_window (size, sigma = -1):
#     size = size // 2 * 2 + 1 # odd
#     if size <= 1:
#         size = 3
#     kernel = np.zeros((size, size))
#     if sigma <= 1e-6:
#         sigma = (size - 1) / 6.0
#     for i in range(size):
#         for j in range(size):
#             kernel[i, j] = np.exp(-(i ** 2 + j ** 2) / (2 * sigma ** 2))
#     return kernel

def harris_response(img, alpha, win_size):
    # print("harris_response")
    # In this function you are going to claculate harris response R.
    # Please refer to 04_Feature_Detection.pdf page 32 for details. 
    # You have to discover how to calculate det(M) and trace(M), and
    # remember to smooth the gradients. 
    # Avoid using too much "for" loops to speed up.
    # TODO
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float64)
    # return cv2.cornerHarris(img, win_size, 3, alpha)
    img = ndimage.gaussian_filter(img, sigma = (win_size - 1) / 6.0, mode='reflect')
    Ix = gradient_x(img)
    Iy = gradient_y(img)
    # gaussian kernel
    # window = gaussian_window(win_s)
    # Ixx = pad_convolve_2d(Ix ** 2, window)
    # Iyy = pad_convolve_2d(Iy ** 2, window)
    # Ixy = pad_convolve_2d(Ix * Iy, window)
    # gaussian filter
    sigma = (win_size - 1) / 6.0
    Ixx = ndimage.gaussian_filter(Ix**2, sigma=sigma, mode='reflect')
    Iyy = ndimage.gaussian_filter(Iy**2, sigma=sigma, mode='reflect')
    Ixy = ndimage.gaussian_filter(Ix*Iy, sigma=sigma, mode='reflect')
    # Ixx = Ix ** 2
    # Iyy = Iy ** 2
    # Ixy = Ix * Iy
    # window = np.ones((win_size, win_size), dtype=np.float64)
    # Ixx = ndimage.convolve(Ixx, window, mode='reflect')
    # Iyy = ndimage.convolve(Iyy, window, mode='reflect')
    # Ixy = ndimage.convolve(Ixy, window, mode='reflect')
    
    
    
    det = Ixx * Iyy - Ixy ** 2
    trace = Ixx + Iyy
    R = det - alpha * trace ** 2
    return R

def corner_selection(R, thresh, min_dist):
    # print("corner_selection")
    # non-maximal suppression for R to get R_selection and transform selected corners to list of tuples
    # hint: 
    #   use ndimage.maximum_filter()  to achieve non-maximum suppression
    #   set those which aren't **local maximum** to zero.
    # TODO
    # print(R.shape)
    R_thresh = R * (R > thresh)
    # print(R_thresh.shape)
    # window_dist = np.ones((2 * min_dist + 1, 2 * min_dist + 1))
    y, x = np.ogrid[-min_dist:min_dist+1, -min_dist:min_dist+1]
    circular_mask = x**2 + y**2 <= min_dist**2
    # local_max = ndimage.maximum_filter(R_thresh, footprint=window_dist)
    local_max = ndimage.maximum_filter(R_thresh, footprint=circular_mask)
    selection = (R_thresh == local_max) & (R_thresh > 0)
    # print(selection.shape)
    pix = np.where(selection)
    pix = list(zip(pix[1], pix[0]))  # stored (y,x) in np.array, so now have (x,y)=pix[i][0],pix[i][1]
    pix = sorted(pix, key = lambda x: R[x[1]][x[0]], reverse = True)
    # print(f"pix len : {len(pix)}")
    # print(f"l,r: {R.shape[0] / (2 * min_dist + 1)} {R.shape[1] / (2 * min_dist + 1)}")
    # print(pix)
    return pix

def test_corner_detection():
    # 读取测试图像
    # img = cv2.imread(IMGDIR+'/1_1prime.jpg')
    # img = cv2.imread(IMGDIR+'/1_1prime2.jpg')
    path0 = f'{IMGDIR}/panoramas/parrington/prtn04.jpg'
    img = cv2.imread(path0)
    if img is None:
        print("无法读取图像文件")
        return
    
    # 转换为灰度图
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 计算Harris响应
    # R = harris_response(img, 0.04, 9)
        # 设置Harris角点检测的参数
    blockSize = 5      # 邻域窗口大小
    # ksize = 3          # Sobel算子的孔径参数
    k = 0.04           # Harris检测参数

    # 进行Harris角点检测
    # R = cv2.cornerHarris(img_gray, blockSize, ksize, k)
    R = harris_response(img_gray, k, blockSize)
    # 选择角点
    corners = corner_selection(R, 0.01*np.max(R), 20)

    # 创建显示图像（转换为RGB以便matplotlib显示）
    if len(img.shape) == 3:
        img_display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_display = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # 在图像上标记角点
    fig, ax = plt.subplots(1, 1, figsize=(15, 10))
    
    # 显示原图
    ax.imshow(img_display)
    
    # 标记前N个角点
    # N = min(50, len(corners))  # 标记前50个角点，或所有角点（如果少于50个）
    N = len(corners)
    for i in range(N):
        x, y = corners[i]
        # 用红色圆圈标记角点
        circle = plt.Circle((x, y), 5, color='red', fill=False, linewidth=2)
        ax.add_patch(circle)
        # 添加角点序号
        ax.text(x+10, y+10, str(i), color='yellow', fontsize=12, weight='bold')
    
    # 也可以标记所有角点（不带序号）
    # for x, y in corners:
    #     circle = plt.Circle((y, x), 3, color='red', fill=False)
    #     ax.add_patch(circle)
    
    ax.set_title(f'Corner Detection Results (Showing top {N} corners)')
    ax.axis('off')
    
    # 保存结果
    plt.tight_layout()
    plt.savefig('corner_detection_test.jpg', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"检测到的角点总数: {len(corners)}")
    print(f"显示的角点数: {N}")
    print("前10个角点坐标:")
    for i in range(min(10, len(corners))):
        print(f"  {i}: {corners[i]}")


def histogram_of_gradients(img, pix):
    print(f"histogram_of_gradients, [pix] len = {len(pix)}")
    # print(img.shape)
    # no template for coding, please implement by yourself.
    # You can refer to implementations on Github or other websites
    # Hint: 
    #   1. grad_x & grad_y
    #   2. grad_dir by arctan function
    #   3. for each interest point, choose m*m blocks with each consists of m*m pixels
    #   4. I divide the region into n directions (maybe 8).
    #   5. For each blocks, calculate the number of derivatives in those directions and normalize the Histogram. 
    #   6. After that, select the prominent gradient and take it as principle orientation.
    #   7. Then rotate it's neighbor to fit principle orientation and calculate the histogram again. 
    # TODO
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float64)
    img = ndimage.gaussian_filter(img, sigma=1.0)
    Ix = gradient_x(img)
    Iy = gradient_y(img)
    def calc_theta (x,y):
        theta = 0
        if (abs(x) <= 1e-6 * abs(y)):
            theta = np.pi / 2 * np.sign(y)
        else:
            theta = np.arctan(y/x)
        if (x < 0):
            theta += np.pi
        if theta < 0:
            theta += 2 * np.pi
        if theta > 2 * np.pi:
            theta -= 2 * np.pi
        return theta
    def gradient_sort(x, y, types):
        num = calc_theta(Ix[y][x], Iy[y][x]) / np.pi / 2 * types 
        num = int(np.round(num)) 
        # if (num > 16 or num < 0):
        #     print("num out of range")
        if num == types:
            num = 0
        return num
    # sort gradient into 16 directions
    # pixel_list = corner_selection(harris_response(img, 0.04, 7), 0.01, 10)
    features = []
    window_shape = 8
    # for pixel in pixel_list:
    dir_type = 16
    for pixel in pix:
        x, y = pixel
        # print(f"pixel: {pixel[0]} {pixel[1]}")
        # if pixel[0] < 0 or pixel[0] >= np.shape(img)[0] or pixel[1] < 0 or pixel[1] >= np.shape(img)[1]: 
        #     print("pixel out of range")
        #     continue
        # if pixel[0] < 30 or pixel[0] >= np.shape(img)[0] - 30 or pixel[1] < 30 or pixel[1] >= np.shape(img)[1] -30: 
        #     print("window out of range")
        #     continue
        feature = np.zeros(dir_type)
        for i in range(max(y-window_shape, 0), min(y+window_shape + 1, np.shape(img)[0])):
            for j in range(max(x-window_shape, 0), min(x+window_shape + 1, np.shape(img)[1])):
                feature[gradient_sort(j, i, dir_type)] += 1
        # l2 normalize
        feature = feature / np.linalg.norm(feature)
        # feature_smooth = np.convolve(feature, [0.25,0.5,0.25], 'same')
        # feature_smooth[0] += 0.25 * feature[-1]
        # feature_smooth[-1] += 0.25 * feature[0]

        # max feature rotates to (1,0)
        feature = np.roll(feature, np.argmax(feature-8))
        features.append(feature)
    # print(f"feature shape: {np.shape(features)}")
    return features

def feature_matching_single(img_1, img_2):
    # print("feature_matching")
    # R1 = harris_response(img_1, 0.04, 9)
    # R2 = harris_response(img_2, 0.04, 9)
    R1 = harris_response(img_1, 0.04, 9)
    R2 = harris_response(img_2, 0.04, 9)
    cor1 = corner_selection(R1, 0.01*np.max(R1), 10) # 原来0.01*npmax, 20
    cor2 = corner_selection(R2, 0.01*np.max(R1), 10)

    fea1 = histogram_of_gradients(img_1, cor1)
    fea2 = histogram_of_gradients(img_2, cor2)
    dis = spatial.distance.cdist(fea1, fea2, metric='euclidean')
    threshold = 0.8 # ori 0.6
    pixels_1 = []
    pixels_2 = []
    p1, p2 = np.shape(dis)
    if p1 < p2:
        for p in range(p1):
            dis_min = np.min(dis[p])
            pos = np.argmin(dis[p])
            dis[p][pos] = np.max(dis)
            if dis_min/np.min(dis[p]) <= threshold:
                # print(f"{cor1[p]} match {cor2[pos]} ")
                pixels_1.append(cor1[p])
                pixels_2.append(cor2[pos])
                dis[:, pos] = np.max(dis)

    else:
        for p in range(p2):
            dis_min = np.min(dis[:, p])
            pos = np.argmin(dis[:, p])
            dis[pos][p] = np.max(dis)
            if dis_min/np.min(dis[:, p]) <= threshold:
                # print(f"{cor1[pos]} match {cor2[p]}, accuracy = {dis_min}")
                pixels_2.append(cor2[p])
                pixels_1.append(cor1[pos])
                dis[pos] = np.max(dis)
    min_len = min(np.shape(cor1)[0], np.shape(cor2)[0])
    rate = np.shape(pixels_1)[0]/min_len
    # assert rate >= 0.003, "Fail to Match!" # ori 0.03
    assert np.shape(pixels_1)[0] < 4, "can't paronama"
    return pixels_1, pixels_2

def feature_matching(img_1, img_2):
    # print("feature_matching")
    # R1 = harris_response(img_1, 0.04, 9)
    # R2 = harris_response(img_2, 0.04, 9)
    R1 = harris_response(img_1, 0.04, 9)
    R2 = harris_response(img_2, 0.04, 9)
    cor1 = corner_selection(R1, 0.005*np.max(R1), 10) # 原来0.01*npmax, 20
    cor2 = corner_selection(R2, 0.005*np.max(R1), 10)

    fea1 = histogram_of_gradients(img_1, cor1)
    fea2 = histogram_of_gradients(img_2, cor2)
    dis = spatial.distance.cdist(fea1, fea2, metric='euclidean')
    threshold = 0.8 # ori 0.6

    # 前向匹配：img1 -> img2
    forward_matches = {}
    for i in range(len(cor1)):
        distances = dis[i]
        if len(distances) < 2:
            continue
        sorted_indices = np.argsort(distances)
        best_idx = sorted_indices[0]
        best_distance = distances[best_idx]
        second_best_distance = distances[sorted_indices[1]]
        
        if second_best_distance > 1e-10 and best_distance / second_best_distance < threshold:
            forward_matches[i] = best_idx
    
    # 反向匹配：img2 -> img1
    backward_matches = {}
    for j in range(len(cor2)):
        distances = dis[:, j]
        if len(distances) < 2:
            continue
        sorted_indices = np.argsort(distances)
        best_idx = sorted_indices[0]
        best_distance = distances[best_idx]
        second_best_distance = distances[sorted_indices[1]]
        
        if second_best_distance > 1e-10 and best_distance / second_best_distance < threshold:
            backward_matches[j] = best_idx
    
    # 双向一致性检查
    pixels_1 = []
    pixels_2 = []
    
    for i, j in forward_matches.items():
        # 检查反向匹配是否一致
        if j in backward_matches and backward_matches[j] == i:
            pixels_1.append(cor1[i])
            pixels_2.append(cor2[j])
    
    print(f"Mutual consistent matches: {len(pixels_1)}")
    
    min_len = min(len(cor1), len(cor2))
    rate = len(pixels_1)/min_len if min_len > 0 else 0
    
    # 如果匹配点太少，使用单向比率测试作为备选
    if len(pixels_1) < 10:
        print("Low mutual consistency, falling back to one-way ratio test")
        return feature_matching_single(img_1, img_2)
    
    return pixels_1, pixels_2

def test_matching(path1, path2, output_path = 'test_matching.jpg'):
    # img_1 = cv2.imread(IMGDIR+'/1_1.jpg')
    # img_2 = cv2.imread(IMGDIR+'/1_2.jpg')
    # img_1 = cv2.imread(IMGDIR+'/1_1prime.jpg')
    # img_2 = cv2.imread(IMGDIR+'/1_1prime2.jpg')
    img_1 = cv2.imread(path1)
    img_2 = cv2.imread(path2)
    img_gray_1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
    img_gray_2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2GRAY)

    pixels_1, pixels_2 = feature_matching(img_1, img_2)

    H_1, W_1 = img_gray_1.shape
    H_2, W_2 = img_gray_2.shape

    img = np.zeros((max(H_1, H_2), W_1 + W_2, 3))
    img[:H_1, :W_1, (2, 1, 0)] = img_1 / 255
    img[:H_2, W_1:, (2, 1, 0)] = img_2 / 255
    
    plt.figure(figsize=(20, 10), dpi=300)
    plt.imshow(img)

    N = len(pixels_1)
    for i in range(N):
        x1, y1 = pixels_1[i]
        x2, y2 = pixels_2[i]
        plt.plot([x1, x2+W_1], [y1, y2])

    # plt.show()
    plt.savefig(output_path)

def compute_homography(pixels_1, pixels_2):
    # compute the best-fit homography using the Singular Value Decomposition (SVD)
    # homography matrix is a (3,3) matrix consisting rotation, translation and projection information.
    # consider how to form matrix A for U, S, V = np.linalg.svd((np.transpose(A)).dot(A))
    # homo_matrix = np.reshape(V[np.argmin(S)], (3, 3))

    # TODO
    pixels_1 = np.array(pixels_1)
    pixels_2 = np.array(pixels_2)
    A = []
    for (x1, y1), (x2, y2) in zip(pixels_1, pixels_2):
        # offer two restraints
        A.append([-x1, -y1, -1, 0, 0, 0, x1*x2, y1*x2, x2])
        A.append([0, 0, 0, -x1, -y1, -1, x1*y2, y1*y2, y2])
    A = np.array(A, dtype=np.float64)
    U, S, V = np.linalg.svd((np.transpose(A)).dot(A))
    homo_matrix = np.reshape(V[np.argmin(S)], (3, 3))
    return homo_matrix

def align_pair(pixels_1, pixels_2):
    # utilize \verb|homo_coordinates| for homogeneous pixels
    # and \verb|compute_homography| to calulate homo_matrix
    # implement RANSAC to compute the optimal alignment.
    # you can refer to implementations online.

    # at least N pixels to confirm a transformation
    # print(type(pixels_1))
    N = 4
    # N = 5
    l = len(pixels_1)
    pixels_1_np= np.array(pixels_1, dtype = np.float64)
    pixels_2_np = np.array(pixels_2, dtype = np.float64)
    threshold = 10
    def evaluation(pixels, pixels_est):
        # kk = 0
        # for (x1,y1), (x2,y2) in zip(pixels, pixels_est):
        #     if np.sqrt((x1-x2)**2 + (y1-y2)**2) < threshold:
        #         kk += 1
        # diff = np.array(pixels, dtype=np.float64) - np.array(pixels_est, dtype=np.float64)
        diff = pixels - pixels_est
        distances_squared = np.einsum('ij,ij->i', diff, diff)
        inliners = np.sum(distances_squared < threshold**2)
        return inliners

    best_eval = 0
    best_homo = None
    def estimate(pixels, homo_matrix):
        # pixels_homo = np.array([(x,y,1) for x,y in pixels])
        # pixels_homo = np.matmul(homo_matrix, pixels.T).T
        # return np.array((x / z, y / z) for (x,y,z) in pixels_homo)
        # n = len(pixels)
        n = pixels.shape[0]
        pixels_homo = np.hstack([pixels, np.ones((n, 1))])
        transformed_pixels = np.matmul(homo_matrix, pixels_homo.T).T
        z_coords = transformed_pixels[:, 2]
        # 避免除零
        eps = 1e-10
        z_coords[np.abs(z_coords) < eps] = eps
        x_coords = transformed_pixels[:, 0] / z_coords
        y_coords = transformed_pixels[:, 1] / z_coords
        return np.column_stack((x_coords, y_coords))
    for i in range(1000): # ori 1000
        indice = random.sample(range(l), N)
        pixels_1_sample = pixels_1_np[indice]
        pixels_2_sample = pixels_2_np[indice]
        homo_matrix = compute_homography(pixels_1_sample, pixels_2_sample)
        pixels_1_est = estimate(pixels_1_np, homo_matrix)
        eval_i = evaluation(pixels_2_np, pixels_1_est)
        if eval_i > best_eval:
            best_eval = eval_i
            best_homo = homo_matrix
    # do again with best_homo
    if best_homo is None:
        est_homo = compute_homography(pixels_1.tolist(), pixels_2.tolist())
    else:
        pixels_2_est = estimate(pixels_1_np, best_homo)
        diff = (pixels_2_np - pixels_2_est)
        dist_sq = np.sum(diff ** 2, axis=1)
        inliner_mask = dist_sq < threshold ** 2
        inliners_p1 = pixels_1_np[inliner_mask]
        inliners_p2 = pixels_2_np[inliner_mask]
        
        if inliners_p1.shape[0] >= 4:
            print(f'{inliners_p1.shape[0]} inliners found')
            est_homo = compute_homography(inliners_p1, inliners_p2)
        else:
            print("Not enough inliners")
            est_homo = compute_homography(pixels_1_np, pixels_2_np)
    print(est_homo)
    pixels_1_est = estimate(pixels_1_np, est_homo)
    diff = np.sum((pixels_2_est - pixels_2_np) ** 2, axis = 1)
    print(np.average(diff))
    print(np.max(diff))
    sorter_diff = np.sort(diff) 
    print(sorter_diff)
    return est_homo.astype(np.float32)

def stitch_blend(img_1, img_2, est_homo):
    # hint: 
    # First, project four corner pixels with estimated homo-matrix
    # and converting them back to Cartesian coordinates after normalization.
    # Together with four corner pixels of the other image, we can get the size of new image plane.
    # Then, remap both image to new image plane and blend two images using Alpha Blending.
    h1, w1, d1 = np.shape(img_1)  # d=3 RGB
    h2, w2, d2 = np.shape(img_2)
    p1 = est_homo.dot(np.array([0, 0, 1]))
    p2 = est_homo.dot(np.array([0, h1, 1]))
    p3 = est_homo.dot(np.array([w1, 0, 1]))
    p4 = est_homo.dot(np.array([w1, h1, 1]))
    p1 = np.int16(p1/p1[2])
    p2 = np.int16(p2/p2[2])
    p3 = np.int16(p3/p3[2])
    p4 = np.int16(p4/p4[2])
    x_min = min(0, p1[0], p2[0], p3[0], p4[0])
    x_max = max(w2, p1[0], p2[0], p3[0], p4[0])
    y_min = min(0, p1[1], p2[1], p3[1], p4[1])
    y_max = max(h2, p1[1], p2[1], p3[1], p4[1])
    x_range = np.arange(x_min, x_max+1, 1)
    y_range = np.arange(y_min, y_max+1, 1)
    x, y = np.meshgrid(x_range, y_range)
    x = np.float32(x)
    y = np.float32(y)
    homo_inv = np.linalg.pinv(est_homo)
    trans_x = homo_inv[0, 0]*x+homo_inv[0, 1]*y+homo_inv[0, 2]
    trans_y = homo_inv[1, 0]*x+homo_inv[1, 1]*y+homo_inv[1, 2]
    trans_z = homo_inv[2, 0]*x+homo_inv[2, 1]*y+homo_inv[2, 2]
    trans_x = trans_x/trans_z
    trans_y = trans_y/trans_z

    # print(type(img_1))
    # print(trans_x.shape)
    # print(trans_y.shape)
    # print(trans_x == np.clip(trans_x, -10000,10000))
    # print(trans_y == np.clip(trans_y, -10000,10000))

    est_img_1 = cv2.remap(img_1, trans_x, trans_y, cv2.INTER_LINEAR)
    est_img_2 = cv2.remap(img_2, x, y, cv2.INTER_LINEAR)
    alpha1 = cv2.remap(np.ones(np.shape(img_1)), trans_x,
                       trans_y, cv2.INTER_LINEAR)
    alpha2 = cv2.remap(np.ones(np.shape(img_2)), x, y, cv2.INTER_LINEAR)
    alpha = alpha1+alpha2
    alpha[alpha == 0] = 2
    alpha1 = alpha1/alpha
    alpha2 = alpha2/alpha
    est_img = est_img_1*alpha1 + est_img_2*alpha2
    return est_img

# def stitch_blend_distance_weighted(img_1, img_2, est_homo):
#     h1, w1 = img_1.shape[:2]
#     h2, w2 = img_2.shape[:2]
    
#     # 计算变换后的边界
#     corners = np.array([[0, 0, 1], [w1, 0, 1], [0, h1, 1], [w1, h1, 1]], dtype=np.float64)
#     transformed_corners = np.dot(est_homo, corners.T).T
#     transformed_corners = transformed_corners / transformed_corners[:, 2:3]
    
#     # 计算输出边界
#     x_min = int(min(0, np.min(transformed_corners[:, 0])))
#     y_min = int(min(0, np.min(transformed_corners[:, 1])))
#     x_max = int(max(w2, np.max(transformed_corners[:, 0])))
#     y_max = int(max(h2, np.max(transformed_corners[:, 1])))
    
#     out_width = x_max - x_min + 1
#     out_height = y_max - y_min + 1
    
#     # 创建坐标网格
#     x_coords = np.arange(out_width, dtype=np.float32)
#     y_coords = np.arange(out_height, dtype=np.float32)
#     x_grid, y_grid = np.meshgrid(x_coords, y_coords)
    
#     # 调整坐标
#     x_adjusted = x_grid + x_min
#     y_adjusted = y_grid + y_min
    
#     # 计算逆变换
#     try:
#         homo_inv = np.linalg.inv(est_homo)
#     except:
#         homo_inv = np.linalg.pinv(est_homo)
    
#     # 应用逆变换
#     src_x = (homo_inv[0,0]*x_adjusted + homo_inv[0,1]*y_adjusted + homo_inv[0,2]) / \
#             (homo_inv[2,0]*x_adjusted + homo_inv[2,1]*y_adjusted + homo_inv[2,2] + 1e-10)
#     src_y = (homo_inv[1,0]*x_adjusted + homo_inv[1,1]*y_adjusted + homo_inv[1,2]) / \
#             (homo_inv[2,0]*x_adjusted + homo_inv[2,1]*y_adjusted + homo_inv[2,2] + 1e-10)
    
#     # 重映射img_1
#     img_1_warped = cv2.remap(img_1, src_x.astype(np.float32), src_y.astype(np.float32),
#                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
#     # 放置img_2
#     img_2_placed = np.zeros((out_height, out_width, img_2.shape[2]), dtype=img_2.dtype)
#     x_offset, y_offset = -x_min, -y_min
#     if 0 <= x_offset < out_width and 0 <= y_offset < out_height:
#         h_crop = min(h2, out_height - y_offset)
#         w_crop = min(w2, out_width - x_offset)
#         if h_crop > 0 and w_crop > 0:
#             img_2_placed[y_offset:y_offset+h_crop, x_offset:x_offset+w_crop] = img_2[:h_crop, :w_crop]
    
#     # 创建距离权重图
#     mask_1 = cv2.remap(np.ones_like(img_1, dtype=np.float32), 
#                       src_x.astype(np.float32), src_y.astype(np.float32),
#                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
#     mask_2 = np.zeros_like(img_2_placed, dtype=np.float32)
#     if 0 <= x_offset < out_width and 0 <= y_offset < out_height:
#         h_crop = min(h2, out_height - y_offset)
#         w_crop = min(w2, out_width - x_offset)
#         if h_crop > 0 and w_crop > 0:
#             mask_2[y_offset:y_offset+h_crop, x_offset:x_offset+w_crop] = 1
    
#     # 基于距离的权重计算
#     # 创建从中心到边界的距离图
#     center_x, center_y = out_width // 2, out_height // 2
#     distance_map = np.sqrt((x_grid - center_x)**2 + (y_grid - center_y)**2)
#     max_distance = np.sqrt(center_x**2 + center_y**2)
#     distance_weight = 1 - distance_map / max_distance  # 中心权重高，边缘权重低
#     distance_weight = distance_weight
#     # 结合可见性掩码和距离权重
#     weight_1 = mask_1 * distance_weight[..., np.newaxis]
#     weight_2 = mask_2 * (1 - distance_weight[..., np.newaxis])
    
#     # 归一化权重
#     total_weight = weight_1 + weight_2
#     total_weight = np.where(total_weight > 0, total_weight, 1)
    
#     # 加权融合
#     result = (img_1_warped * weight_1 + img_2_placed * weight_2) / total_weight
    
#     return np.clip(result, 0, 255).astype(np.uint8)

def generate_panorama_old(ordered_img_seq):
    len = np.shape(ordered_img_seq)[0]
    mid = int(len/2) # middle anchor
    i = mid-1
    j = mid+1
    principle_img = ordered_img_seq[mid]
    while(j < len):
        pixels1, pixels2 = feature_matching(ordered_img_seq[j], principle_img)
        homo_matrix = align_pair(pixels1, pixels2)
        principle_img = stitch_blend(
            ordered_img_seq[j], principle_img, homo_matrix)
        principle_img=np.uint8(principle_img)
        j = j+1  
    while(i >= 0):
        pixels1, pixels2 = feature_matching(ordered_img_seq[i], principle_img)
        homo_matrix = align_pair(pixels1, pixels2)
        principle_img = stitch_blend(
            ordered_img_seq[i], principle_img, homo_matrix)
        principle_img=np.uint8(principle_img)
        i = i-1  
    est_pano = principle_img
    return est_pano

# def feather_blend(img_1, img_2, est_homo):
#     """
#     使用羽化算法融合两张图像
#     """
#     h1, w1 = img_1.shape[:2]
#     h2, w2 = img_2.shape[:2]
    
#     # 计算变换后的边界
#     corners = np.array([[0, 0, 1], [w1, 0, 1], [0, h1, 1], [w1, h1, 1]], dtype=np.float64)
#     transformed_corners = np.dot(est_homo, corners.T).T
#     transformed_corners = transformed_corners / transformed_corners[:, 2:3]
    
#     # 计算输出边界
#     x_min = int(min(0, np.min(transformed_corners[:, 0])))
#     y_min = int(min(0, np.min(transformed_corners[:, 1])))
#     x_max = int(max(w2, np.max(transformed_corners[:, 0])))
#     y_max = int(max(h2, np.max(transformed_corners[:, 1])))
    
#     out_width = x_max - x_min + 1
#     out_height = y_max - y_min + 1
    
#     # 创建坐标网格
#     x_coords = np.arange(out_width, dtype=np.float32)
#     y_coords = np.arange(out_height, dtype=np.float32)
#     x_grid, y_grid = np.meshgrid(x_coords, y_coords)
    
#     # 调整坐标
#     x_adjusted = x_grid + x_min
#     y_adjusted = y_grid + y_min
    
#     # 计算逆变换
#     try:
#         homo_inv = np.linalg.inv(est_homo)
#     except:
#         homo_inv = np.linalg.pinv(est_homo)
    
#     # 应用逆变换
#     src_x = (homo_inv[0,0]*x_adjusted + homo_inv[0,1]*y_adjusted + homo_inv[0,2]) / \
#             (homo_inv[2,0]*x_adjusted + homo_inv[2,1]*y_adjusted + homo_inv[2,2] + 1e-10)
#     src_y = (homo_inv[1,0]*x_adjusted + homo_inv[1,1]*y_adjusted + homo_inv[1,2]) / \
#             (homo_inv[2,0]*x_adjusted + homo_inv[2,1]*y_adjusted + homo_inv[2,2] + 1e-10)
    
#     # 重映射img_1
#     img_1_warped = cv2.remap(img_1, src_x.astype(np.float32), src_y.astype(np.float32),
#                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
#     # 放置img_2
#     img_2_placed = np.zeros((out_height, out_width, img_2.shape[2]), dtype=img_2.dtype)
#     x_offset, y_offset = -x_min, -y_min
#     if 0 <= x_offset < out_width and 0 <= y_offset < out_height:
#         h_crop = min(h2, out_height - y_offset)
#         w_crop = min(w2, out_width - x_offset)
#         if h_crop > 0 and w_crop > 0:
#             img_2_placed[y_offset:y_offset+h_crop, x_offset:x_offset+w_crop] = img_2[:h_crop, :w_crop]
    
#     # 创建羽化权重图
#     mask_1 = cv2.remap(np.ones_like(img_1[:,:,:1], dtype=np.float32), 
#                       src_x.astype(np.float32), src_y.astype(np.float32),
#                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
#     mask_1 = mask_1.squeeze()
    
#     mask_2 = np.zeros((out_height, out_width), dtype=np.float32)
#     if 0 <= x_offset < out_width and 0 <= y_offset < out_height:
#         h_crop = min(h2, out_height - y_offset)
#         w_crop = min(w2, out_width - x_offset)
#         if h_crop > 0 and w_crop > 0:
#             mask_2[y_offset:y_offset+h_crop, x_offset:x_offset+w_crop] = 1
    
#     # 羽化融合：创建平滑的权重过渡
#     # 使用距离变换创建羽化效果
#     kernel = np.ones((5, 5), np.uint8)
    
#     # 对mask_1进行距离变换
#     mask_1_binary = (mask_1 > 0.5).astype(np.uint8)
#     dist_transform_1 = cv2.distanceTransform(mask_1_binary, cv2.DIST_L2, 5)
#     max_dist_1 = np.max(dist_transform_1)
#     if max_dist_1 > 0:
#         weight_1 = np.clip(dist_transform_1 / max_dist_1, 0, 1)
#     else:
#         weight_1 = mask_1
    
#     # 对mask_2进行距离变换
#     mask_2_binary = (mask_2 > 0.5).astype(np.uint8)
#     dist_transform_2 = cv2.distanceTransform(mask_2_binary, cv2.DIST_L2, 5)
#     max_dist_2 = np.max(dist_transform_2)
#     if max_dist_2 > 0:
#         weight_2 = np.clip(dist_transform_2 / max_dist_2, 0, 1)
#     else:
#         weight_2 = mask_2
    
#     # 归一化权重
#     total_weight = weight_1 + weight_2
#     total_weight = np.where(total_weight > 0, total_weight, 1)
    
#     # 羽化融合
#     if len(img_1.shape) == 3:
#         result = np.zeros((out_height, out_width, img_1.shape[2]), dtype=np.float32)
#         for c in range(img_1.shape[2]):
#             result[:, :, c] = (img_1_warped[:, :, c] * weight_1 + img_2_placed[:, :, c] * weight_2) / total_weight
#     else:
#         result = (img_1_warped * weight_1 + img_2_placed * weight_2) / total_weight
    
#     return np.clip(result, 0, 255).astype(np.uint8)


def generate_panorama(ordered_img_seq):
    len_seq = np.shape(ordered_img_seq)[0]
    if len_seq == 1:
        return ordered_img_seq[0]
    
    # 选择中间图像作为参考图像
    reference_idx = len_seq // 2
    
    # 计算相邻图像间的变换矩阵
    homographies = []
    for i in range(len_seq - 1):
        print(f"计算图像 {i} 和 {i+1} 之间的单应矩阵")
        pixels1, pixels2 = feature_matching(ordered_img_seq[i], ordered_img_seq[i+1])
        homo_matrix = align_pair(pixels1, pixels2)
        homographies.append(homo_matrix)
    
    # 计算每张图像到参考图像的累积变换矩阵
    transforms_to_reference = [None] * len_seq
    transforms_to_reference[reference_idx] = np.eye(3, dtype=np.float64)  # 参考图像变换为单位矩阵
    
    # 计算右侧图像到参考图像的变换
    for i in range(reference_idx, len_seq - 1):
        transforms_to_reference[i + 1] = transforms_to_reference[i] @ np.linalg.inv(homographies[i])
    
    # 计算左侧图像到参考图像的变换
    for i in range(reference_idx - 1, -1, -1):
        transforms_to_reference[i] = transforms_to_reference[i + 1] @ homographies[i]
    
    # 计算所有图像在统一坐标系下的边界
    all_corners = []
    for i in range(len_seq):
        h, w = ordered_img_seq[i].shape[:2]
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64)
        transformed_corners = np.dot(transforms_to_reference[i], corners.T).T
        transformed_corners = transformed_corners / transformed_corners[:, 2:3]
        all_corners.append(transformed_corners[:, :2])
    
    all_corners = np.vstack(all_corners)
    x_min, y_min = np.min(all_corners, axis=0)
    x_max, y_max = np.max(all_corners, axis=0)
    
    # 计算画布大小
    out_width = int(x_max - x_min + 1)
    out_height = int(y_max - y_min + 1)
    
    # 调整变换矩阵以考虑画布偏移
    offset_transform = np.array([[1, 0, -x_min],
                               [0, 1, -y_min],
                               [0, 0, 1]], dtype=np.float64)
    adjusted_transforms = [offset_transform @ t for t in transforms_to_reference]
    
    # 创建结果图像和权重累积矩阵
    if len(ordered_img_seq[0].shape) == 3:
        result = np.zeros((out_height, out_width, ordered_img_seq[0].shape[2]), dtype=np.float64)
    else:
        result = np.zeros((out_height, out_width), dtype=np.float64)
    weight_sum = np.zeros((out_height, out_width), dtype=np.float64)
    # 逐张处理图像并融合
    for i in range(len_seq):
        img = ordered_img_seq[i].astype(np.float64)
        transform = adjusted_transforms[i]
        
        # 计算逆变换矩阵
        try:
            inv_transform = np.linalg.inv(transform).astype(np.float32)
        except np.linalg.LinAlgError:
            inv_transform = np.linalg.pinv(transform).astype(np.float32)
        
        # 创建输出坐标网格
        x = np.arange(out_width, dtype=np.float32)
        y = np.arange(out_height, dtype=np.float32)
        x_grid, y_grid = np.meshgrid(x, y)
        
        # 计算源图像坐标（逆变换）
        z = inv_transform[2, 0] * x_grid + inv_transform[2, 1] * y_grid + inv_transform[2, 2] + 1e-10
        src_x = (inv_transform[0, 0] * x_grid + inv_transform[0, 1] * y_grid + inv_transform[0, 2]) / z
        src_y = (inv_transform[1, 0] * x_grid + inv_transform[1, 1] * y_grid + inv_transform[1, 2]) / z
        
        # 重映射图像到当前画布
        if len(img.shape) == 3:
            warped_img = cv2.remap(img, src_x, src_y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # 创建图像掩码（扩展到3通道以匹配彩色图像）
            mask = cv2.remap(np.ones((img.shape[0], img.shape[1], 1), dtype=np.float32),
                            src_x, src_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = np.stack([mask]*3, axis=2)
        else:
            warped_img = cv2.remap(img, src_x, src_y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.remap(np.ones_like(img, dtype=np.float32),
                            src_x, src_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
        weight_sum += mask.sum(axis=2) if len(mask.shape) == 3 else mask  # 权重总和按通道求和
        result += warped_img * mask 

    # 归一化权重（处理彩色图像的通道维度）
    if len(result.shape) == 3:
        result = np.divide(result, weight_sum[:, :, np.newaxis] / 3,
                        out=np.zeros_like(result), where=weight_sum[:, :, np.newaxis] > 0)
    else:
        result = np.divide(result, weight_sum,
                        out=np.zeros_like(result), where=weight_sum > 0)
    
    return np.clip(result, 0, 255).astype(np.uint8)

# def generate_panorama(ordered_img_seq):
#     len_seq = np.shape(ordered_img_seq)[0]
#     if len_seq == 1:
#         return ordered_img_seq[0]
    
#     # 选择中间图像作为参考图像（基础视角）
#     reference_idx = len_seq // 2
    
#     # 计算相邻图像间的变换矩阵
#     homographies = []
    
#     for i in range(len_seq - 1):
#         print(f"Computing homography between image {i} and {i+1}")
#         pixels1, pixels2 = feature_matching(ordered_img_seq[i], ordered_img_seq[i+1])
#         homo_matrix = align_pair(pixels1, pixels2)
#         homographies.append(homo_matrix)
#         print(f"Homography {i}: {homo_matrix}")
    
#     # 计算每张图像到参考图像的累积变换矩阵
#     transforms_to_reference = [None] * len_seq
#     transforms_to_reference[reference_idx] = np.eye(3, dtype=np.float64)  # 参考图像的变换是单位矩阵
    
#     # 向右计算变换（参考图像右侧的图像）
#     for i in range(reference_idx, len_seq - 1):
#         transforms_to_reference[i + 1] = transforms_to_reference[i] @ np.linalg.inv(homographies[i])
    
#     # 向左计算变换（参考图像左侧的图像）
#     for i in range(reference_idx - 1, -1, -1):
#         transforms_to_reference[i] = transforms_to_reference[i + 1] @ homographies[i]
    
#     # 计算所有图像在统一坐标系下的边界
#     all_corners = []
#     for i in range(len_seq):
#         h, w = ordered_img_seq[i].shape[:2]
#         corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64)
#         transformed_corners = np.dot(transforms_to_reference[i], corners.T).T
#         transformed_corners = transformed_corners / transformed_corners[:, 2:3]
#         all_corners.append(transformed_corners[:, :2])
    
#     all_corners = np.vstack(all_corners)
#     x_min, y_min = np.min(all_corners, axis=0)
#     x_max, y_max = np.max(all_corners, axis=0)
    
#     # 计算实际需要的画布大小
#     actual_width = int(x_max - x_min + 1)
#     actual_height = int(y_max - y_min + 1)
#     actual_pixels = actual_width * actual_height
    
#     print(f"Actual canvas size: {actual_width} x {actual_height} = {actual_pixels} pixels")
    
#     # 如果像素数超过1000万，则进行缩放
#     max_pixels = 10000000  # 1000万像素
#     if actual_pixels > max_pixels:
#         scale_factor = np.sqrt(max_pixels / actual_pixels)
#         out_width = int(actual_width * scale_factor)
#         out_height = int(actual_height * scale_factor)
#         print(f"Scaling down to: {out_width} x {out_height} (scale factor: {scale_factor:.4f})")
#     else:
#         out_width = actual_width
#         out_height = actual_height
#         scale_factor = 1.0
#         print(f"Using actual size: {out_width} x {out_height}")
    
#     # 调整变换矩阵以考虑画布偏移和缩放
#     scale_transform = np.array([[scale_factor, 0, 0],
#                               [0, scale_factor, 0],
#                               [0, 0, 1]], dtype=np.float64)
#     offset_transform = np.array([[1, 0, -x_min * scale_factor],
#                                [0, 1, -y_min * scale_factor],
#                                [0, 0, 1]], dtype=np.float64)
#     final_transform = offset_transform @ scale_transform
    
#     adjusted_transforms = []
#     for i in range(len_seq):
#         adjusted_transforms.append(final_transform @ transforms_to_reference[i])
    
#     # 创建结果图像和权重图像
#     if len(ordered_img_seq[0].shape) == 3:
#         result = np.zeros((out_height, out_width, ordered_img_seq[0].shape[2]), dtype=np.float64)
#     else:
#         result = np.zeros((out_height, out_width), dtype=np.float64)
    
#     weight_sum = np.zeros((out_height, out_width), dtype=np.float64)
    
#      # 逐张处理图像并融合（使用stitch blending风格的加权融合）
#     for i in range(len_seq):
#         img = ordered_img_seq[i].astype(np.float64)
#         transform = adjusted_transforms[i]
        
#         # 计算逆变换矩阵
#         try:
#             inv_transform = np.linalg.inv(transform).astype(np.float32)
#         except np.linalg.LinAlgError:
#             inv_transform = np.linalg.pinv(transform).astype(np.float32)
        
#         # 创建输出坐标网格
#         x = np.arange(out_width, dtype=np.float32)
#         y = np.arange(out_height, dtype=np.float32)
#         x_grid, y_grid = np.meshgrid(x, y)
        
#         # 计算源图像坐标（逆变换）
#         z = inv_transform[2, 0] * x_grid + inv_transform[2, 1] * y_grid + inv_transform[2, 2] + 1e-10
#         src_x = (inv_transform[0, 0] * x_grid + inv_transform[0, 1] * y_grid + inv_transform[0, 2]) / z
#         src_y = (inv_transform[1, 0] * x_grid + inv_transform[1, 1] * y_grid + inv_transform[1, 2]) / z
        
#         # 重映射图像到当前画布
#         if len(img.shape) == 3:
#             warped_img = cv2.remap(img, src_x, src_y, cv2.INTER_LINEAR,
#                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
#             # 创建图像掩码（用于计算权重）
#             mask = cv2.remap(np.ones((img.shape[0], img.shape[1], 1), dtype=np.float32),
#                            src_x, src_y, cv2.INTER_LINEAR,
#                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
#         else:
#             warped_img = cv2.remap(img, src_x, src_y, cv2.INTER_LINEAR,
#                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
#             mask = cv2.remap(np.ones_like(img, dtype=np.float32),
#                            src_x, src_y, cv2.INTER_LINEAR,
#                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
#         mask = mask.squeeze()
#         weight_sum += mask
#         result += warped_img * mask  # 加权累加
    
#     # 归一化权重（避免重叠区域过亮）
#     result = np.divide(result, weight_sum[:, :, np.newaxis] if len(result.shape) == 3 else weight_sum,
#                       out=np.zeros_like(result), where=weight_sum > 0)
    
#     return np.clip(result, 0, 255).astype(np.uint8)

def test_blend():
    img_1 = cv2.imread(f'{IMGDIR}/1_1.jpg')
    img_2 = cv2.imread(f'{IMGDIR}/1_2.jpg')
    homo = align_pair(feature_matching(img_1, img_2)[0], feature_matching(img_1, img_2)[1])
    output_img = stitch_blend(img_1, img_2, homo.astype(np.float32))
    cv2.imwrite("outputs/blend_1.jpg", output_img)


def merge_each():
    for i in range(0,1):
        img_a = cv2.imread(f'{IMGDIR}/panoramas/Xue-Mountain-Entrance/DSC_0{i+171}.jpg')
        img_b = cv2.imread(f'{IMGDIR}/panoramas/Xue-Mountain-Entrance/DSC_0{i+172}.jpg')
        img_list =  [img_a,img_b]
        pano = generate_panorama(img_list)
        test_matching(f'{IMGDIR}/panoramas/Xue-Mountain-Entrance/DSC_0{i+171}.jpg', f'{IMGDIR}/panoramas/Xue-Mountain-Entrance/DSC_0{i+172}.jpg', f'outputs/merge_each/match{i}.jpg')
        cv2.imwrite(f'outputs/merge_each/merge{i}.jpg', pano)

def panorama_parrington(l = 0, r = 17): 
    img_list = []
    for i in range(l, r+1):
        if i < 10:
            img_list.append(cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn0{i}.jpg'))
        else:
            img_list.append(cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn{i}.jpg'))
    pano = generate_panorama(img_list)
    cv2.imwrite(f'outputs/panorama_3.jpg', pano)

def panorama_library(l = 1, r = 5):
    # img_1 = cv2.imread(f'{IMGDIR}/panoramas/library/1.jpg')
    # img_2 = cv2.imread(f'{IMGDIR}/panoramas/library/2.jpg')
    # img_3 = cv2.imread(f'{IMGDIR}/panoramas/library/3.jpg')
    # img_4 = cv2.imread(f'{IMGDIR}/panoramas/library/4.jpg')
    # img_5 = cv2.imread(f'{IMGDIR}/panoramas/library/5.jpg')
    img_list=[]
    for i in range(l, r+1):
        img_list.append(cv2.imread(f'{IMGDIR}/panoramas/library/{i}.jpg'))
    # img_list.append(img_1)
    # img_list.append(img_2)
    # img_list.append(img_3)
    # img_list.append(img_4)
    # img_list.append(img_5)
    pano = generate_panorama(img_list)
    cv2.imwrite("outputs/panorama_2.jpg", pano)

def panorama_grail(l = 1, r = 7): 
    img_list = []
    for i in range(l, r+1):
        if i < 10:
            img_list.append(cv2.imread(f'{IMGDIR}/panoramas/grail/grail0{i}.jpg'))
        else:
            img_list.append(cv2.imread(f'{IMGDIR}/panoramas/grail/grail{i}.jpg'))
    pano = generate_panorama(img_list)
    cv2.imwrite(f'outputs/panorama_1.jpg', pano)

def panorama_xue_mountain_entrance(l = 2, r = 7):
    img_list = []
    for i in range(l, r+1):
        img_list.append(cv2.imread(f'{IMGDIR}/panoramas/Xue-Mountain-Entrance/DSC_0{170+i}.jpg'))
    pano = generate_panorama(img_list)
    cv2.imwrite(f'outputs/panorama_4.jpg', pano)

if __name__ == '__main__':
    # test_corner_detection()
    # make image list
    # call generate panorama and it should work well
    # save the generated image following the requirements
    # path0 = f'{IMGDIR}/panoramas/Xue-Mountain-Entrance/DSC_0'
    # path0_ = f'.jpg'
    # for i in range(1, 12):
    #     test_matching(path0 + str(i+171) + path0_, path0 + str(i+171+1) + path0_, f'test_matching_{i}.jpg')
    # assert(False)
    # test_matching(f'{IMGDIR}/1_1.jpg',
    #               f'{IMGDIR}/1_2.jpg')

    # test_blend()

    # merge_each()

    # panorama_parrington(0,4)

    panorama_library(1,5)

    panorama_grail(1, 7)

    # panorama_xue_mountain_entrance(6, 8)

    # assert(False)
    # an example
    # for i in range(0,7):
    #     img_a = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn0{i}.jpg')
    #     img_b = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn0{i+1}.jpg')
    #     img_list =  [img_a,img_b]
    #     pano = generate_panorama(img_list)
    #     cv2.imwrite(f"outputs/panorama_{i}_{i+1}.jpg", pano)

