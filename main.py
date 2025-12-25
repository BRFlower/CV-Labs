from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import scipy
def visualize_matches(I1, I2, matches):
    # display two images side-by-side with matches
    # this code is to help you visualize the matches, you don't need
    # to use it to produce the results for the assignment

    I3 = np.zeros((I1.size[1],I1.size[0]*2,3) )
    I3[:,:I1.size[0],:] = I1
    I3[:,I1.size[0]:,:] = I2
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.imshow(np.array(I3).astype(np.uint8))
    ax.plot(matches[:,0],matches[:,1],  '+r')
    ax.plot( matches[:,2] + I1.size[0], matches[:,3], '+r')
    ax.plot([matches[:,0], matches[:,2]+I1.size[0]],[matches[:,1], matches[:,3]], 'r')
    plt.show()

def normalize_points(pts):
    # Normalize points
    # 1. calculate mean and std
    # 2. build a transformation matrix
    # :return normalized_pts: normalized points
    # :return T: transformation matrix from original to normalized points
    point_0 = pts[:,:-1] / (pts[:,-1].reshape(-1,1))
    mean = np.mean(point_0, axis = 0)
    std = np.std(point_0, axis = 0)
    std[np.abs(std) < 1e-12] = 1
    normalized_pts = np.concatenate([(point_0 - mean) / std, np.ones((pts.shape[0],1))],axis = 1)
    # T = np.array([[std[1], 0, -std[1] * mean[0]], [0, std[0], -std[0] * mean[1]], [0, 0, std[0]*std[1]]])
    T = np.array([[1/std[0], 0, -mean[0]/std[0]], 
                  [0, 1/std[1], -mean[1]/std[1]], 
                  [0, 0, 1]])
    return normalized_pts, T
# r1'^T = T * r1^T

def fit_fundamental(matches, normalize = True):
    # Calculate fundamental matrix from ground truth matches
    # 1. (normalize points if necessary)
    # 2. (x2, y2, 1) * F * (x1, y1, 1)^T = 0 -> AX = 0
    # X = (f_11, f_12, ..., f_33) 
    # build A(N x 9) from matches(N x 4) according to Eight-Point Algorithm
    # 3. use SVD (np.linalg.svd) to decomposite the matrix
    # 4. take the smallest eigen vector(9, ) as F(3 x 3)
    # 5. use SVD to decomposite F, set the smallest eigenvalue as 0, and recalculate F
    # 6. Report your fundamental matrix results
    n = matches.shape[0]
    assert n > 8, 'Not enough matches'
    S1 = np.concatenate([matches[:,0:2], np.ones((n,1))], axis = 1)
    S2 = np.concatenate([matches[:,2:4], np.ones((n,1))], axis = 1)
    if normalize:
        S1_prime, T1 = normalize_points(S1)
        S2_prime, T2 = normalize_points(S2)
    else:
        S1_prime, T1 = S1, np.eye(3)
        S2_prime, T2 = S2, np.eye(3)
    # assert (S1_prime == S1 @ T1.T).max()<1e-10, "normalize_points is not correct"
    # assert (S2_prime == S2 @ T2.T).max()<1e-10, "normalize_points is not correct"
    # S2_prime  x F x S1_prime = 0
    x1 = S1_prime[:,0]
    y1 = S1_prime[:,1]
    z1 = S1_prime[:,2]
    x2 = S2_prime[:,0]
    y2 = S2_prime[:,1]
    z2 = S2_prime[:,2]

    A = np.zeros((n, 9))
    A[:, 0] = x2 * x1
    A[:, 1] = x2 * y1
    A[:, 2] = x2 * z1
    A[:, 3] = y2 * x1
    A[:, 4] = y2 * y1
    A[:, 5] = y2 * z1
    A[:, 6] = z2 * x1
    A[:, 7] = z2 * y1
    A[:, 8] = z2 * z1
    
    # A = np.einsum('ij,ik->ijk', S2_prime, S1_prime).reshape(n, -1)
    
    U, S, Vt = np.linalg.svd(A)
    # V[:,-1] = Vt[-1,:]
    X = Vt[-1, :]
    F1 = np.reshape(X, (3, 3))

    # 5
    U_F, S_F, Vt_F = np.linalg.svd(F1)
    S_F[2] = 0
    F2 = U_F @ np.diag(S_F) @ Vt_F
    # F2 = F2 / np.linalg.norm(F2)
    # error = np.max(np.abs(S2_prime @ F2 @ S1_prime.T))
    # assert error < 1e-10, "1 Your fundamental matrix is not correct"

    F = T2.T @ F2 @ T1
    # print(np.linalg.norm(F))
    F = F / np.linalg.norm(F)
    # error = np.max(np.abs(S2 @ F @ S1.T))
    # assert error < 1, "Your fundamental matrix is not correct"
    return F

def visualize_fundamental(matches, F, I1, I2):
    # Visualize the fundamental matrix in image 2
    N = len(matches)
    M = np.c_[matches[:,0:2], np.ones((N,1))].transpose()
    L1 = np.matmul(F, M).transpose() # transform points from 
    # the first image to get epipolar lines in the second image

    # find points on epipolar lines L closest to matches(:,3:4)
    l = np.sqrt(L1[:,0]**2 + L1[:,1]**2)
    L = np.divide(L1, np.kron(np.ones((3,1)), l).transpose())   # rescale the line
    pt_line_dist = np.multiply(L, np.c_[matches[:, 2:4], np.ones((N, 1))]).sum(axis = 1)
    closest_pt = matches[:, 2:4] - np.multiply(L[:, 0:2],np.kron(np.ones((2, 1)), pt_line_dist).transpose())

    # find endpoints of segment on epipolar line (for display purposes)
    pt1 = closest_pt - np.c_[L[:,1], -L[:,0]] * 10    # offset from the closest point is 10 pixels
    pt2 = closest_pt + np.c_[L[:,1], -L[:,0]] * 10

    # display points and segments of corresponding epipolar lines
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.imshow(np.array(I2).astype(np.uint8))
    ax.plot(matches[:, 2],matches[:, 3],  '+r')
    ax.plot([matches[:, 2], closest_pt[:, 0]],[matches[:, 3], closest_pt[:, 1]], 'r')
    ax.plot([pt1[:, 0], pt2[:, 0]],[pt1[:, 1], pt2[:, 1]], 'g')
    plt.show()

def evaluate_fundamental(matches, F):
    N = len(matches)
    points1, points2 = matches[:, :2], matches[:, 2:]
    points1_homogeneous = np.concatenate([points1, np.ones((N, 1))], axis=1)
    points2_homogeneous = np.concatenate([points2, np.ones((N, 1))], axis=1)
    product = np.dot(np.dot(points2_homogeneous, F), points1_homogeneous.T)
    diag = np.diag(product)
    residual = np.mean(diag ** 2)
    return residual

## Task 0: Load data and visualize
## load images and match files for the first example
## matches[:, :2] is a point in the first image
## matches[:, 2:] is a corresponding point in the second image

library_image1 = Image.open('data/library1.jpg')
library_image2 = Image.open('data/library2.jpg')
library_matches = np.loadtxt('data/library_matches.txt')

lab_image1 = Image.open('data/lab1.jpg')
lab_image2 = Image.open('data/lab2.jpg')
lab_matches = np.loadtxt('data/lab_matches.txt')

## Visualize matches
visualize_matches(library_image1, library_image2, library_matches)
visualize_matches(lab_image1, lab_image2, lab_matches)

## Task 1: Fundamental matrix
## display second image with epipolar lines reprojected from the first image

# first, fit fundamental matrix to the matches
# Report your fundamental matrices, visualization and evaluation results
# library_F = fit_fundamental(library_matches) # this is a function that you should write
# visualize_fundamental(library_matches, library_F, library_image1, library_image2)
# assert evaluate_fundamental(library_matches, library_F) < 0.5

# lab_F = fit_fundamental(lab_matches) # this is a function that you should write
# visualize_fundamental(lab_matches, lab_F, lab_image1, lab_image2) 
# assert evaluate_fundamental(lab_matches, lab_F) < 0.5

# library_F = fit_fundamental(library_matches, False) # this is a function that you should write
# visualize_fundamental(library_matches, library_F, library_image1, library_image2)
# assert evaluate_fundamental(library_matches, library_F) < 0.5

# lab_F = fit_fundamental(lab_matches, False) # this is a function that you should write
# visualize_fundamental(lab_matches, lab_F, lab_image1, lab_image2) 
# assert evaluate_fundamental(lab_matches, lab_F) < 0.5

print("=== 归一化八点算法结果 ===")
library_F = fit_fundamental(library_matches, True)
library_eval_norm = evaluate_fundamental(library_matches, library_F)
print("Library图像对 - 归一化方法基础矩阵:")
print(library_F)
print(f"Library图像对 - 归一化方法评估残差: {library_eval_norm}")

visualize_fundamental(library_matches, library_F, library_image1, library_image2)

lab_F = fit_fundamental(lab_matches, True)
lab_eval_norm = evaluate_fundamental(lab_matches, lab_F)
print("Lab图像对 - 归一化方法基础矩阵:")
print(lab_F)
print(f"Lab图像对 - 归一化方法评估残差: {lab_eval_norm}")

visualize_fundamental(lab_matches, lab_F, lab_image1, lab_image2) 

assert evaluate_fundamental(library_matches, library_F) < 0.5
assert evaluate_fundamental(lab_matches, lab_F) < 0.5

# 未归一化版本
print("\n=== 未归一化八点算法结果 ===")
library_F_unnorm = fit_fundamental(library_matches, False)
library_eval_unnorm = evaluate_fundamental(library_matches, library_F_unnorm)
print("Library图像对 - 未归一化方法基础矩阵:")
print(library_F_unnorm)
print(f"Library图像对 - 未归一化方法评估残差: {library_eval_unnorm}")

visualize_fundamental(library_matches, library_F_unnorm, library_image1, library_image2)

lab_F_unnorm = fit_fundamental(lab_matches, False)
lab_eval_unnorm = evaluate_fundamental(lab_matches, lab_F_unnorm)
print("Lab图像对 - 未归一化方法基础矩阵:")
print(lab_F_unnorm)
print(f"Lab图像对 - 未归一化方法评估残差: {lab_eval_unnorm}")

visualize_fundamental(lab_matches, lab_F_unnorm, lab_image1, lab_image2) 

assert evaluate_fundamental(library_matches, library_F_unnorm) < 0.5
assert evaluate_fundamental(lab_matches, lab_F_unnorm) < 0.5

# 输出比较结果
print("\n=== 结果比较 ===")
print(f"Library图像对:")
print(f"  归一化方法残差: {library_eval_norm:.8f}")
print(f"  未归一化方法残差: {library_eval_unnorm:.8f}")
print(f"  改进程度: {((library_eval_unnorm - library_eval_norm) / library_eval_unnorm * 100):.2f}%")

print(f"Lab图像对:")
print(f"  归一化方法残差: {lab_eval_norm:.8f}")
print(f"  未归一化方法残差: {lab_eval_unnorm:.8f}")
print(f"  改进程度: {((lab_eval_unnorm - lab_eval_norm) / lab_eval_unnorm * 100):.2f}%")

# unnormalized

## Task 2: Camera Calibration
print("=== task 2: camera calibration ===")
def calc_projection(points_2d, points_3d):
    # Calculate camera projection matrices
    # 1. Points_2d = P * Points_3d -> AX = 0
    # X = (p_11, p_12, ..., p_34) is flatten of P
    # build matrix A(2*N, 12) from points_2d
    # 2. SVD decomposite A
    # 3. take the eigen vector(12, ) of smallest eigen value
    # 4. return projection matrix(3, 4)
    # :param points_2d: 2D points N x 2
    # :param points_3d: 3D points N x 3
    # :return P: projection matrix
    n = points_2d.shape[0]
    one = np.ones(n)
    zero = np.zeros(n)
    x1 = points_2d[:, 0]
    y1= points_2d[:, 1]
    x2 = points_3d[:, 0]
    y2 = points_3d[:, 1]
    z2 = points_3d[:, 2]
    points_3d_homo = np.c_[x2, y2, z2, one]

    A = np.zeros((2 * n, 12))
    
    # 第一组方程的系数 (第1行 - u*第3行)
    A[0::2, 0:4] = points_3d_homo                    # p11,p12,p13,p14系数
    A[0::2, 8:12] = -x1[:, np.newaxis] * points_3d_homo    # p31,p32,p33,p34系数*(-u)
    
    # 第二组方程的系数 (第2行 - v*第3行)
    A[1::2, 4:8] = points_3d_homo                    # p21,p22,p23,p24系数
    A[1::2, 8:12] = -y1[:, np.newaxis] * points_3d_homo    # p31,p32,p33,p34系数*(-v)
    
    U, S, Vt = np.linalg.svd(A)
    P = Vt[-1, :].reshape(3, 4)
    P = P / np.linalg.norm(P)
    
    return P

def rq_decomposition(P):
    # Use RQ decomposition to calculte K, R, T
    # 1. perform RQ decomposition on left-most 3x3 matrix of P(3 x 4) to get K, R
    # 2. calculate T by P = K[R|T]
    # 3. normalize to set K[2, 2] = 1
    # :param P: projection matrix
    # :return K, R, T: camera matrices
    M = P[:, :3]
    Q0,R0 = np.linalg.qr(np.fliplr(M.T))
    Q = np.fliplr(Q0).T
    R = np.fliplr(np.flipud(R0)).T
    # M = R @ Q
    K = R
    T = np.linalg.inv(K) @ P[:, 3]
    
    K = K / K[2, 2]
    return K, R, T

def evaluate_points(P, points_2d, points_3d):
    # Visualize the actual 2D points and the projected 2D points calculated from
    # the projection matrix
    # You do not need to modify anything in this function, although you can if you
    # want to
    # :param P: projection matrix 3 x 4
    # :param points_2d: 2D points N x 2
    # :param points_3d: 3D points N x 3
    # :return points_3d_proj: project 3D points to 2D by P
    # :return residual: residual of points_3d_proj and points_2d

    N = len(points_3d)
    points_3d = np.hstack((points_3d, np.ones((N, 1))))
    points_3d_proj = np.dot(P, points_3d.T).T
    u = points_3d_proj[:, 0] / points_3d_proj[:, 2]
    v = points_3d_proj[:, 1] / points_3d_proj[:, 2]
    residual = np.sum(np.hypot(u-points_2d[:, 0], v-points_2d[:, 1]))
    points_3d_proj = np.hstack((u[:, np.newaxis], v[:, np.newaxis]))
    return points_3d_proj, residual

def triangulate_points(P1, P2, point1, point2):
    # Use linear least squares to triangulation 3d points
    # 1. Solve: point1 = P1 * point_3d
    #           point2 = P2 * point_3d
    # 2. use SVD decomposition to solve linear equations
    # :param P1, P2 (3 x 4): projection matrix of two cameras
    # :param point1, point2: points in two images
    # :return point_3d: 3D points calculated by triangulation

    # (P1 * X) cross (u1,v1,1) = 0
    # (P2 * x) cross (u2,v2,1) = 0
    # p11*X + p12*Y + p13*Z + p14 - u1*(p31*X + p32*Y + p33*Z + p34) = 0
    # p21*X + p22*Y + p23*Z + p24 - v1*(p31*X + p32*Y + p33*Z + p34) = 0
    # p11'*X + p12'*Y + p13'*Z + p14' - u2*(p31'*X + p32'*Y + p33'*Z + p34') = 0
    # p21'*X + p22'*Y + p23'*Z + p24' - v2*(p31'*X + p32'*Y + p33'*Z + p34') = 0
    A = np.zeros((4,4))
    A[0, :] = P1[0,:] - point1[0] * P1[2,:]
    A[1, :] = P1[1,:] - point1[1] * P1[2,:]
    A[2, :] = P2[0,:] - point2[0] * P2[2,:]
    A[3, :] = P2[1,:] - point2[1] * P2[2,:]
    U,S,Vt = np.linalg.svd(A)
    X = Vt[-1, :]
    point_3d = X[:3] / X[3]
    return point_3d

def visualize_reprojection(points_2d_original, points_2d_reprojected, image, title):
    # 可视化重投影结果
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.imshow(np.array(image).astype(np.uint8))
    ax.plot(points_2d_original[:, 0], points_2d_original[:, 1], '+r', label='Original points')
    ax.plot(points_2d_reprojected[:, 0], points_2d_reprojected[:, 1], 'xb', label='Reprojected points')
    for i in range(len(points_2d_original)):
        ax.plot([points_2d_original[i, 0], points_2d_reprojected[i, 0]], 
                [points_2d_original[i, 1], points_2d_reprojected[i, 1]], 'g-', alpha=0.5)
    ax.legend()
    ax.set_title(title)
    plt.show()

lab_points_3d = np.loadtxt('data/lab_3d.txt')

projection_matrix = dict()
for key, points_2d in zip(["lab_a", "lab_b"], [lab_matches[:, :2], lab_matches[:, 2:]]):
    P = calc_projection(points_2d, lab_points_3d)
    points_3d_proj, residual = evaluate_points(P, points_2d, lab_points_3d)
    distance = np.mean(np.linalg.norm(points_2d - points_3d_proj))
    # Check: residual should be < 20 and distance should be < 4 
    # print("{} residual: {}, distance: {}".format(key, residual, distance))
    
    print(f"Lab图像 {key} 投影矩阵:")
    print(P)
    print(f"重投影残差: {residual}")
    print(f"平均重投影距离: {distance}")
    
    # 可视化重投影结果
    visualize_reprojection(points_2d, points_3d_proj, 
                         lab_image1 if key == "lab_a" else lab_image2, 
                         f"Lab图像 {key} 重投影结果")
    
    assert residual < 20.0 and distance < 4.0
    projection_matrix[key] = P

## Task 3
print("\n=== Task 3: Camera Parameters ===")
## Camera Centers
projection_library_a = np.loadtxt('data/library1_camera.txt')
projection_library_b = np.loadtxt('data/library2_camera.txt')
projection_matrix["library_a"] = projection_library_a
projection_matrix["library_b"] = projection_library_b

camera_params = {}
for name, P in projection_matrix.items():
    # Paste your K, R, T results in your report
    K, R, T = rq_decomposition(P)

    camera_params[name] = (K, R, T)
    print(f"\n{name} 相机参数:")
    print("内参矩阵 K:")
    print(K)
    print("旋转矩阵 R:")
    print(R)
    print("平移向量 T:")
    print(T)


## Task 4: Triangulation
print("\n=== Task 4: 3D Triangulation ===")

lab_points_3d_estimated = []
lab_reprojection_errors = []

for i, (point_2d_a, point_2d_b, point_3d_gt) in enumerate(zip(lab_matches[:, :2], lab_matches[:, 2:], lab_points_3d)):
    point_3d_estimated = triangulate_points(projection_matrix['lab_a'], projection_matrix['lab_b'], point_2d_a, point_2d_b)

    # Residual between ground truth and estimated 3D points
    residual_3d = np.sum(np.linalg.norm(point_3d_gt - point_3d_estimated))
    assert residual_3d < 0.1
    lab_points_3d_estimated.append(point_3d_estimated)

    lab_reprojection_errors.append(residual_3d)    
    # 验证精度（前5个点）
    if i < 5:
        print(f"点 {i+1}: 真值 {point_3d_gt}, 估计 {point_3d_estimated}, 误差 {residual_3d}")

# Residual between re-projected and observed 2D points
lab_points_3d_estimated = np.stack(lab_points_3d_estimated)

avg_3d_error = np.mean(lab_reprojection_errors)
print(f"Lab场景平均3D重建误差: {avg_3d_error}")

_, residual_a = evaluate_points(projection_matrix['lab_a'], lab_matches[:, :2], lab_points_3d_estimated)
_, residual_b = evaluate_points(projection_matrix['lab_b'], lab_matches[:, 2:], lab_points_3d_estimated)
assert residual_a < 20 and residual_b < 20
assert avg_3d_error < 0.1

library_points_3d_estimated = []
for point_2d_a, point_2d_b in zip(library_matches[:, :2], library_matches[:, 2:]):
    point_3d_estimated = triangulate_points(projection_matrix['library_a'], projection_matrix['library_b'], point_2d_a, point_2d_b)
    library_points_3d_estimated.append(point_3d_estimated)

# Residual between re-projected and observed 2D points
library_points_3d_estimated = np.stack(library_points_3d_estimated)
_, residual_a_lib = evaluate_points(projection_matrix['library_a'], library_matches[:, :2], library_points_3d_estimated)
_, residual_b_lib = evaluate_points(projection_matrix['library_b'], library_matches[:, 2:], library_points_3d_estimated)

print(f"Library图像A重投影残差: {residual_a_lib}")
print(f"Library图像B重投影残差: {residual_b_lib}")

assert residual_a < 30 and residual_b < 30

## Task 5: Fundamental matrix estimation without ground-truth matches
import cv2

def fit_fundamental_without_gt(image1, image2):
    # Calculate fundamental matrix without groundtruth matches
    # 1. convert the images to gray
    # 2. compute SIFT keypoints and descriptors
    # 3. match descriptors with Brute Force Matcher
    # 4. select good matches
    # 5. extract matched keypoints
    # 6. compute fundamental matrix with RANSAC
    # :param image1, image2: two-view images
    # :return fundamental_matrix
    # :return matches: selected matched keypoints 
    gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)

    sift = cv2.SIFT_create()

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)
    
    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
    
    temp_matches = np.hstack([points1, points2])
    
    fundamental_matrix = fit_fundamental(temp_matches, normalize=True)
    
    residuals = []
    for i in range(len(temp_matches)):
        single_match = temp_matches[i:i+1, :]  # 保持二维数组格式
        residual = evaluate_fundamental(single_match, fundamental_matrix)
        residuals.append(residual)
    
    residuals = np.array(residuals)
    
    # 根据阈值筛选内点（阈值设为0.01）
    threshold = 0.01
    mask = residuals < threshold
    inlier_indices = np.where(mask)[0]
    
    # 提取内点
    inlier_points1 = points1[inlier_indices]
    inlier_points2 = points2[inlier_indices]
    inlier_matches = np.hstack([inlier_points1, inlier_points2])
    
    num_inliers = len(inlier_indices)
    avg_residual = np.mean(residuals[inlier_indices]) if num_inliers > 0 else 0
    
    print(f"总匹配点数: {len(good_matches)}")
    print(f"内点数量: {num_inliers}")
    print(f"内点比例: {num_inliers/len(good_matches)*100:.2f}%")
    print(f"内点平均残差: {avg_residual}")
    
    assert num_inliers > 10, 'Not enough inliers'
    return fundamental_matrix, inlier_matches, num_inliers, avg_residual



house_image1 = Image.open('data/library1.jpg')
house_image2 = Image.open('data/library2.jpg')

house_F, house_matches = fit_fundamental_without_gt(np.array(house_image1), np.array(house_image2))
visualize_fundamental(house_matches, house_F, house_image1, house_image2)
