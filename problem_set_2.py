# has been transfered to homework2.py

import numpy as np

# 1. Harris Corner Detector

def pad_convolve_2d(input, kernel):
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError('Kernel size must be odd.')
    padded_img = np.pad(input, pad_width=((kernel.shape[0]//2, kernel.shape[0]//2), (kernel.shape[1]//2, kernel.shape[1]//2)), mode='constant', constant_values=0)
    return np.convolve_2d(padded_img, kernel)
    
def gradient_x(img):
#    Input :
#    img (np.array (W,H))
#    Output:
    # grad_x(np.array(W,H))
    
    kernel = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])
    
    return pad_convolve_2d(img, kernel)

def gradient_y(img):
#    Input :
#    img (np.array (W,H))
#    Output:
    # grad_y(np.array(W,H))
    
    kernel = np.array([[-1, -2, -1],
                        [0, 0, 0],
                        [1, 2, 1]])
    
    return pad_convolve_2d(img, kernel)

def gaussian_window (size, sigma = -1):
    size = size // 2 * 2 + 1 # odd
    if size <= 1:
        size = 3
    kernel = np.zeros((size, size))
    if sigma <= 1e-6:
        sigma = (size - 1) / 6.0
    for i in range(size):
        for j in range(size):
            kernel[i, j] = np.exp(-(i ** 2 + j ** 2) / (2 * sigma ** 2))
    return kernel

def harris_response(img, k, win_s):
#  Input :
#  img (np.array (W,H))
#  k ( float ): Harris corner constant
#  win s(int ): Size of the sliding window
#  Output:
#  R (np.array (W,H)): Harris response of each pixel
    Ix = gradient_x(img)
    Iy = gradient_y(img)
    # gaussian kernel
    window = gaussian_window(win_s)
    Ixx = pad_convolve_2d(Ix ** 2, window)
    Iyy = pad_convolve_2d(Iy ** 2, window)
    Ixy = pad_convolve_2d(Ix * Iy, window)

    det = Ixx * Iyy - Ixy ** 2
    trace = Ixx + Iyy
    R = det - k * trace ** 2
    return R

def corner_selection(R, th, min_dist):
#  Input :
#  R (np.array (W,H)) Pixel−wise Harris response
#  th (float ) Threshold of R for selecting corners
#  min dist (int) Minimum distance of two nearby corners
#  Output:
#  pixels ( list :N) A list of tuples containing pixels
#  selected as corners . e.g. , pixels = [(5 ,8) , (3 ,9)]
#  means two pixels at (5,8) and (3,9)
    pixels = np.where(R > th)
    pixels = list(zip(pixels[0], pixels[1]))
    pixels = sorted(pixels, key=lambda x: R[x[0]][x[1]])
    pixel_list = []
    dist = lambda x1, x2 : np.sqrt((x1[1] - x2[1]) ** 2 + (x1[0] - x2[0]) ** 2) > min_dist
    for i in range(len(pixels)):
        ok = True
        for j in pixel_list:
            if not dist(pixels[i])(j):
                ok=False
                break
        if ok :
            pixel_list.append(pixels[i])
    return pixel_list

# 2. Implement Gradient Histogram 

def calc_theta (x,y):
    theta = 0
    if (abs(x) < 1e-6 * abs(y)):
        theta = np.pi / 2 * np.sgn(y)
    else:
        theta = np.arctan(y/x)
    if (x < 0):
        theta += np.pi
    if theta < 0:
        return theta + np.pi
    return theta

def histogram_of_gradients(img, pix):
    Ix = gradient_x(img)
    Iy = gradient_y(img)
    # sort gradient into 16 directions
    gradient_sort = lambda x, y :  calc_theta(Ix[x][y], Iy[x][y]) / np.pi * 8
    # pixel_list = corner_selection(harris_response(img, 0.04, 7), 0.01, 10)
    vec_feature = []
    window_shape = 5
    # for pixel in pixel_list:
    for pixel in pix:
        feature = np.zeros(16)
        for i in range(max(pixel[0]-window_shape, 0), min(pixel[0]+window_shape + 1, np.shape(img)[0])):
            for j in range(max(pixel[1]-window_shape, 0), min(pixel[1]+window_shape + 1, np.shape(img)[1])):
                feature[int(gradient_sort(i, j))] += 1
        vec_feature.append(feature)
    
    return np.array(vec_feature)

