import numpy
from PIL import Image
def cross_correlation_2d(input, kernel):
    x = input.shape[0]
    y = input.shape[1]
    ker_x = kernel.shape[0]
    ker_y = kernel.shape[1]
    pad_x = (ker_x - 1) // 2
    pad_y = (ker_y - 1) // 2
    input_pad = numpy.pad(input, ((pad_x, ker_x - pad_x - 1), (pad_y, ker_y - pad_y - 1)), mode='constant', constant_values=0) # from AI
    output = numpy.zeros((x,y))
    for i in range(x):
        for j in range(y):
            todo = input_pad[i:i+ker_x, j:j+ker_y]
            output[i][j] = numpy.sum(todo * kernel)
    return output

def convolve_2d(input, kernel):
    ker_x = kernel.shape[0]
    ker_y = kernel.shape[1]
    new_kernel = numpy.flip(numpy.flip(kernel, axis=0), axis=1)
    return cross_correlation_2d(input, new_kernel)

def gaussian_blur_kernel_2d(size, sigma):
    kernel = numpy.zeros((size, size))
    center = size // 2
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i][j] = 1 / (2 * numpy.pi * (sigma ** 2)) * numpy.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    # 归一化
    kernel = kernel / numpy.sum(kernel)
    return kernel

def low_pass(input, size=5, sigma=1.0):
    if len(input.shape) == 3:  # RGB图像
        return numpy.stack([cross_correlation_2d(input[:, :, c], gaussian_blur_kernel_2d(size, sigma)) 
                           for c in range(input.shape[2])], axis=2)
    else:  # 灰度图像
        return cross_correlation_2d(input, gaussian_blur_kernel_2d(size, sigma))

def image_subsampling(input):
    return input[::2, ::2]


def gaussian_pyramid(input, levels=4, sigma=1.0):
    pyramid = [input]
    current = input
    
    for i in range(levels-1):
        
        blurred = low_pass(current, size=5, sigma = 1.0)
        
        subsampled = image_subsampling(blurred)
        pyramid.append(subsampled)
        current = subsampled
    
    return pyramid


if __name__ == "__main__":
    input = numpy.array(Image.open("Lena.png"))
    gaussian_pyr = gaussian_pyramid(input, levels=4, sigma=1.0)
    
    for i in range(len(gaussian_pyr)):
        img = gaussian_pyr[i].astype(numpy.uint8)
        Image.fromarray(img).save(f"Lena_gaussian_pyramid_{i}.png")
