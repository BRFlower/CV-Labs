import numpy as np
if __name__ == "__main__":
    def calc_theta (x,y):
        theta = 0
        if (abs(x) <= 1e-6 * abs(y)):
            theta = np.pi / 2 * np.sign(y)
        else:
            theta = np.arctan(y/x)
        if (x < 0):
            theta = theta + np.pi
        if theta < 0:
            theta += 2 * np.pi
        if theta > 2 * np.pi:
            theta -= 2 * np.pi
        return theta
    def gradient_sort(x, y):
        num = calc_theta(x,y) / np.pi * 8
        num = int(np.round(num)) 
        # if (num > 16 or num < 0):
        #     print("num out of range")
        if num == 16:
            num = 0
        return num
    
    angle = np.arange(0, 32) / 32 * 2 * np.pi
    
    test_points = list(zip(np.cos(angle), np.sin(angle)))
    for i, (x, y) in enumerate(test_points):
        direction = gradient_sort(x, y)
        angle_deg = np.arctan2(y, x) * 180 / np.pi
        if angle_deg < 0:
            angle_deg += 360
        print(f"点 {i}: ({x:.2f}, {y:.2f}), 角度: {angle_deg:.1f}°, 方向: {direction}")