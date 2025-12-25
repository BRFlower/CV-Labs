import sys
print("Python executable:", sys.executable)
print("Python version:", sys.version)

try:
    import cv2
    print("OpenCV imported successfully!")
    print("OpenCV version:", cv2.__version__)
except ImportError as e:
    print("OpenCV import failed:", e)
    print("Please install opencv-python")

try:
    import numpy as np
    print("NumPy imported successfully!")
    print("NumPy version:", np.__version__)
except ImportError as e:
    print("NumPy import failed:", e)

try:
    from scipy import ndimage
    print("SciPy imported successfully!")
except ImportError as e:
    print("SciPy import failed:", e)