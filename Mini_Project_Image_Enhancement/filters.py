import cv2
import numpy as np

def contrast_stretch(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    min_val = np.min(gray)
    max_val = np.max(gray)

    stretched = (gray - min_val) * (255 / (max_val - min_val + 1e-5))
    return cv2.cvtColor(stretched.astype(np.uint8), cv2.COLOR_GRAY2BGR)

def histogram_equalization(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

def denoise(image):
    # Better than median filter
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

def gaussian_smooth(image):
    return cv2.GaussianBlur(image, (5, 5), 0)

def sharpen(image):
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)