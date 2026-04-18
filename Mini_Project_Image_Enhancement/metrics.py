import cv2
import numpy as np

def contrast_metric(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    p95 = np.percentile(gray, 95)
    p5 = np.percentile(gray, 5)
    return p95 - p5

def exposure_metric(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def noise_metric(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median = cv2.medianBlur(gray, 3)
    diff = gray - median
    return np.var(diff)

def sharpness_metric(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return laplacian.var()