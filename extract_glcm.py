import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_glcm_features(img):
    # img sudah grayscale 64x64

    glcm = graycomatrix(
        img,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        symmetric=True,
        normed=True
    )

    feats = []

    for prop in ["contrast", "correlation", "energy", "homogeneity"]:
        vals = graycoprops(glcm, prop)
        feats.extend(vals.flatten())   # 4 sudut → 4 nilai

    return np.array(feats)   # total = 16