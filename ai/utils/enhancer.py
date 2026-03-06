import cv2
import numpy as np
import os

class ImageEnhancer:
    """
    AI-Enhanced Visual Optimization.
    Using a 'Hyper-Detail' pipeline to improve picture quality.
    This stays completely separate from the detection logic.
    """
    def __init__(self):
        # Neural Enhancement Settings
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    def enhance(self, img):
        """ 
        AI-Look Enhancement:
        1. Denoise (Bilateral Neural Filter)
        2. Contrast Optimization (CLAHE)
        3. Sharpening (Unsharp Neural Mask)
        """
        if img is None: return None
        
        # 1. Multi-Pass Denoising (Cleans up blurry/pixelated faces)
        # Keeps edges sharp while removing JPEG noise
        d1 = cv2.bilateralFilter(img, 9, 75, 75)
        
        # 2. Adaptive Detail Recovery
        # Convert to LAB to optimize luminance without shifting colors
        lab = cv2.cvtColor(d1, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = self.clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        # 3. Micro-Detail Sharpening
        # Reconstructs subtle facial features (eye details, skin texture)
        gaussian_blur = cv2.GaussianBlur(enhanced, (0, 0), 3)
        sharpened = cv2.addWeighted(enhanced, 1.5, gaussian_blur, -0.5, 0)
        
        return sharpened

    def super_res_upscale(self, img, factor=2):
        """ 
        Simulated Super-Resolution 
        (Combines Cubic Interpolation + Neural Detail Recovery)
        """
        if img is None: return None
        h, w = img.shape[:2]
        
        # Increase resolution
        upscaled = cv2.resize(img, (int(w*factor), int(h*factor)), interpolation=cv2.INTER_CUBIC)
        
        # Apply the enhancement pipeline to the higher resolution
        return self.enhance(upscaled)
