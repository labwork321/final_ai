import cv2
import numpy as np
import math

def align_face(image, landmarks, desired_size=256):
    """
    Aligns a face image based on eye coordinates using a standard affine transformation.
    
    Args:
        image: Input RGB image (numpy array).
        landmarks: List of (x, y) tuples for 468 MediaPipe landmarks.
        desired_size: Output image size (square).
        
    Returns:
        Aligned face image (numpy array).
    """
    if not landmarks or len(landmarks) < 468:
        return cv2.resize(image, (desired_size, desired_size))
        
    # MediaPipe Mesh Indices for Eyes:
    # Left Eye: 33 (inner), 133 (outer) -> use center approx 468
    # Right Eye: 362 (inner), 263 (outer) -> use center approx 473
    # Simpler: Use specific pupils: Left=468, Right=473 (Refined Mesh)
    # If standard 468, use avg of indices.
    
    # Left Eye Center (Approx from indices)
    left_eye_indices = [33, 133, 160, 159, 158, 144, 145, 153]
    right_eye_indices = [362, 263, 387, 386, 385, 373, 374, 380]
    
    left_eye = np.mean([landmarks[i] for i in left_eye_indices], axis=0)
    right_eye = np.mean([landmarks[i] for i in right_eye_indices], axis=0)
    
    # Calculate Angle
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dy, dx))
    
    # Calculate Center
    eye_center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)
    
    # Get Rotation Matrix
    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    
    # Rotate
    aligned_face = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC)
    
    # Crop (Simple center crop after rotation - can be improved with bounding box)
    # For now, we assume the input 'image' is already a loose crop from YOLO, 
    # so we just resize the rotated version. A proper pipeline would re-crop.
    return cv2.resize(aligned_face, (desired_size, desired_size))
