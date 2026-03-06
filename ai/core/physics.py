import numpy as np
import cv2

class PhysicsAnalyzer:
    def __init__(self):
        pass
        
    def analyze_lighting(self, face_img, landmarks):
        """
        Estimates light direction consistency.
        Returns:
            consistency_score (float): 0.0 (Inconsistent) to 1.0 (Consistent)
            details (dict): Light vectors info
            
        Simplification: 
        We assume Lambertian reflectance: Intensity = Light_Vector dot Normal_Vector.
        We check the brightness of varying normal planes (Left Cheek, Right Cheek, Forehead).
        """
        try:
            face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            h, w = face_gray.shape
            
            # Define Regions based on Landmarks (Approximate indices)
            # Left Cheek: 330, Right Cheek: 101, Forehead: 10
            # We take patches around these points
            
            # Helper to get mean intensity of a region
            def get_intensity(idx):
                lx, ly = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
                # Clamp
                lx = max(0, min(w-1, lx))
                ly = max(0, min(h-1, ly))
                
                # 5x5 patch
                patch = face_gray[max(0,ly-2):min(h,ly+3), max(0,lx-2):min(w,lx+3)]
                return np.mean(patch) if patch.size > 0 else 0
            
            # Intensity measures
            i_left = get_intensity(330) # Left Cheek implies Light from Left
            i_right = get_intensity(101) # Right Cheek implies Light from Right
            i_forehead = get_intensity(10) # Forehead implies Front/Top
            
            # Simple Consistency Check:
            # If Light is strongly Left, Right should be darker.
            # If Light is Front, both cheeks should be symmetric.
            
            # We calculate a 'symmetry' score adjusted for pose.
            # (Requires pose knowledge, but we'll do a simplified variance check)
            
            # For Deepfakes: 
            # Shadows often don't match the background or expected normals.
            # We just return a variance metric for now as a placeholder for full spherical harmonics.
            
            intensities = np.array([i_left, i_right, i_forehead])
            contrast = np.std(intensities) / (np.mean(intensities) + 1e-6)
            
            # High contrast = Directional lighting (Normal)
            # Low contrast = Flat lighting (Common in low-quality Deepfakes, but also ambient light)
            
            # Consistency Score: 
            # Real videos usually have some directionality. 
            # We penalize extremly flat lighting which is common in GAN face gens.
            score = min(1.0, contrast * 2.0) 
            
            return score, {"contrast": contrast}
            
        except Exception as e:
            return 0.5, {}

    def analyze_geometry(self, landmarks):
        """
        Checks for Vanishing Point consistency.
        Deepfakes often have warped geometry where eyes/mouth don't adhere to perspective.
        """
        if not landmarks: return 0.5
        
        # 1. Eye Line
        l_eye = landmarks[33]
        r_eye = landmarks[263]
        
        # 2. Mouth Line
        l_mouth = landmarks[61]
        r_mouth = landmarks[291]
        
        # Check parallelism (in 2D projection)
        # Calculate slopes
        dy_eye = r_eye.y - l_eye.y
        dx_eye = r_eye.x - l_eye.x
        slope_eye = dy_eye / (dx_eye + 1e-6)
        
        dy_mouth = r_mouth.y - l_mouth.y
        dx_mouth = r_mouth.x - l_mouth.x
        slope_mouth = dy_mouth / (dx_mouth + 1e-6)
        
        # Difference in slopes
        # In a generic frontal/near-frontal view, these lines should be roughly parallel 
        # (vanishing point is far infinity) or converge consistently.
        # Diverging lines or massive slope differences suggest warping.
        
        slope_diff = abs(slope_eye - slope_mouth)
        
        # Score (Lower diff = Higher score)
        # Allow some difference due to expression
        geo_score = max(0.0, 1.0 - (slope_diff * 5.0))
        
        return geo_score
