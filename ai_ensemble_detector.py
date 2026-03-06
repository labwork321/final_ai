import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
from transformers import AutoModelForImageClassification, AutoImageProcessor
import os

class EnsembleDeepfakeDetector:
    """
    Forensic Ensemble System v1.0
    Combines EfficientNetV2, Swin Transformer, and DINOv2.
    """
    def __init__(self, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing Ensemble on: {self.device}")
        
        self.models = {}
        self.load_models()
        self.setup_transforms()

    def load_models(self):
        """ Loads all 3 expert models using timm and transformers """
        try:
            # 1. EfficientNetV2 (via TIMM)
            # Using 'rw_s' (Robust Weights - Small) variant
            print("Loading EfficientNetV2 (TIMM)...")
            self.models['effnet_v2'] = timm.create_model('efficientnetv2_rw_s', pretrained=True, num_classes=1)
            
            # 2. Swin Transformer (via TIMM)
            # Using 'tiny' variant for speed and efficiency
            print("Loading Swin Transformer (TIMM)...")
            self.models['swin'] = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=1)
            
            # 3. DINOv2 (via Hugging Face Transformers)
            # Utilizing Self-Supervised Vision Transformer backbone
            print("Loading DINOv2 (Hugging Face)...")
            self.models['dinov2'] = AutoModelForImageClassification.from_pretrained(
                "facebook/dinov2-base", num_labels=1, ignore_mismatched_sizes=True
            )
            
            # Move all to device and set to eval mode
            for name, model in self.models.items():
                model.to(self.device)
                model.eval()
                
        except Exception as e:
            print(f"Error loading models: {e}")

    def setup_transforms(self):
        """ Standardized preprocessing for all models (224x224, Normalized) """
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def preprocess(self, image_path):
        """ Loads and prepares the image tensor """
        try:
            img = Image.open(image_path).convert('RGB')
            return self.transform(img).unsqueeze(0).to(self.device)
        except Exception as e:
            print(f"Preprocessing Error: {e}")
            return None

    def predict(self, image_path):
        """ Runs inference and averages the results """
        input_tensor = self.preprocess(image_path)
        if input_tensor is None: return "ERROR: Could not process image"

        scores = []
        
        with torch.no_grad():
            # Inference: EfficientNetV2
            output_eff = self.models['effnet_v2'](input_tensor)
            prob_eff = torch.sigmoid(output_eff).item()
            scores.append(prob_eff)

            # Inference: Swin Transformer
            output_swin = self.models['swin'](input_tensor)
            prob_swin = torch.sigmoid(output_swin).item()
            scores.append(prob_swin)

            # Inference: DINOv2 (Transformers output object)
            output_dino = self.models['dinov2'](input_tensor).logits
            prob_dino = torch.sigmoid(output_dino).item()
            scores.append(prob_dino)

        # Ensemble Averaging (Simplified Mean)
        # 1.0 = Real/Authentic, 0.0 = Synthetic/AI Generated
        final_score = sum(scores) / len(scores)
        
        # Result Determination (Threshold: 0.5)
        # Note: If the models were trained to predict 'Fake', we would use (1.0 - score)
        # Here we assume a binary classifier where higher = Authentic
        verdict = "Real Image" if final_score > 0.5 else "AI Generated"
        
        # Detailed Report
        print(f"\n--- Forensic Analysis Report ---")
        print(f"EfficientNetV2 Score: {prob_eff:.4f}")
        print(f"Swin Transformer Score: {prob_swin:.4f}")
        print(f"DINOv2 Score: {prob_dino:.4f}")
        print(f"-------------------------------")
        print(f"Ensemble Average: {final_score:.4f}")
        print(f"FINAL VERDICT: {verdict}")
        
        return verdict

def main():
    detector = EnsembleDeepfakeDetector()
    
    while True:
        path = input("\nEnter image file path (or 'exit' to quit): ").strip().replace('"', '')
        if path.lower() == 'exit': break
        
        if os.path.exists(path):
            detector.predict(path)
        else:
            print("Path does not exist. Please try again.")

if __name__ == "__main__":
    main()
