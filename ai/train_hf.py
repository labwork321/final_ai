import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
from torchvision import transforms
import timm
import os
import sys
from tqdm import tqdm
from PIL import Image

# Ensure ai directory is in path for relative imports if needed
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

def train_advanced_model(model_name="efficientnet_b7", epochs=5, batch_size=8, lr=1e-4):
    """
    Train an advanced SOTA model using the Hugging Face dataset.
    Dataset: Hemg/AI-Generated-vs-Real-Images-Datasets
    """
    print(f"--- Starting Advanced Training: {model_name} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Set image size based on model
    if "b7" in model_name:
        img_size = 600
    elif "swin" in model_name:
        img_size = 224
    else:
        img_size = 224

    # 1. Load Dataset
    print("Loading dataset from Hugging Face...")
    # Hemg/AI-Generated-vs-Real-Images-Datasets
    # Using streaming=False for faster random access during training if RAM allows, 
    # but streaming=True is safer for large datasets. 
    # This dataset is ~1GB, so non-streaming is fine for most systems.
    dataset = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets")
    
    # 2. Preprocessing
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    def transform_fn(examples):
        # Convert grayscale to RGB if any exist
        # Only return the keys we need (pixel_values and label) to avoid collation errors with raw PIL images
        return {
            "pixel_values": [transform(image.convert("RGB")) for image in examples["image"]],
            "label": examples["label"]
        }

    # Apply transformations
    dataset.set_transform(transform_fn)

    # 3. DataLoaders
    # Robust Split Detection
    available_splits = list(dataset.keys())
    print(f"Detected splits: {available_splits}")
    
    if "test" in dataset:
        test_key = "test"
    elif "validation" in dataset:
        test_key = "validation"
    else:
        # If only train exists, create a split
        print("No validation/test split found. Creating a 10% split from training data...")
        split_ds = dataset["train"].train_test_split(test_size=0.1, seed=42)
        dataset = split_ds
        test_key = "test"

    train_loader = DataLoader(dataset["train"], batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(dataset[test_key], batch_size=batch_size, shuffle=False)

    # 4. Model Initialization
    print(f"Initializing {model_name}...")
    # Create model with binary classification head (1 output)
    model = timm.create_model(model_name, pretrained=True, num_classes=1).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler() # For mixed precision

    # 5. Training Loop
    weights_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
    os.makedirs(weights_dir, exist_ok=True)
    
    # Filenames must match config.yaml precisely
    name_map = {
        "efficientnetv2_rw_s": "effv2_s_deepfake.pth",
        "swin_tiny_patch4_window7_224": "swin_tiny_deepfake.pth",
        "xception": "xception_deepfake.pth",
        "coatnet_0_rw_224": "coatnet_deepfake.pth",
        "mobilenetv3_large_100": "mobilenet_deepfake.pth",
        "resnet50": "resnet50_deepfake.pth",
        "efficientnet_b3": "effnet_b3_deepfake.pth",
        "vit_base_patch16_224": "vit_base_deepfake.pth",
        "efficientnet_b7": "effnet_b7_deepfake.pth"
    }
    
    model_save_name = name_map.get(model_name, f"{model_name}_deepfake.pth")
    save_path = os.path.join(weights_dir, model_save_name)

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in loop:
            images = batch["pixel_values"].to(device)
            labels = batch["label"].to(device).float().unsqueeze(1)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            preds = (torch.sigmoid(outputs) > 0.5).float()
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            
            loop.set_postfix(loss=loss.item(), acc=100. * correct / total)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["pixel_values"].to(device)
                labels = batch["label"].to(device).float().unsqueeze(1)
                outputs = model(images)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        print(f"Epoch {epoch+1} Validation Accuracy: {val_acc:.2f}%")
        
        # Save best model
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

if __name__ == "__main__":
    # --- Multi-Model Training Orchestrator ---
    # We loop through several SOTA architectures to build a robust ensemble
    models_to_train = [
        "efficientnetv2_rw_s",
        "swin_tiny_patch4_window7_224",
        "xception",
        "coatnet_0_rw_224",
        "mobilenetv3_large_100",
        "resnet50",
        "efficientnet_b3",
        "vit_base_patch16_224"
    ]
    
    for m in models_to_train:
        # Balanced batch sizes for accuracy vs stability
        bs = 8 
        
        try:
            train_advanced_model(model_name=m, epochs=3, batch_size=bs)
        except Exception as e:
            print(f"Skipping {m} due to error: {e}")
            continue
