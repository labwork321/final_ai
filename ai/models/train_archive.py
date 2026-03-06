import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms
import os
import sys

# Ensure ai directory is in path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from models.mesonet import Meso4
except ModuleNotFoundError:
    from mesonet import Meso4
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

def train_mesonet_on_archive(archive_path, epochs=10, batch_size=32):
    """
    Train MesoNet on the multi-folder archive dataset.
    Archive path typically: C:/Users/G Jithin Sai/Downloads/archive
    """
    print(f"Initializing Multi-Dataset Training Pipeline (MesoNet) from {archive_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Transforms
    tfs = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    train_datasets = []
    val_datasets = []

    # Gather data from datasets 1 to 4
    for i in range(1, 5):
        ds_name = f"Data Set {i}"
        # Some folders have nested 'Data Set 1/Data Set 1' structure
        nested_path = os.path.join(archive_path, ds_name, ds_name)
        if not os.path.exists(nested_path):
            # Fallback in case there is no double nesting
            nested_path = os.path.join(archive_path, ds_name)
            if not os.path.exists(nested_path):
                print(f"Warning: Could not find {nested_path}, skipping.")
                continue

        train_dir = os.path.join(nested_path, "train")
        val_dir = os.path.join(nested_path, "validation")

        if os.path.exists(train_dir):
            try:
                ds = datasets.ImageFolder(train_dir, transform=tfs)
                train_datasets.append(ds)
                print(f"Loaded {len(ds)} training images from {ds_name}")
            except Exception as e:
                print(f"Failed to load train from {ds_name}: {e}")

        if os.path.exists(val_dir):
            try:
                ds = datasets.ImageFolder(val_dir, transform=tfs)
                val_datasets.append(ds)
                print(f"Loaded {len(ds)} validation images from {ds_name}")
            except Exception as e:
                print(f"Failed to load validation from {ds_name}: {e}")

    if len(train_datasets) == 0:
        print("ERROR: No training data found across all datasets!")
        return

    # Concatenate all loaded datasets
    combined_train = ConcatDataset(train_datasets)
    print(f"Total training images: {len(combined_train)}")
    train_loader = DataLoader(combined_train, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True if torch.cuda.is_available() else False)

    val_loader = None
    if len(val_datasets) > 0:
        combined_val = ConcatDataset(val_datasets)
        print(f"Total validation images: {len(combined_val)}")
        val_loader = DataLoader(combined_val, batch_size=batch_size, shuffle=False, num_workers=4)
    else:
        print("No validation sets were found.")

    # Model Initialization
    model = Meso4().to(device)
    
    # Check if a pre-trained model exists in our folder to fine-tune it
    model_save_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mesonet_v2.pth")
    if os.path.exists(model_save_path):
        print(f"Loading existing weights from {model_save_path} to fine-tune...")
        try:
            model.load_state_dict(torch.load(model_save_path, map_location=device))
        except Exception as e:
            print(f"Could not load weights: {e}, training from scratch.")

    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.999), eps=1e-8)
    criterion = nn.BCELoss()
    
    print(f"Starting Training for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        if HAS_TQDM:
            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)
            iterable = loop
        else:
            print(f"Epoch {epoch+1}/{epochs} starting...")
            iterable = train_loader
        
        for i, (inputs, labels) in enumerate(iterable):
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if HAS_TQDM:
                loop.set_postfix(loss=loss.item(), acc=100 * correct / (total + 1e-6))
            elif i % 50 == 0 and i > 0:
                print(f"  Batch {i}/{len(train_loader)} - Loss: {running_loss/(i+1):.4f} - Acc: {100 * correct / total:.2f}%")
                
        train_acc = 100 * correct / (total + 1e-6)
        if not HAS_TQDM:
            print(f"Epoch {epoch+1}/{epochs} Complete | Train Loss: {running_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")
        
        # Validation
        if val_loader:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
                    outputs = model(inputs)
                    predicted = (outputs > 0.5).float()
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            val_acc = 100 * val_correct / (val_total + 1e-6)
            print(f"--- Validation Acc: {val_acc:.2f}% ---")
        
        # Checkpoint every epoch
        torch.save(model.state_dict(), model_save_path)
        print(f"Checkpoint saved to {model_save_path}")

    print("Training Complete!")

if __name__ == "__main__":
    archive_dir = r"C:\Users\G Jithin Sai\Downloads\archive"
    train_mesonet_on_archive(archive_path=archive_dir, epochs=5, batch_size=32)
