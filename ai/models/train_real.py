import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from .mesonet import Meso4
from tqdm import tqdm


def train_mesonet(data_dir="datasets", epochs=10, batch_size=32):
    """
    Train MesoNet on a dataset.
    Structure:
    datasets/
        train/
            real/
            fake/
        val/
            real/
            fake/
    """
    print("Initializing Veritas Training Pipeline (MesoNet)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Transforms
    tfs = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    # Load Data
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    
    if not os.path.exists(train_dir):
        print(f"ERROR: Dataset not found at {train_dir}")
        print("Please structure your data as:")
        print("datasets/train/real, datasets/train/fake")
        return

    train_data = datasets.ImageFolder(train_dir, transform=tfs)
    
    val_loader = None
    if os.path.exists(val_dir) and len(os.listdir(val_dir)) > 0:
        try:
            val_data = datasets.ImageFolder(val_dir, transform=tfs)
            if len(val_data) > 0:
                val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
                print(f"Validation set loaded: {len(val_data)} images.")
        except:
            print("Warning: Validation set issues. Skipping validation.")
    
    if val_loader is None:
        print("No validation set found. Training on Train Set only.")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
    # Model
    model = Meso4().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.999), eps=1e-8)
    criterion = nn.BCELoss()
    
    print(f"Starting Training for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # TQDM Progress Bar
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)
        
        for inputs, labels in loop:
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
            
            # Update progress bar
            loop.set_postfix(loss=loss.item(), acc=100 * correct / (total + 1e-6))
            
        train_acc = 100 * correct / (total + 1e-6)
        # print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(train_loader):.4f} | Acc: {train_acc:.2f}%") # Handled by tqdm

        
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
            print(f"Validation Acc: {val_acc:.2f}%")
        
    # Save Checkpoint
    torch.save(model.state_dict(), "mesonet_v2.pth")
    print("Model saved to mesonet_v2.pth")

if __name__ == "__main__":
    train_mesonet()
