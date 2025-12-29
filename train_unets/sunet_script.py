import sys
sys.path.append("/scratch/htc/snankani/Benchmarking_Unets")

import numpy as np 
import pandas as pd
import os
import torch.optim as optim
import glob
import torch
from PIL import Image
import random
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
import torch.nn as nn
from torch.nn.modules.linear import Identity
from collections import Counter
import matplotlib.pyplot as plt
from unet.unet import *
import importlib
from tqdm import tqdm
import math
from pathlib import Path


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class image_preprocess(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None, target_size=(256, 256), is_validation=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.target_size = target_size
        self.is_validation = is_validation

        # Filter out non-image files
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]


    def _load_item(self, idx):
        """Helper method to load an item without applying transforms."""
        img_name = self.img_names[idx]
        img_base = os.path.splitext(img_name)[0]  
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        image = image.resize(self.target_size, Image.Resampling.NEAREST)

        # Handle Mask Loading
        if self.is_validation:
            mask_paths = glob.glob(os.path.join(self.mask_dir, f"{img_base}_*.png"))
        else:
            # Training: Only one mask per image
            mask_paths = [os.path.join(self.mask_dir, f"{img_base}_segmentation.png")]

        masks = []
        for mask_path in mask_paths:
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert("L")
                mask = mask.resize(self.target_size, Image.Resampling.NEAREST)
                masks.append((np.array(mask) > 0).astype(np.uint8))   # Values 0 or 1 normalize
        # Handle missing masks
        if len(masks) == 0:
            mask = np.zeros(self.target_size, dtype=np.float32)  
        elif len(masks) == 1:
            mask = masks[0]
        else:
            mask = np.maximum.reduce(masks)  

        return image, mask

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        image, mask = self._load_item(idx)
        
        image_np = np.array(image)
        mask_np = np.array(mask)
    
        if self.transform:
            augmented = self.transform(image=image_np, mask=mask_np)
            image = augmented['image']
            mask = augmented['mask'].long()   
            
        return image, mask.unsqueeze(0), self.img_names[idx]   # Return as [1, H, W] to match batch shape

########### DATA AUGMENTATION ###########

train_transform = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.5),
    A.Perspective(distortion_scale=0.2, p=0.5),
    A.OneOf([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
    ], p=0.5),
    A.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
    ToTensorV2(transpose_mask=True),
], additional_targets={'mask': 'mask'})


val_transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
    ToTensorV2(),
], additional_targets={'mask': 'mask'})


########### DATALOADER ###########
set_seed(42)
data = image_preprocess(
    img_dir="/scratch/htc/snankani/Chimeric-UNet---Half-invertible-UNet-in-Pytorch/Data/train_input",   
    mask_dir="/scratch/htc/snankani/Chimeric-UNet---Half-invertible-UNet-in-Pytorch/Data/train_masks",   
    transform=train_transform,              
    target_size=(256, 256),
    is_validation=False
)

val_size = int(0.1 * len(data))  # 10% for validation
train_size = len(data) - val_size

# Random split
train_data, val_data = random_split(data, [train_size, val_size])

train_data.dataset.transform = train_transform
val_data.dataset.transform = val_transform

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16, shuffle=False)  

########### PLOT IMAGES AND MASKS ###########

def show_images_masks(images, masks,names, title="Batch"):
    fig, axes = plt.subplots(2, min(5, len(images)), figsize=(12, 6))

    for i in range(min(5, len(images))):  # Show first 5 images in batch
        # Display Image
        axes[0, i].imshow(images[i].permute(1, 2, 0))  # Convert (C, H, W) -> (H, W, C)
        axes[0, i].set_title(f"{title} Image {i+1}")
        axes[0, i].axis("off")

        # Display Mask
        axes[1, i].imshow(masks[i].squeeze(), cmap="gray")  # Remove channel dim for grayscale
        axes[1, i].set_title(f"{title} Mask {i+1}")
        axes[1, i].axis("off")

    plt.show()

train_images, train_masks, train_names = next(iter(train_loader))
show_images_masks(train_images, train_masks, train_names, title="Training")

val_images, val_masks, val_names = next(iter(val_loader))
show_images_masks(val_images, val_masks, val_names, title="Validation")

########### CUDA DEFINE ###########

#torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

########### Initialize the model, optimizer, and criterion ###########
config = UNetConfig.non_invertible([3,3,3])
model = UNet(config, out_classes=2, in_channels=3, dwt = True, use_classic_forward = True).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

########### TRAINING LOOP ###########
patience   = 10         
min_delta  = 1e-4       
ckpt_dir   = Path("checkpoints")
ckpt_dir.mkdir(exist_ok=True)
best_val_loss     = math.inf
epochs_no_improve = 0
best_epoch        = -1

train_losses = []
val_losses   = []
num_epochs = 100

for epoch in range(num_epochs):
    model.train()
    running_train_loss = 0.0

    for images, masks, names in train_loader:
        images = images.to(device)

        mask_tensor = masks.long()
        inverse_mask = 1.0 - mask_tensor
        two_channel_mask = torch.cat([mask_tensor, inverse_mask], dim=1).to(device)

        optimizer.zero_grad()
        outputs = model(images)                        # [B, 2, H, W]
        loss = criterion(outputs, two_channel_mask)    # training loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_train_loss += loss.item()

    avg_train_loss = running_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # ========= VALIDATION =========
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for images, original_mask, names in val_loader:
            images = images.to(device)

            mask_tensor_val = original_mask.long()
            inverse_mask_val = 1.0 - mask_tensor_val
            two_channel_mask_val = torch.cat([mask_tensor_val, inverse_mask_val], dim=1).to(device)

            targets_for_loss = torch.argmax(two_channel_mask_val, dim=1).long()
            outputs = model(images)
            val_loss = criterion(outputs, targets_for_loss)
            running_val_loss += val_loss.item()

    avg_val_loss = running_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    # ========= EARLY‑STOPPING =========
    improved = best_val_loss - avg_val_loss > min_delta
    if improved:
        best_val_loss = avg_val_loss
        best_epoch = epoch
        epochs_no_improve = 0
        torch.save(model.state_dict(), ckpt_dir / "best_weights_standard.pt")
    else:
        epochs_no_improve += 1

    # ---- progress message ----
    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} | "
          f"{'↑' if improved else f'no improv. ({epochs_no_improve}/{patience})'}")

    # ---- stop if patience exhausted ----
    if epochs_no_improve >= patience:
        print(f"\nEarly stopping at epoch {epoch+1}. "
              f"Best epoch was {best_epoch+1} (val loss={best_val_loss:.4f}).")
        model.load_state_dict(torch.load(ckpt_dir / "best_weights_standard.pt"))
        break


########### PLOT LOSSES ###########

epochs_run = np.arange(1, len(train_losses) + 1)   
early_stop_epoch = len(train_losses)               

plt.figure(figsize=(10, 6))
plt.plot(epochs_run, train_losses, label='Training Loss')
plt.plot(epochs_run, val_losses,   label='Validation Loss')
plt.axvline(early_stop_epoch, ls=':', lw=1, label=f'Stopped ({early_stop_epoch})')

plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('UNet Training & Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('SUnet_loss_depth.png')

########### TEST OUTPUT ###########

test_output = model(images).detach().cpu()
predicted_mask = torch.argmax(test_output, dim=1)  # predicted mask, shape [B, H, W]
pred_inverted = 1 - predicted_mask

plt.imshow(test_output[2].numpy()[0])
plt.title("Test Output Standard Unet")
plt.axis('off')
#plt.savefig('S_unet_output_dyn_100.png')

plt.imshow(two_channel_mask.detach().cpu().numpy()[2][0])
plt.title("Two-Channel Mask Standard Unet")
plt.axis('off')
#plt.savefig('S_unet_mask_dyn_100.png')

########### MODEL EVALUATION IOU ###########

model.eval().cuda()
images, masks, names = next(iter(val_loader))
images = images.to(device)

@torch.no_grad()
def evaluate_iou(model, loader, device="cuda"):
    model.to(device).eval()
    iou_sum, n_img = 0.0, 0

    for x, y, _ in tqdm(loader):        # ← grab the third item and ignore it
        x, y = x.to(device), y.to(device)

        logits = model(x)
        preds  = 1-(torch.argmax(logits, dim=1, keepdim=True).float()) # [B,1,H,W]
        inter  = (preds * y).sum((2, 3))
        union  = preds.sum((2, 3)) + y.sum((2, 3)) - inter
        iou    = (inter + 1e-7) / (union + 1e-7)

        iou_sum += iou.sum().item()
        n_img   += x.size(0)

    return iou_sum / n_img

mean_iou = evaluate_iou(model, val_loader)
print(f"Validation mIoU: {mean_iou:.4f}")

train_iou = evaluate_iou(model, train_loader)
print(f"Train mIoU: {train_iou:.4f}")


########### VISUALIZE GTs AND PRED MASKS ###########

def visualize_batch_predictions(model, data_loader, device="cuda", max_samples=20,
                                mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5],
                                batch_index=0, save_path=None):
    model.eval()

    # Get the desired batch
    for i, (images, masks, names) in enumerate(data_loader):
        if i == batch_index:
            break
    else:
        print(f"❌ Batch index {batch_index} out of range.")
        return

    images = images.to(device)
    masks = masks.to(device)

    # Run inference
    with torch.no_grad():
        outputs = model(images)               # [B, C, H, W]
        preds = 1 - torch.argmax(outputs, dim=1)  # [B, H, W]

    # Move to CPU for visualization
    images = images.cpu()
    masks = masks.cpu()
    preds = preds.cpu()

    batch_size = min(images.size(0), max_samples)
    fig, axs = plt.subplots(batch_size, 4, figsize=(14, 3 * batch_size))
    if batch_size == 1:
        axs = axs[np.newaxis, :]

    def denormalize(img, mean, std):
        img = img.clone()
        for c in range(img.shape[0]):
            img[c] = img[c] * std[c] + mean[c]
        return img.clamp(0, 1)

    for i in range(batch_size):
        img = denormalize(images[i], mean, std).permute(1, 2, 0).numpy()
        gt = masks[i].squeeze().numpy()
        pred = preds[i].squeeze().numpy()

        axs[i, 0].imshow(img)
        axs[i, 0].set_title("Input Image")
        axs[i, 0].axis("off")

        axs[i, 1].imshow(gt, cmap="gray")
        axs[i, 1].set_title("Ground Truth")
        axs[i, 1].axis("off")

        axs[i, 2].imshow(pred, cmap="gray")
        axs[i, 2].set_title("Predicted Mask")
        axs[i, 2].axis("off")

        overlay = np.zeros((*gt.shape, 3), dtype=np.float32)
        overlay[..., 1] = (gt == 1).astype(float)   # Green = GT
        overlay[..., 2] = (pred == 1).astype(float) # Blue = Pred

        axs[i, 3].imshow(img)
        axs[i, 3].imshow(overlay, alpha=0.5)
        axs[i, 3].set_title("Overlay (GT=Green, Pred=Blue)")
        axs[i, 3].axis("off")

    plt.tight_layout()

    if save_path is None:
        save_path = f"SUnet_viz_batch_{batch_index}.png"

    plt.savefig(save_path)
    plt.close()
    print(f"✅ Saved batch {batch_index} visualization to {save_path}")

# List of batch indices to visualize
batch_indices = [0, 3, 9, 6, 15]

for idx in batch_indices:
    visualize_batch_predictions(
        model=model,
        data_loader=val_loader,
        device=device,
        batch_index=idx,
        save_path=f"S_unet_batch_viz_depth_{idx}.png"
    )
