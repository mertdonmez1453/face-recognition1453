import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================
# HYPERPARAMETERS 
# ============================================

# Input image shape for the CNN
INPUT_SHAPE = (3, 224, 224)

# CNN architecture
CNN_CONFIG = {
    "conv_channels": [64, 128, 256, 512],
    "kernel_sizes": [3, 3, 3, 3],
    "fc_dim": 512,
    "dropout_rate": 0.2,
}

# Training parameters
TEST_SIZE = 0.2
VAL_SIZE = 0.25

# Transfer learning / pretrained model defaults
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

# Hyperparameter search candidates / experiment scenarios
SEARCH_CONFIGS = [
    {
        "name": "custom_cnn_3block_expand",
        "model_type": "custom",
        "conv_channels": [32, 64, 128],
        "kernel_sizes": [3, 3, 3],
        "fc_dim": 512,
        "dropout_rate": 0.25,
        "batch_size": 16,
        "epochs": 150,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "early_stopping_patience": 8,
        "label_smoothing": 0.0,
        "augment_train": True,
        "augment_strength": 0.08,
    },
    {
        "name": "custom_cnn_bottleneck_style",
        "model_type": "custom",
        "conv_channels": [64, 128, 128, 256],
        "kernel_sizes": [3, 3, 3, 3],
        "fc_dim": 512,
        "dropout_rate": 0.2,
        "batch_size": 16,
        "epochs": 150,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "early_stopping_patience": 8,
        "label_smoothing": 0.0,
        "augment_train": True,
        "augment_strength": 0.08,
    },
    {
        "name": "custom_cnn_constant_high",
        "model_type": "custom",
        "conv_channels": [128, 128, 128, 128],
        "kernel_sizes": [3, 3, 3, 3],
        "fc_dim": 512,
        "dropout_rate": 0.2,
        "batch_size": 16,
        "epochs": 150,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "early_stopping_patience": 8,
        "label_smoothing": 0.0,
        "augment_train": True,
        "augment_strength": 0.08,
    },
]

# Global seed for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================
# OUTPUT DIRECTORY
# ============================================

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("=" * 60)
print("\nHYPERPARAMETERS:")
print(f"  Input shape: {INPUT_SHAPE}")
print(f"  CNN config: {CNN_CONFIG}")
print("Hyperparameter search candidates:")
for cfg in SEARCH_CONFIGS:
    if cfg["model_type"] == "transfer":
        print(
            f"  - {cfg['name']}: transfer={cfg['model_name']}, freeze_base={cfg['freeze_base']}, "
            f"batch={cfg['batch_size']}, epochs={cfg['epochs']}, lr={cfg['learning_rate']}, wd={cfg['weight_decay']}"
        )
    else:
        print(
            f"  - {cfg['name']}: conv={cfg['conv_channels']}, fc={cfg['fc_dim']}, "
            f"dropout={cfg['dropout_rate']}, batch={cfg['batch_size']}, epochs={cfg['epochs']}, "
            f"lr={cfg['learning_rate']}, wd={cfg['weight_decay']}"
        )

# ============================================
# 1. LOAD DATA
# ============================================

print("\n" + "=" * 60)
print("1. LOAD DATA")
print("=" * 60)

# Load images.npy with memory mapping and labels.txt
images = np.load("images.npy", mmap_mode="r")
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

if len(labels) != len(images):
    raise ValueError(f"Label count ({len(labels)}) does not match image count ({len(images)}).")

# Ensure images are in float32 and normalized to [0, 1]
if images.dtype != np.float32:
    images = images.astype(np.float32)
if images.max() > 1.0:
    images = images / 255.0

# Ensure all images are resized to 224x224 for CNN input
if images.ndim == 4 and images.shape[1:] != (224, 224, 3):
    resized_images = []
    for img in images:
        img = cv2.resize(img.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
        resized_images.append(img)
    images = np.stack(resized_images, axis=0)

print(f"Images memory-mapped: {images.shape}")
print(f"Data type: {images.dtype}")
print(f"Value range: [{images.min():.3f}, {images.max():.3f}]")
print(f"Labels loaded: {len(labels)} samples")
print(f"First 5 labels: {labels[:5]}")
print(f"Unique labels: {len(np.unique(labels))}")

# ============================================
# 2. DATA PREPROCESSING & INDEX SPLITTING
# ============================================

print("\n" + "=" * 60)
print("2. DATA PREPROCESSING & INDEX SPLITTING")
print("=" * 60)

# Encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)
num_classes = len(np.unique(encoded_labels))

print(f"Labels encoded: {num_classes} classes")

# Train-Test split on indices
indices = np.arange(len(images))
train_val_idx, test_idx, y_train_val, y_test = train_test_split(
    indices,
    encoded_labels,
    test_size=TEST_SIZE,
    stratify=encoded_labels,
    random_state=42,
    shuffle=True,
)

# Train-Val split on indices
train_idx, val_idx, y_train, y_val = train_test_split(
    train_val_idx,
    y_train_val,
    test_size=VAL_SIZE,
    random_state=42,
    shuffle=True,
)

print(f"Train: {len(train_idx)} ({100 * len(train_idx) / len(images):.1f}%)")
print(f"Val:   {len(val_idx)} ({100 * len(val_idx) / len(images):.1f}%)")
print(f"Test:  {len(test_idx)} ({100 * len(test_idx) / len(images):.1f}%)")


def compute_mean_std_chunked(mmap_images, indices, target_size=(224, 224), chunk_size=200):
    total_sum = 0.0
    total_sq_sum = 0.0
    num_elements = 0

    for i in range(0, len(indices), chunk_size):
        chunk_indices = indices[i : i + chunk_size]
        chunk = []
        for idx in chunk_indices:
            img = np.array(mmap_images[idx], dtype=np.float64)
            if img.shape[:2] != target_size:
                img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
            chunk.append(img)

        chunk_array = np.stack(chunk, axis=0)
        total_sum += chunk_array.sum()
        total_sq_sum += (chunk_array ** 2).sum()
        num_elements += chunk_array.size

    mean = total_sum / num_elements
    var = (total_sq_sum / num_elements) - (mean ** 2)
    std = np.sqrt(max(var, 0.0))
    return mean, std


def compute_min_max_chunked(mmap_images, indices, mean, std, target_size=(224, 224), chunk_size=200):
    min_val = float("inf")
    max_val = float("-inf")

    for i in range(0, len(indices), chunk_size):
        chunk_indices = indices[i : i + chunk_size]
        chunk = []
        for idx in chunk_indices:
            img = np.array(mmap_images[idx], dtype=np.float32)
            if img.shape[:2] != target_size:
                img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
            chunk.append(img)

        chunk_array = np.stack(chunk, axis=0)
        chunk_norm = (chunk_array - mean) / (std + 1e-8)
        min_val = min(min_val, chunk_norm.min())
        max_val = max(max_val, chunk_norm.max())

    return min_val, max_val


print("Calculating normalization statistics from Train set...")
mean, std = compute_mean_std_chunked(images, train_idx, target_size=(224, 224), chunk_size=200)
min_val, max_val = compute_min_max_chunked(images, train_idx, mean, std, target_size=(224, 224), chunk_size=200)
print(f"Data normalized: mean={mean:.4f}, std={std:.4f}")
print(f"After norm (Train) - min={min_val:.4f}, max={max_val:.4f}")


class FaceDataset(torch.utils.data.Dataset):
    def __init__(self, mmap_images, indices, labels, normalize_mean, normalize_std, target_size=(224, 224), augment=False, augment_strength=0.0):
        self.mmap_images = mmap_images
        self.indices = indices
        self.labels = labels
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self.target_size = target_size
        self.augment = augment
        self.augment_strength = augment_strength

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img = np.array(self.mmap_images[real_idx], dtype=np.float32)
        if img.shape[:2] != self.target_size:
            img = cv2.resize(img, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.fliplr(img)
            if self.augment_strength > 0.0:
                brightness_scale = 1.0 + self.augment_strength * np.random.uniform(-1.0, 1.0)
                img = np.clip(img * brightness_scale, 0.0, 1.0)

        img = img.transpose(2, 0, 1)
        img_norm = (img - self.normalize_mean) / (self.normalize_std + 1e-8)
        label = self.labels[idx]
        return torch.tensor(img_norm, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


train_dataset = FaceDataset(images, train_idx, y_train, mean, std, target_size=(224, 224), augment=False)
val_dataset = FaceDataset(images, val_idx, y_val, mean, std, target_size=(224, 224), augment=False)
test_dataset = FaceDataset(images, test_idx, y_test, mean, std, target_size=(224, 224), augment=False)

print("DataLoaders and Datasets created")

# ============================================
# 4. BUILD CNN MODEL
# ============================================

print("\n" + "=" * 60)
print("4. BUILD CNN MODEL")
print("=" * 60)


class CNNModel(nn.Module):
    def __init__(self, input_shape, conv_channels, kernel_sizes, fc_dim, num_classes, dropout_rate=0.3):
        super(CNNModel, self).__init__()
        self.input_shape = input_shape
        in_channels = input_shape[0]

        layers = []
        for out_channels, kernel_size in zip(conv_channels, kernel_sizes):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            in_channels = out_channels

        self.feature_extractor = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(in_channels * 4 * 4, fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_transfer_model(model_name, num_classes, freeze_base=True):
    if model_name == "resnet18":
        model = models.resnet18(pretrained=True)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if freeze_base:
            for name, param in model.named_parameters():
                if "fc" not in name:
                    param.requires_grad = False
    elif model_name == "resnet34":
        model = models.resnet34(pretrained=True)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if freeze_base:
            for name, param in model.named_parameters():
                if "fc" not in name:
                    param.requires_grad = False
    elif model_name == "resnet50":
        model = models.resnet50(pretrained=True)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if freeze_base:
            for name, param in model.named_parameters():
                if "fc" not in name:
                    param.requires_grad = False
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=True)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        if freeze_base:
            for name, param in model.named_parameters():
                if "classifier" not in name:
                    param.requires_grad = False
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=True)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        if freeze_base:
            for name, param in model.named_parameters():
                if "classifier" not in name:
                    param.requires_grad = False
    else:
        raise ValueError(f"Unsupported transfer model: {model_name}")
    return model


def build_model(config, input_shape, num_classes):
    if config["model_type"] == "transfer":
        return build_transfer_model(config["model_name"], num_classes, freeze_base=config.get("freeze_base", True))
    elif config["model_type"] == "custom":
        return CNNModel(
            input_shape,
            config["conv_channels"],
            config["kernel_sizes"],
            config["fc_dim"],
            num_classes,
            config["dropout_rate"],
        )
    else:
        raise ValueError(f"Unknown model_type: {config['model_type']}")

print("\nModel architecture and transfer learning support ready")

# ============================================
# 5. TRAIN WITH HYPERPARAMETER SEARCH
# ============================================

print("\n" + "=" * 60)
print("5. HYPERPARAMETER SEARCH")
print("=" * 60)

def evaluate_classification_metrics(model, data_loader, device):
    """Return weighted precision, recall and F1 score."""
    y_true = []
    y_pred = []

    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            _, predicted = torch.max(outputs.data, 1)

            y_true.extend(y_batch.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    return precision, recall, f1


for config in SEARCH_CONFIGS:
    print(f"\nRunning trial: {config['name']}")

    if config["model_type"] == "transfer":
        normalize_mean = IMAGENET_MEAN
        normalize_std = IMAGENET_STD
    else:
        normalize_mean = mean
        normalize_std = std

    train_dataset_cfg = FaceDataset(
        images,
        train_idx,
        y_train,
        normalize_mean,
        normalize_std,
        target_size=(224, 224),
        augment=config.get("augment_train", False),
        augment_strength=config.get("augment_strength", 0.0),
    )
    val_dataset_cfg = FaceDataset(images, val_idx, y_val, normalize_mean, normalize_std, target_size=(224, 224), augment=False)
    test_dataset_cfg = FaceDataset(images, test_idx, y_test, normalize_mean, normalize_std, target_size=(224, 224), augment=False)

    train_loader = DataLoader(train_dataset_cfg, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset_cfg, batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(test_dataset_cfg, batch_size=config["batch_size"], shuffle=False)

    model = build_model(config, INPUT_SHAPE, num_classes)
    model = model.to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    val_f1s = []
    val_precisions = []
    val_recalls = []

    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    best_state = None
    best_result = None

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)
            loss = loss_fn(outputs, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += y_batch.size(0)
            train_correct += (predicted == y_batch).sum().item()

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)

                outputs = model(X_batch)
                loss = loss_fn(outputs, y_batch)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += y_batch.size(0)
                val_correct += (predicted == y_batch).sum().item()

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        val_predictions = []
        val_targets = []
        with torch.no_grad():
            for X_batch_val, y_batch_val in val_loader:
                X_batch_val = X_batch_val.to(DEVICE)
                y_batch_val = y_batch_val.to(DEVICE)
                outputs_val = model(X_batch_val)
                _, predicted_val = torch.max(outputs_val.data, 1)
                val_predictions.extend(predicted_val.cpu().numpy())
                val_targets.extend(y_batch_val.cpu().numpy())

        val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(
            val_targets,
            val_predictions,
            average="weighted",
            zero_division=0,
        )
        val_precisions.append(val_precision)
        val_recalls.append(val_recall)
        val_f1s.append(val_f1)

        print(
            f"  Epoch [{epoch + 1}/{config['epochs']}] - "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, "
            f"val_f1={val_f1:.4f}"
        )

        acc_gap = train_acc - val_acc
        if acc_gap > 0.15:
            print(f"    possible overfitting (gap={acc_gap:.3f})")

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-6 or (abs(val_loss - best_val_loss) < 1e-6 and val_acc > best_val_acc):
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            outputs = model(X_batch)
            _, predicted = torch.max(outputs.data, 1)
            test_total += y_batch.size(0)
            test_correct += (predicted == y_batch).sum().item()

    test_acc = test_correct / test_total
    test_precision, test_recall, test_f1 = evaluate_classification_metrics(model, test_loader, DEVICE)

    train_correct_final = 0
    train_total_final = 0
    with torch.no_grad():
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            outputs = model(X_batch)
            _, predicted = torch.max(outputs.data, 1)
            train_total_final += y_batch.size(0)
            train_correct_final += (predicted == y_batch).sum().item()

    train_acc_final = train_correct_final / train_total_final

    current_val_f1 = val_f1s[-1] if val_f1s else float("nan")
    print(
        f"  Result -> val_acc={val_acc:.4f}, val_f1={current_val_f1:.4f}, "
        f"test_acc={test_acc:.4f}, train_acc={train_acc_final:.4f}, "
        f"precision={test_precision:.4f}, recall={test_recall:.4f}, f1={test_f1:.4f}"
    )

    trial_result = {
        "name": config["name"],
        "config": config,
        "state_dict": best_state,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "val_f1s": val_f1s,
        "val_precisions": val_precisions,
        "val_recalls": val_recalls,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_acc": train_acc_final,
        "precision": test_precision,
        "recall": test_recall,
        "f1": test_f1,
    }

    if best_result is None or trial_result["val_acc"] > best_result["val_acc"] + 1e-6:
        best_result = trial_result

print(f"\nBest trial: {best_result['name']}")
print(f"Best validation accuracy: {best_result['val_acc']:.4f}")
print(f"Best validation F1: {best_result['val_f1s'][-1]:.4f}")

# ============================================
# 6. LOAD BEST MODEL AND TEST
# ============================================

print("\n" + "=" * 60)
print("6. TEST RESULTS")
print("=" * 60)

best_model = build_model(best_result["config"], INPUT_SHAPE, num_classes)
best_model = best_model.to(DEVICE)
best_model.load_state_dict(best_result["state_dict"])
best_model.eval()

best_normalize_mean = IMAGENET_MEAN if best_result["config"]["model_type"] == "transfer" else mean
best_normalize_std = IMAGENET_STD if best_result["config"]["model_type"] == "transfer" else std

# Re-evaluate best model on train/val/test
val_dataset_best = FaceDataset(images, val_idx, y_val, best_normalize_mean, best_normalize_std, target_size=(224, 224), augment=False)
test_dataset_best = FaceDataset(images, test_idx, y_test, best_normalize_mean, best_normalize_std, target_size=(224, 224), augment=False)
train_dataset_best = FaceDataset(images, train_idx, y_train, best_normalize_mean, best_normalize_std, target_size=(224, 224), augment=False)

val_loader = DataLoader(val_dataset_best, batch_size=best_result["config"]["batch_size"], shuffle=False)
test_loader = DataLoader(test_dataset_best, batch_size=best_result["config"]["batch_size"], shuffle=False)
train_loader = DataLoader(train_dataset_best, batch_size=best_result["config"]["batch_size"], shuffle=False)

val_correct = 0
val_total = 0
with torch.no_grad():
    for X_batch, y_batch in val_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        outputs = best_model(X_batch)
        _, predicted = torch.max(outputs.data, 1)
        val_total += y_batch.size(0)
        val_correct += (predicted == y_batch).sum().item()
val_acc = val_correct / val_total

test_correct = 0
test_total = 0
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        outputs = best_model(X_batch)
        _, predicted = torch.max(outputs.data, 1)
        test_total += y_batch.size(0)
        test_correct += (predicted == y_batch).sum().item()
test_acc = test_correct / test_total
test_precision, test_recall, test_f1 = evaluate_classification_metrics(
    best_model, test_loader, DEVICE
)

train_correct_final = 0
train_total_final = 0
with torch.no_grad():
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        outputs = best_model(X_batch)
        _, predicted = torch.max(outputs.data, 1)
        train_total_final += y_batch.size(0)
        train_correct_final += (predicted == y_batch).sum().item()
train_acc_final = train_correct_final / train_total_final

print(f"\nBest Validation Accuracy: {val_acc:.4f}")
print(f"Best Validation F1: {best_result['val_f1s'][-1]:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Train Accuracy: {train_acc_final:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1 Score: {test_f1:.4f}")

# ============================================
# 7. PLOTS
# ============================================

print("\n" + "=" * 60)
print("7. GENERATING PLOTS")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(best_result["train_accs"], label="Train", linewidth=2)
axes[0].plot(best_result["val_accs"], label="Validation", linewidth=2)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Model Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(best_result["train_losses"], label="Train", linewidth=2)
axes[1].plot(best_result["val_losses"], label="Validation", linewidth=2)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].set_title("Model Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_history.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Plot saved: {OUTPUT_DIR / 'training_history.png'}")

# ============================================
# 8. SAVE MODEL
# ============================================

print("\n" + "=" * 60)
print("8. SAVE MODEL")
print("=" * 60)

torch.save(best_model.state_dict(), OUTPUT_DIR / "cnn_model.pth")
print(f"Model saved: {OUTPUT_DIR / 'cnn_model.pth'}")

torch.save(best_model.state_dict(), OUTPUT_DIR / "best_model.pth")
print(f"Best model saved: {OUTPUT_DIR / 'best_model.pth'}")

import pickle
with open(OUTPUT_DIR / "label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
print(f"Label encoder saved: {OUTPUT_DIR / 'label_encoder.pkl'}")

# ============================================
# 9. SAVE SUMMARY
# ============================================

with open(OUTPUT_DIR / "training_summary.txt", "w") as f:
    f.write("=" * 60 + "\n")
    f.write("CNN Training Summary\n")
    f.write("=" * 60 + "\n\n")

    f.write("BEST CONFIGURATION:\n")
    f.write(f"  Name: {best_result['name']}\n")
    f.write(f"  Conv channels: {best_result['config']['conv_channels']}\n")
    f.write(f"  FC dim: {best_result['config']['fc_dim']}\n")
    f.write(f"  Dropout: {best_result['config']['dropout_rate']}\n")
    f.write(f"  Batch size: {best_result['config']['batch_size']}\n")
    f.write(f"  Epochs: {best_result['config']['epochs']}\n")
    f.write(f"  Learning rate: {best_result['config']['learning_rate']}\n")
    f.write(f"  Weight decay: {best_result['config']['weight_decay']}\n")
    f.write(f"  Label smoothing: {best_result['config'].get('label_smoothing', 0.0)}\n")
    f.write(f"  Augment train: {best_result['config'].get('augment_train', False)}\n")
    f.write(f"  Augment strength: {best_result['config'].get('augment_strength', 0.0)}\n\n")

    f.write("DATA:\n")
    f.write(f"  Train: {len(train_idx)}\n")
    f.write(f"  Val: {len(val_idx)}\n")
    f.write(f"  Test: {len(test_idx)}\n")
    f.write(f"  Classes: {num_classes}\n\n")

    f.write("RESULTS:\n")
    f.write(f"  Validation Accuracy: {val_acc:.4f}\n")
    f.write(f"  Validation F1: {best_result['val_f1s'][-1]:.4f}\n")
    f.write(f"  Train Accuracy: {train_acc_final:.4f}\n")
    f.write(f"  Test Accuracy: {test_acc:.4f}\n")
    f.write(f"  Test Precision: {test_precision:.4f}\n")
    f.write(f"  Test Recall: {test_recall:.4f}\n")
    f.write(f"  Test F1 Score: {test_f1:.4f}\n")

print(f"Summary saved: {OUTPUT_DIR / 'training_summary.txt'}")

print("\n" + "=" * 60)
print("ALL DONE!")
print("=" * 60)

            