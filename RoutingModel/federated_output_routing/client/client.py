import os
import logging
import time  # Handles the server startup connection delay
from pathlib import Path
import collections

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from torchvision.models import DenseNet121_Weights

import flwr as fl

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FlowerClient")

# ─── Config ────────────────────────────────────────────────────────────────────
SERVER_ADDRESS = os.getenv("SERVER_ADDRESS", "server:8080")
CLIENT_ID      = int(os.getenv("CLIENT_ID", "0"))     # 0, 1, 2
NUM_CLIENTS    = int(os.getenv("NUM_CLIENTS", "3"))
DATA_ROOT      = os.getenv("DATA_ROOT", "/data")
BATCH_SIZE     = int(os.getenv("BATCH_SIZE", "32"))
LOCAL_EPOCHS   = int(os.getenv("LOCAL_EPOCHS", "2"))
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Stage definitions — fraction of this client's partition to use per stage
STAGE_FRACTIONS = [0.5, 1.0]   # stage 0 → 50%, stage 1 → 100%

# Configured to 3 classes to match server model capabilities
CLASSES = ["COVID19", "NORMAL", "PNEUMONIA"] 

# ─── Transforms ────────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ─── Unified Model Architecture Definition ─────────────────────────────────────
class PretrainedDenseNet121(nn.Module):
    def __init__(self, num_classes=3):
        super(PretrainedDenseNet121, self).__init__()
        
        # Load structural base layers matching the server configuration exactly
        self.base_model = models.densenet121(weights=DenseNet121_Weights.DEFAULT)
        
        # Freeze base parameters (Equivalent to base_model.trainable = False)
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        self.features = self.base_model.features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Output layers (DenseNet121 feature maps expand to 1024 channels)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes) # Raw Logits
        )

    def forward(self, x):
        x = self.preprocess_input(x)
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def preprocess_input(self, x):
        """ImageNet channel normalization block."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std


# ─── Data Utilities ────────────────────────────────────────────────────────────
def load_data(data_root: str, client_id: int, num_clients: int):
    """
    Load full train/val/test datasets.
    The train set is split into non-overlapping client partitions.
    """
    train_dir = Path(data_root) / "train"
    val_dir   = Path(data_root) / "val"
    test_dir  = Path(data_root) / "test"

    full_train = datasets.ImageFolder(train_dir, transform=train_transform)
    val_set    = datasets.ImageFolder(val_dir,   transform=val_transform)
    test_set   = datasets.ImageFolder(test_dir,  transform=val_transform)

    # Calculate isolated indices for individual clients
    total          = len(full_train)
    partition_size = total // num_clients
    start          = client_id * partition_size
    end            = start + partition_size if client_id < num_clients - 1 else total
    partition_indices = list(range(start, end))

    logger.info(
        f"[Client {client_id}] Full partition: {len(partition_indices)} samples | "
        f"Val: {len(val_set)} | Test: {len(test_set)}"
    )

    val_loader  = DataLoader(val_set,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return full_train, partition_indices, val_loader, test_loader


def get_train_loader(dataset, partition_indices: list, stage: int) -> DataLoader:
    """Return a DataLoader using only the fraction of data for this stage."""
    fraction    = STAGE_FRACTIONS[stage]
    n_samples   = max(1, int(len(partition_indices) * fraction))
    stage_indices = partition_indices[:n_samples]
    subset      = Subset(dataset, stage_indices)
    logger.info(
        f"[Client {CLIENT_ID}] Stage {stage + 1} — "
        f"using {n_samples}/{len(partition_indices)} samples "
        f"({int(fraction*100)}% of partition)"
    )
    return DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)


def build_model():
    return PretrainedDenseNet121(num_classes=len(CLASSES)).to(DEVICE)


# ─── Training & Evaluation Loops ───────────────────────────────────────────────
def train(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, preds    = torch.max(outputs, 1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, preds    = torch.max(outputs, 1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)
    return total_loss / total, correct / total


# ─── Flower Client ─────────────────────────────────────────────────────────────
class ChestXRayClient(fl.client.NumPyClient):

    def __init__(self, model, full_train_dataset, partition_indices, val_loader):
        self.model               = model
        self.full_train_dataset  = full_train_dataset
        self.partition_indices   = partition_indices
        self.val_loader          = val_loader
        self.criterion           = nn.CrossEntropyLoss()
        
        # Performance adjustment: optimize trainable parameters only
        trainable_parameters = [param for param in model.parameters() if param.requires_grad]
        self.optimizer           = torch.optim.Adam(trainable_parameters, lr=1e-4)
        self.current_stage       = -1   # track stage changes

    def get_parameters(self, config):
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def fit(self, parameters, config):
        self._set_parameters(parameters)

        stage        = int(config.get("stage", 0))
        server_round = int(config.get("server_round", 1))

        if stage != self.current_stage:
            self.current_stage = stage
            logger.info(
                f"[Client {CLIENT_ID}] >>> Entering Stage {stage + 1} — "
                f"data fraction: {int(STAGE_FRACTIONS[stage]*100)}%"
            )

        train_loader = get_train_loader(
            self.full_train_dataset, self.partition_indices, stage
        )

        for epoch in range(LOCAL_EPOCHS):
            loss, acc = train(self.model, train_loader, self.optimizer, self.criterion)
            logger.info(
                f"[Client {CLIENT_ID}] Round {server_round} | Stage {stage+1} | "
                f"Epoch {epoch+1}/{LOCAL_EPOCHS} — loss: {loss:.4f}  acc: {acc:.4f}"
            )

        return self.get_parameters(config={}), len(train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self._set_parameters(parameters)
        loss, acc = evaluate(self.model, self.val_loader, self.criterion)
        logger.info(f"[Client {CLIENT_ID}] Eval — loss: {loss:.4f}  acc: {acc:.4f}")
        return float(loss), len(self.val_loader.dataset), {"accuracy": float(acc)}

    def _set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict  = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)


# ─── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info(f"[Client {CLIENT_ID}] Starting — device: {DEVICE}")

    full_train, partition_indices, val_loader, test_loader = load_data(
        DATA_ROOT, CLIENT_ID, NUM_CLIENTS
    )
    model = build_model()

    # Gives the server 15 seconds to instantiate base weights and clear gRPC ports
    logger.info("Holding connection loop for 15 seconds to ensure server initialization...")
    time.sleep(15)

    fl.client.start_numpy_client(
        server_address=SERVER_ADDRESS,
        client=ChestXRayClient(model, full_train, partition_indices, val_loader),
    )