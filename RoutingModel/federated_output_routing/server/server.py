import collections
import logging
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import DenseNet121_Weights

import flwr as fl
from flwr.common import Parameters, Scalar, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

# ─── Logging Setup ─────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FlowerServer")

# ─── Stage Configuration ───────────────────────────────────────────────────────
ROUNDS_PER_STAGE = 3
NUM_STAGES       = 2
TOTAL_ROUNDS     = ROUNDS_PER_STAGE * NUM_STAGES   # 6
MIN_CLIENTS      = 3


# ─── Unified Model Architecture Definition ─────────────────────────────────────
class PretrainedDenseNet121(nn.Module):
    def __init__(self, num_classes=3):
        super(PretrainedDenseNet121, self).__init__()
        
        # Load pre-trained DenseNet121 layers
        self.base_model = models.densenet121(weights=DenseNet121_Weights.DEFAULT)
        
        # Freeze base layers (Equivalent to base_model.trainable = False)
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        self.features = self.base_model.features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classification head (DenseNet121 features map to 1024 channels)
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
        """Standard ImageNet normalization wrapper."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std


# Instantiate the single global model to manage global aggregation states
global_model = PretrainedDenseNet121(num_classes=3)


# ─── Helper Functions ──────────────────────────────────────────────────────────
def get_stage(round_num: int) -> int:
    """Return stage index (0-based) for a given round (1-based)."""
    return min((round_num - 1) // ROUNDS_PER_STAGE, NUM_STAGES - 1)


def weighted_average(metrics):
    """Aggregate accuracy metrics across active clients based on data sample size."""
    accuracies = [n * m["accuracy"] for n, m in metrics]
    examples   = [n for n, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}


# ─── Custom Orchestration Strategy ─────────────────────────────────────────────
class StagedFedAvg(FedAvg):
    """FedAvg that injects the current stage into fit config so clients
    know how much data to use, and cleanly saves PyTorch model weights.
    """

    def configure_fit(self, server_round, parameters, client_manager):
        stage = get_stage(server_round)
        logger.info(
            f"\n{'='*60}\n"
            f"  ROUND {server_round}/{TOTAL_ROUNDS}  |  STAGE {stage + 1}/{NUM_STAGES}\n"
            f"  Status: Clients using {'50%' if stage == 0 else '100%'} of data allocation\n"
            f"{'='*60}"
        )
        
        config = {"stage": stage, "server_round": server_round}
        fit_ins_list = super().configure_fit(server_round, parameters, client_manager)
        
        if not fit_ins_list:
            return []

        patched = []
        for client, fit_ins in fit_ins_list:
            from flwr.common import FitIns
            patched.append((client, FitIns(fit_ins.parameters, config)))
        return patched

    def aggregate_fit(self, server_round, results, failures):
        # Trigger standard Federated Averaging aggregation logic
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            logger.info(f"Extracting updates and generating server checkpoint for round {server_round}...")
            
            # Convert parameters from byte arrays to NumPy matrices
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            
            # Sequentially pair state dictionary keys with the incoming updates
            params_dict = zip(global_model.state_dict().keys(), ndarrays)
            state_dict = collections.OrderedDict({k: torch.tensor(v) for k, v in params_dict})
            
            # Load updated matrices into global server tracking frame
            global_model.load_state_dict(state_dict, strict=True)
            
            # Save checkpoint locally to disk
            torch.save(global_model.state_dict(), f"global_model_round_{server_round}.pth")
            
            if server_round == TOTAL_ROUNDS:
                torch.save(global_model.state_dict(), "global_model_final.pth")
                logger.info("Successfully exported absolute training weights as 'global_model_final.pth'!")

        stage = get_stage(server_round)
        if server_round % ROUNDS_PER_STAGE == 0 and stage < NUM_STAGES - 1:
            logger.info(
                f"\n{'*'*60}\n"
                f"  STAGE {stage + 1} COMPLETE — advancing to Stage {stage + 2}\n"
                f"  Clients will cycle to higher data volume parameters starting next round\n"
                f"{'*'*60}"
            )
        return aggregated_parameters, aggregated_metrics


# ─── Strategy Assignment ───────────────────────────────────────────────────────
strategy = StagedFedAvg(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=MIN_CLIENTS,
    min_evaluate_clients=MIN_CLIENTS,
    min_available_clients=MIN_CLIENTS,
    evaluate_metrics_aggregation_fn=weighted_average,
)

# ─── Main Execution Daemon ─────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info(
        f"Starting Flower Federated Learning server orchestrator\n"
        f"  Total Scheduled Stages   : {NUM_STAGES}\n"
        f"  Target Rounds Per Stage  : {ROUNDS_PER_STAGE}\n"
        f"  Total Combined Rounds    : {TOTAL_ROUNDS}\n"
        f"  Awaiting Minimum Nodes   : {MIN_CLIENTS} client hooks...\n"
    )
    
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=TOTAL_ROUNDS),
        strategy=strategy,
    )