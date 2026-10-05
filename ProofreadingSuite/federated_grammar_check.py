"""
Federated Learning Pipeline for Privacy-Preserving Grammatical Error Detection
"""
import warnings
warnings.filterwarnings("ignore")

import os
import random
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import flwr as fl
from flwr.common import Parameters, NDArrays, parameters_to_ndarrays, ndarrays_to_parameters
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --- 0. Configuration ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 2
NUM_CLIENTS = 3
NUM_ROUNDS = 5
LOCAL_EPOCHS = 3
BATCH_SIZE = 16
MAX_LENGTH = 64
SAMPLES_PER_CLIENT = 1500
EVAL_SAMPLES_PER_CLIENT = 60
CENTRAL_TEST_SAMPLES = 200

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# --- 1. Data Loading ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples["sentence"], truncation=True, padding="max_length", max_length=MAX_LENGTH)

raw_datasets = load_dataset("nyu-mll/glue", "cola", trust_remote_code=True)
tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
tokenized_datasets = tokenized_datasets.remove_columns(["sentence", "idx"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

full_train = tokenized_datasets["train"].shuffle(seed=SEED)
full_val = tokenized_datasets["validation"].shuffle(seed=SEED)

# --- 2. Client Partitioning ---
client_train_loaders: Dict[str, DataLoader] = {}
client_val_loaders: Dict[str, DataLoader] = {}
needed_per_client = SAMPLES_PER_CLIENT + EVAL_SAMPLES_PER_CLIENT

for i in range(NUM_CLIENTS):
    start = i * needed_per_client
    end = start + needed_per_client
    client_slice = full_train.select(range(start, min(end, len(full_train))))
    client_train_subset = client_slice.select(range(0, SAMPLES_PER_CLIENT))
    client_val_subset = client_slice.select(range(SAMPLES_PER_CLIENT, len(client_slice)))
    cid = str(i)
    client_train_loaders[cid] = DataLoader(client_train_subset, batch_size=BATCH_SIZE, shuffle=True)
    client_val_loaders[cid] = DataLoader(client_val_subset, batch_size=BATCH_SIZE, shuffle=False)

central_test = full_val.select(range(CENTRAL_TEST_SAMPLES))
central_test_loader = DataLoader(central_test, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. Model Helpers ---
def build_model() -> AutoModelForSequenceClassification:
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    return model.to(DEVICE)

def get_parameters(model) -> NDArrays:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_parameters(model, parameters: NDArrays) -> None:
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)

def train(model, dataloader: DataLoader, epochs: int) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for epoch in range(epochs):
        for batch in dataloader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

def test(model, dataloader: DataLoader) -> Tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += outputs.loss.item() * batch["labels"].size(0)
            preds = torch.argmax(outputs.logits, dim=-1)
            correct += (preds == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    return total_loss / max(total, 1), correct / max(total, 1)

# --- 4. Flower Client ---
class GrammarFlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: str, model, train_loader, val_loader):
        self.cid = cid
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

    def get_parameters(self, config: Dict) -> NDArrays:
        return get_parameters(self.model)

    def set_parameters(self, parameters: NDArrays) -> None:
        set_parameters(self.model, parameters)

    def fit(self, parameters: NDArrays, config: Dict):
        self.set_parameters(parameters)
        train(self.model, self.train_loader, epochs=LOCAL_EPOCHS)
        return get_parameters(self.model), len(self.train_loader.dataset), {}

    def evaluate(self, parameters: NDArrays, config: Dict):
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.val_loader)
        return float(loss), len(self.val_loader.dataset), {"accuracy": float(accuracy)}

def client_fn(cid: str) -> fl.client.Client:
    return GrammarFlowerClient(cid, build_model(), client_train_loaders[cid], client_val_loaders[cid]).to_client()

# --- 5. Server Strategy ---
LATEST_PARAMETERS: Parameters = None
class SavingFedAvg(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        global LATEST_PARAMETERS
        if aggregated_parameters is not None:
            LATEST_PARAMETERS = aggregated_parameters
        return aggregated_parameters, aggregated_metrics

def evaluate_metrics_aggregation_fn(metrics):
    total = sum(n for n, _ in metrics)
    return {"accuracy": sum(n * m["accuracy"] for n, m in metrics) / max(total, 1)}

strategy = SavingFedAvg(
    fraction_fit=1.0, fraction_evaluate=1.0,
    min_fit_clients=NUM_CLIENTS, min_evaluate_clients=NUM_CLIENTS, min_available_clients=NUM_CLIENTS,
    initial_parameters=ndarrays_to_parameters(get_parameters(build_model())),
    evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
)

# --- 6. Execution & Model Saving ---
if __name__ == "__main__":
    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy, client_resources={"num_cpus": 1, "num_gpus": 0.0},
        ray_init_args={"ignore_reinit_error": True, "log_to_driver": False},
    )
    
    # Materialize and Save the model
    global_model = build_model()
    set_parameters(global_model, parameters_to_ndarrays(LATEST_PARAMETERS))
    
    SAVE_PATH = "./saved_model"
    os.makedirs(SAVE_PATH, exist_ok=True)
    print(f"\n[INFO] Saving federated global model to {SAVE_PATH}...")
    global_model.save_pretrained(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)
    print("[INFO] Done! You can now start the Flask app.")