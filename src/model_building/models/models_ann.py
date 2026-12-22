# Copyright 2026 Universität Leipzig
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Road quality regression with optional pretraining on OSM scores."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model_building.data.model_data import ModelData


class TwoPhaseANNModel:
    """Train a shared backbone and a separate regression head for each source.

    Manual-only training learns the backbone from scratch. With both sources,
    the manual head learns on top of the frozen OSM backbone. OSM-only runs
    keep the pretraining head for prediction.
    """

    def __init__(
        self,
        layer_num_first_round,
        layer_num_second_round,
        pretrain_max_epochs,
        finetune_max_epochs,
        early_stopping_patience,
        early_stopping_min_delta,
        pretrain_learning_rate=0.001,
        finetune_learning_rate=0.001,
        batch_size=64,
        dropout=0.0,
        weight_decay=0.0,
        device="cuda",
    ):
        self.layer_num_first_round = layer_num_first_round
        self.layer_num_second_round = layer_num_second_round
        self.pretrain_learning_rate = pretrain_learning_rate
        self.finetune_learning_rate = finetune_learning_rate
        self.batch_size = batch_size
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.pretrain_max_epochs = pretrain_max_epochs
        self.finetune_max_epochs = finetune_max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.device = torch.device(device)
        self.scaler = StandardScaler()
        self.backbone = None
        self.pretrain_head = None
        self.finetune_head = None
        self.prediction_head = None
        self.pretrain_losses = []
        self.pretrain_val_losses = []
        self.finetune_losses = []
        self.finetune_val_losses = []
        self.best_pretrain_epoch = None
        self.best_finetune_epoch = None

    def make_backbone(self, input_size: int) -> tuple[nn.Sequential, int]:
        """Build the feature extractor and return its output width for the heads."""
        width = max(32, input_size * 8)
        layers = []
        current_size = input_size
        for _ in range(self.layer_num_first_round):
            layers.extend([
                nn.Linear(current_size, width),
                nn.ReLU(),
                nn.Dropout(p=self.dropout),
            ])
            current_size = width
        return nn.Sequential(*layers), current_size

    def make_finetune_head(self, input_size: int) -> nn.Sequential:
        """Build a fresh regression head for the manual ratings."""
        layers = []
        current_size = input_size
        for _ in range(max(0, self.layer_num_second_round - 1)):
            next_size = max(8, current_size // 2)
            layers.extend([
                nn.Linear(current_size, next_size),
                nn.ReLU(),
                nn.Dropout(p=self.dropout),
            ])
            current_size = next_size
        layers.append(nn.Linear(current_size, 1))
        return nn.Sequential(*layers)

    def loader(self, x, y, batch_size=None, shuffle=True) -> DataLoader:
        """Match the target shape to the single output of either regression head."""
        x_tensor = torch.tensor(x, dtype=torch.float32)
        labels = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        y_tensor = torch.tensor(labels)
        batch_size = self.batch_size if batch_size is None else batch_size
        return DataLoader(
            TensorDataset(x_tensor, y_tensor),
            batch_size=batch_size,
            shuffle=shuffle,
            pin_memory=self.device.type == "cuda",
        )

    def _train_epoch(self, model, loader, optimizer, loss_function) -> float:
        """Update the model and weight each batch loss by its sample count."""
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.device, non_blocking=True)
            y_batch = y_batch.to(self.device, non_blocking=True)
            optimizer.zero_grad()
            loss = loss_function(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x_batch)
        return total_loss / len(loader.dataset)

    def train(self, model, train_loader, val_loader, loss_function, epochs, learning_rate):
        """Train one phase and restore the weights from its best validation epoch."""
        model.to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=self.weight_decay,
        )
        train_losses = []
        val_losses = []
        best_loss = float("inf")
        best_state = None
        best_epoch = None
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(model, train_loader, optimizer, loss_function)
            val_loss = self.validation_loss(model, val_loader, loss_function)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if val_loss < best_loss - self.early_stopping_min_delta:
                best_loss = val_loss
                # Clone the tensors so later optimiser steps cannot change the checkpoint.
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.early_stopping_patience:
                break

        model.load_state_dict(best_state)
        return train_losses, val_losses, best_epoch

    def pretrain(self, x, y, val_x, val_y):
        """Learn the backbone and the first regression head from OSM scores."""
        model = nn.Sequential(self.backbone, self.pretrain_head)
        train_loader = self.loader(x, y)
        val_loader = self.loader(val_x, val_y, shuffle=False)
        self.pretrain_losses, self.pretrain_val_losses, self.best_pretrain_epoch = self.train(
            model,
            train_loader,
            val_loader,
            nn.MSELoss(),
            self.pretrain_max_epochs,
            self.pretrain_learning_rate,
        )

    def validation_loss(self, model, loader, loss_function) -> float:
        """Compute the mean validation loss with dropout disabled."""
        total_loss = 0.0
        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)
                loss = loss_function(model(x_batch), y_batch)
                total_loss += loss.item() * len(x_batch)
        return total_loss / len(loader.dataset)

    def finetune(self, x, y, val_x, val_y, freeze_backbone):
        """Train on manual ratings, freezing the backbone only after OSM pretraining."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = not freeze_backbone

        model = nn.Sequential(self.backbone, self.finetune_head)
        train_loader = self.loader(x, y)
        val_loader = self.loader(val_x, val_y, shuffle=False)
        self.finetune_losses, self.finetune_val_losses, self.best_finetune_epoch = self.train(
            model,
            train_loader,
            val_loader,
            nn.MSELoss(),
            self.finetune_max_epochs,
            self.finetune_learning_rate,
        )

    def fit(self, model_data: ModelData):
        """Fit the scaler on the first training source and reuse it across phases."""
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for the ANN, but no CUDA device is available.")

        torch.manual_seed(42)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(42)

        has_osm = not model_data.osm_train_x.empty
        has_manual = not model_data.manual_train_x.empty
        source_x = model_data.osm_train_x if has_osm else model_data.manual_train_x
        self.scaler.fit(source_x)

        self.backbone, output_size = self.make_backbone(source_x.shape[1])
        self.backbone.to(self.device)

        if has_osm:
            self.pretrain_head = nn.Linear(output_size, 1).to(self.device)
            osm_x = self.scaler.transform(model_data.osm_train_x)
            osm_val_x = self.scaler.transform(model_data.osm_val_x)
            self.pretrain(osm_x, model_data.osm_train_y, osm_val_x, model_data.osm_val_y)
            self.prediction_head = self.pretrain_head

        if has_manual:
            self.finetune_head = self.make_finetune_head(output_size).to(self.device)
            manual_x = self.scaler.transform(model_data.manual_train_x)
            manual_val_x = self.scaler.transform(model_data.manual_val_x)
            self.finetune(
                manual_x,
                model_data.manual_train_y,
                manual_val_x,
                model_data.manual_val_y,
                freeze_backbone=has_osm,
            )
            self.prediction_head = self.finetune_head

        return self

    def predict(self, x) -> np.ndarray:
        """Predict continuous scores with the head from the last training phase."""
        values = self.scaler.transform(x)
        tensor = torch.tensor(values, dtype=torch.float32, device=self.device)
        model = nn.Sequential(self.backbone, self.prediction_head).to(self.device)
        model.eval()
        with torch.no_grad():
            return model(tensor).detach().cpu().numpy().reshape(-1)
