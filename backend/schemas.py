"""Pydantic response schemas for the ABYSSAL FastAPI backend."""

from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    model_name: Optional[str] = None
    input_shape: Optional[List[int]] = None
    output_shape: Optional[List[int]] = None


class LayerInfo(BaseModel):
    name: str
    layer_type: str
    output_shape: List[int]
    params: int


class TrainingConfigInfo(BaseModel):
    dataset_source: str
    original_train_patches: int
    fit_train_patches: int
    val_patches: int
    augmented: bool
    epochs: int
    batch_size: int
    random_seed: int


class BaselineMetricsInfo(BaseModel):
    train_mse: float
    train_mae: float
    val_mse: float
    val_mae: float
    note: str


class ModelInfoResponse(BaseModel):
    name: str
    model_type: str
    architecture_summary: str
    input_shape: List[int]
    output_shape: List[int]
    bottleneck_shape: List[int]
    trainable_parameters: int
    total_parameters: int
    loss: str
    optimizer: str
    metrics: List[str]
    training_config: TrainingConfigInfo
    baseline_metrics: BaselineMetricsInfo
    layers: List[LayerInfo]
    scope_notice: str


class ReconstructionMetrics(BaseModel):
    mse: float
    mae: float


class ImageMetadata(BaseModel):
    filename: str
    original_width: int
    original_height: int
    original_mode: str
    processed_width: int
    processed_height: int


class ReconstructionResponse(BaseModel):
    metrics: ReconstructionMetrics
    image_info: ImageMetadata
    original_image_base64: str
    reconstructed_image_base64: str
    scope_notice: str
