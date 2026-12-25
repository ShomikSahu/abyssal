export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  input_shape: number[] | null;
  output_shape: number[] | null;
}

export interface LayerInfo {
  name: string;
  layer_type: string;
  output_shape: number[];
  params: number;
}

export interface TrainingConfigInfo {
  dataset_source: string;
  original_train_patches: number;
  fit_train_patches: number;
  val_patches: number;
  augmented: boolean;
  epochs: number;
  batch_size: number;
  random_seed: number;
}

export interface BaselineMetricsInfo {
  train_mse: number;
  train_mae: number;
  val_mse: number;
  val_mae: number;
  note: string;
}

export interface ModelInfoResponse {
  name: string;
  model_type: string;
  architecture_summary: string;
  input_shape: number[];
  output_shape: number[];
  bottleneck_shape: number[];
  trainable_parameters: number;
  total_parameters: number;
  loss: string;
  optimizer: string;
  metrics: string[];
  training_config: TrainingConfigInfo;
  baseline_metrics: BaselineMetricsInfo;
  layers: LayerInfo[];
  scope_notice: string;
}

export interface ReconstructionMetrics {
  mse: number;
  mae: number;
}

export interface ImageMetadata {
  filename: string;
  original_width: number;
  original_height: number;
  original_mode: string;
  processed_width: number;
  processed_height: number;
}

export interface ReconstructionResponse {
  metrics: ReconstructionMetrics;
  image_info: ImageMetadata;
  original_image_base64: string;
  reconstructed_image_base64: string;
  scope_notice: string;
}
