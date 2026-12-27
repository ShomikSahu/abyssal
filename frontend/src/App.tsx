import { ChangeEvent, useEffect, useState } from "react";
import { fetchHealth, fetchModelInfo, submitReconstruction } from "./api";
import type {
  HealthResponse,
  ModelInfoResponse,
  ReconstructionResponse,
} from "./types";

type TabId = "overview" | "workspace" | "model" | "dataset";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "workspace", label: "Reconstruction Workspace" },
  { id: "model", label: "Model Information" },
  { id: "dataset", label: "Dataset Information" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("workspace");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [reconError, setReconError] = useState<string | null>(null);
  const [result, setResult] = useState<ReconstructionResponse | null>(null);

  useEffect(() => {
    let cancelled = false;

    fetchHealth()
      .then((data) => {
        if (!cancelled) {
          setHealth(data);
          setHealthError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setHealthError(
            err instanceof Error ? err.message : "Unable to reach API."
          );
        }
      });

    fetchModelInfo()
      .then((data) => {
        if (!cancelled) {
          setModelInfo(data);
          setModelError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setModelError(
            err instanceof Error ? err.message : "Unable to load model info."
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    setReconError(null);
    setResult(null);
    setSelectedFile(file);

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    if (file && typeof URL.createObjectURL === "function") {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl(null);
    }
  };

  const handleReconstruct = async () => {
    if (!selectedFile) {
      setReconError("Select a bathymetric image patch before running inference.");
      return;
    }

    setIsProcessing(true);
    setReconError(null);
    try {
      const response = await submitReconstruction(selectedFile);
      setResult(response);
    } catch (err: unknown) {
      setResult(null);
      setReconError(
        err instanceof Error
          ? err.message
          : "Reconstruction request failed."
      );
    } finally {
      setIsProcessing(false);
    }
  };

  const downloadFilename = result
    ? `abyssal_reconstructed_${result.image_info.filename.replace(/\.[^.]+$/, "")}.png`
    : "abyssal_reconstructed.png";

  const statusClass = health?.model_loaded
    ? "ok"
    : healthError
      ? "error"
      : "";

  const statusLabel = health?.model_loaded
    ? "API Ready · Model Loaded"
    : healthError
      ? "Backend Unreachable"
      : "Connecting to API…";

  return (
    <div className="app-shell">
      <header className="masthead">
        <div className="masthead-inner">
          <div className="masthead-top">
            <div>
              <p className="brand-eyebrow">
                Bathymetric Research Workstation · GEBCO 2026
              </p>
              <h1 className="brand-title">ABYSSAL</h1>
              <p className="brand-subtitle">
                Convolutional Autoencoder for Submarine Bathymetric Image
                Reconstruction
              </p>
            </div>
            <div className="status-pill" aria-live="polite">
              <span className={`status-dot ${statusClass}`} />
              <span>{statusLabel}</span>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Workstation sections">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`nav-tab ${activeTab === tab.id ? "active" : ""}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="main-content">
        <div className="scope-banner">
          <strong>Scientific Scope Notice:</strong> ABYSSAL is a demonstrative
          undergraduate prototype for unsupervised RGB bathymetric image
          reconstruction trained on 12 unlabelled GEBCO 2026 patches. It does{" "}
          <strong>not</strong> detect submarine volcanoes, classify seafloor
          geology, predict eruptions, or reconstruct raw numerical elevation
          grids.
        </div>

        {activeTab === "overview" && (
          <section aria-labelledby="overview-heading">
            <div className="section-header">
              <p className="section-kicker">01 · Project Overview</p>
              <h2 id="overview-heading" className="section-title">
                Unsupervised Bathymetric Texture Compression &amp; Reconstruction
              </h2>
              <p className="section-lead">
                ABYSSAL evaluates whether a lightweight symmetric Convolutional
                Autoencoder can compress 128×128 rendered seafloor bathymetry
                patches into a 16×16×64 spatial bottleneck (3× compression) and
                reconstruct the original imagery without geological labels.
              </p>
            </div>

            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Trainable Parameters</div>
                <div className="kpi-value">
                  {modelInfo
                    ? modelInfo.trainable_parameters.toLocaleString()
                    : "84,035"}
                </div>
                <div className="kpi-sub">Symmetric 3-stage CAE</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Baseline Dataset</div>
                <div className="kpi-value">12 Patches</div>
                <div className="kpi-sub">9 train (18 aug) · 3 validation</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Baseline Val MSE</div>
                <div className="kpi-value">
                  {modelInfo
                    ? modelInfo.baseline_metrics.val_mse.toFixed(6)
                    : "0.000497"}
                </div>
                <div className="kpi-sub">40 epochs · batch size 4</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Baseline Val MAE</div>
                <div className="kpi-value">
                  {modelInfo
                    ? modelInfo.baseline_metrics.val_mae.toFixed(6)
                    : "0.014640"}
                </div>
                <div className="kpi-sub">Demonstrative small-sample run</div>
              </div>
            </div>

            <div className="two-col">
              <div className="card">
                <h3>System Architecture</h3>
                <ul className="bullet-list">
                  <li>
                    <strong>Scientific Core:</strong> Existing TensorFlow/Keras
                    autoencoder (<span className="mono">model.py</span>) and
                    preprocessing utilities (
                    <span className="mono">preprocess.py</span>) preserved
                    without modification.
                  </li>
                  <li>
                    <strong>FastAPI Backend:</strong> Loads{" "}
                    <span className="mono">
                      models/abyssal_autoencoder.keras
                    </span>{" "}
                    once at startup and serves{" "}
                    <span className="mono">/api/health</span>,{" "}
                    <span className="mono">/api/model/info</span>, and{" "}
                    <span className="mono">/api/reconstruction</span>.
                  </li>
                  <li>
                    <strong>React Workstation:</strong> TypeScript + Vite
                    interface for uploading bathymetric patches, inspecting
                    side-by-side reconstructions, and reviewing quantitative
                    MSE/MAE error.
                  </li>
                </ul>
              </div>

              <div className="card">
                <h3>Key Scientific Caveats</h3>
                <ul className="bullet-list">
                  <li>
                    All 12 baseline patches come from a single GEBCO 2026
                    regional grid over the Sangihe region, Indonesia.
                  </li>
                  <li>
                    Validation error (MSE 0.000497) is lower than training error
                    (MSE 0.001268) due to geographic overlap between 128×128 and
                    64×64 windows and terrain contrast asymmetry — not
                    out-of-region generalisation.
                  </li>
                  <li>
                    Rendered RGB imagery does not preserve absolute elevation
                    units (metres) or geospatial coordinates during inference.
                  </li>
                </ul>
              </div>
            </div>
          </section>
        )}

        {activeTab === "workspace" && (
          <section aria-labelledby="workspace-heading">
            <div className="section-header">
              <p className="section-kicker">02 · Interactive Inference</p>
              <h2 id="workspace-heading" className="section-title">
                Reconstruction Workspace
              </h2>
              <p className="section-lead">
                Upload a bathymetric image patch to preprocess it identically to
                training (RGB conversion, 128×128 bilinear resize, [0, 1]
                normalisation) and run inference through the saved ABYSSAL
                autoencoder.
              </p>
            </div>

            <div className="card">
              <div className="upload-zone">
                <label htmlFor="patch-upload">
                  <strong>Select a Bathymetric Image Patch</strong>
                </label>
                <input
                  id="patch-upload"
                  type="file"
                  accept=".png,.jpg,.jpeg,.bmp,image/png,image/jpeg,image/bmp"
                  onChange={handleFileChange}
                />
                <p className="upload-hint">
                  Accepted formats: rendered 8-bit PNG, JPG, JPEG, or BMP
                  bathymetric patches (max 15 MB). Raw GEBCO GeoTIFF (.tif/.tiff)
                  elevation rasters are not directly supported — render 128×128
                  RGB patches first using{" "}
                  <span className="mono">python prepare_dataset.py</span>.
                </p>
              </div>

              <div className="action-row">
                <button
                  type="button"
                  className="btn-primary"
                  onClick={handleReconstruct}
                  disabled={!selectedFile || isProcessing}
                >
                  {isProcessing ? "Reconstructing…" : "Run Reconstruction"}
                </button>
                {selectedFile && (
                  <span className="mono" style={{ fontSize: "0.84rem" }}>
                    Selected: {selectedFile.name}
                  </span>
                )}
              </div>

              {isProcessing && (
                <div className="processing-banner" role="status">
                  Running autoencoder inference on {selectedFile?.name}…
                </div>
              )}

              {reconError && (
                <div className="error-banner" role="alert">
                  {reconError}
                </div>
              )}

              {previewUrl && !result && (
                <div style={{ marginTop: "1.25rem" }}>
                  <h3>Selected Input Preview</h3>
                  <div className="image-frame" style={{ maxWidth: "280px" }}>
                    <img
                      src={previewUrl}
                      alt="Selected bathymetric input preview"
                    />
                    <div className="image-caption">
                      Local preview before server preprocessing
                    </div>
                  </div>
                </div>
              )}
            </div>

            {result && (
              <div className="card">
                <div
                  style={{
                    display: "flex",
                    flexWrap: "wrap",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "0.75rem",
                    marginBottom: "1rem",
                  }}
                >
                  <h3 style={{ margin: 0 }}>Side-by-Side Comparison</h3>
                  <a
                    className="btn-secondary"
                    href={result.reconstructed_image_base64}
                    download={downloadFilename}
                  >
                    Download Reconstructed PNG
                  </a>
                </div>

                <div className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">Mean Squared Error (MSE)</div>
                    <div className="kpi-value" data-testid="metric-mse">
                      {result.metrics.mse.toFixed(6)}
                    </div>
                    <div className="kpi-sub">Pixel-wise L2 reconstruction error</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Mean Absolute Error (MAE)</div>
                    <div className="kpi-value" data-testid="metric-mae">
                      {result.metrics.mae.toFixed(6)}
                    </div>
                    <div className="kpi-sub">Pixel-wise L1 reconstruction error</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Processed Resolution</div>
                    <div className="kpi-value">
                      {result.image_info.processed_width}×
                      {result.image_info.processed_height}
                    </div>
                    <div className="kpi-sub">
                      Source: {result.image_info.original_width}×
                      {result.image_info.original_height} (
                      {result.image_info.original_mode})
                    </div>
                  </div>
                </div>

                <div className="comparison-grid">
                  <div className="image-frame">
                    <img
                      src={result.original_image_base64}
                      alt="Preprocessed original bathymetric patch"
                    />
                    <div className="image-caption">
                      Original Patch ({result.image_info.processed_width}×
                      {result.image_info.processed_height} RGB)
                    </div>
                  </div>
                  <div className="image-frame">
                    <img
                      src={result.reconstructed_image_base64}
                      alt="Autoencoder reconstructed bathymetric patch"
                    />
                    <div className="image-caption">
                      Reconstructed Patch ({result.image_info.processed_width}×
                      {result.image_info.processed_height} RGB)
                    </div>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {activeTab === "model" && (
          <section aria-labelledby="model-heading">
            <div className="section-header">
              <p className="section-kicker">03 · Neural Architecture</p>
              <h2 id="model-heading" className="section-title">
                Model Information
              </h2>
              <p className="section-lead">
                Live metadata inspected from the loaded Keras artifact (
                <span className="mono">models/abyssal_autoencoder.keras</span>).
              </p>
            </div>

            {modelError && (
              <div className="error-banner" role="alert">
                Could not retrieve live model metadata: {modelError}
              </div>
            )}

            {modelInfo && (
              <>
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">Input / Output Shape</div>
                    <div className="kpi-value">
                      {modelInfo.input_shape.join("×")}
                    </div>
                    <div className="kpi-sub">Normalised RGB float32</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Bottleneck Dimensions</div>
                    <div className="kpi-value">
                      {modelInfo.bottleneck_shape.join("×")}
                    </div>
                    <div className="kpi-sub">3× spatial compression</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Trainable Parameters</div>
                    <div className="kpi-value">
                      {modelInfo.trainable_parameters.toLocaleString()}
                    </div>
                    <div className="kpi-sub">
                      Total: {modelInfo.total_parameters.toLocaleString()}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Optimisation</div>
                    <div className="kpi-value">{modelInfo.optimizer}</div>
                    <div className="kpi-sub">
                      Loss: {modelInfo.loss.toUpperCase()} · Metric:{" "}
                      {modelInfo.metrics.join(", ").toUpperCase()}
                    </div>
                  </div>
                </div>

                <div className="card">
                  <h3>Training Configuration &amp; Baseline Metrics</h3>
                  <p>{modelInfo.architecture_summary}</p>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Parameter</th>
                        <th>Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Dataset Split</td>
                        <td className="mono">
                          {modelInfo.training_config.original_train_patches}{" "}
                          train ({modelInfo.training_config.fit_train_patches}{" "}
                          augmented) / {modelInfo.training_config.val_patches}{" "}
                          validation
                        </td>
                      </tr>
                      <tr>
                        <td>Epochs / Batch Size / Seed</td>
                        <td className="mono">
                          {modelInfo.training_config.epochs} epochs · batch{" "}
                          {modelInfo.training_config.batch_size} · seed{" "}
                          {modelInfo.training_config.random_seed}
                        </td>
                      </tr>
                      <tr>
                        <td>Baseline Training (Epoch 40)</td>
                        <td className="mono">
                          MSE {modelInfo.baseline_metrics.train_mse.toFixed(6)}{" "}
                          · MAE {modelInfo.baseline_metrics.train_mae.toFixed(6)}
                        </td>
                      </tr>
                      <tr>
                        <td>Baseline Validation (Held-out)</td>
                        <td className="mono">
                          MSE {modelInfo.baseline_metrics.val_mse.toFixed(6)} ·
                          MAE {modelInfo.baseline_metrics.val_mae.toFixed(6)}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                  <p
                    style={{
                      marginTop: "0.85rem",
                      fontSize: "0.88rem",
                      color: "var(--sumi-muted)",
                    }}
                  >
                    {modelInfo.baseline_metrics.note}
                  </p>
                </div>

                <div className="card">
                  <h3>Layer-by-Layer Specification</h3>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Layer Name</th>
                        <th>Type</th>
                        <th>Output Shape</th>
                        <th>Parameters</th>
                      </tr>
                    </thead>
                    <tbody>
                      {modelInfo.layers.map((layer) => (
                        <tr key={layer.name}>
                          <td className="mono">{layer.name}</td>
                          <td>{layer.layer_type}</td>
                          <td className="mono">
                            ({layer.output_shape.join(", ")})
                          </td>
                          <td className="mono">
                            {layer.params.toLocaleString()}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}

        {activeTab === "dataset" && (
          <section aria-labelledby="dataset-heading">
            <div className="section-header">
              <p className="section-kicker">04 · Oceanographic Data Provenance</p>
              <h2 id="dataset-heading" className="section-title">
                Dataset Information
              </h2>
              <p className="section-lead">
                Genuine bathymetric imagery extracted from the GEBCO 2026 Grid
                over the Sangihe region, Indonesia.
              </p>
            </div>

            <div className="two-col">
              <div className="card">
                <h3>GEBCO 2026 Source &amp; Sangihe Region</h3>
                <ul className="bullet-list">
                  <li>
                    <strong>Source Grid:</strong> GEBCO Compilation Group (2026)
                    GEBCO 2026 Grid (
                    <span className="mono">
                      doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa
                    </span>
                    ).
                  </li>
                  <li>
                    <strong>Geographic Region:</strong> Sangihe region,
                    Indonesia (<span className="mono">2.6°N–3.7°N</span>,{" "}
                    <span className="mono">124.8°E–126.0°E</span>).
                  </li>
                  <li>
                    <strong>Source Raster:</strong>{" "}
                    <span className="mono">264 × 288</span> GeoTIFF (
                    <span className="mono">EPSG:4326</span>), elevation range{" "}
                    <span className="mono">-4837 m</span> to{" "}
                    <span className="mono">+1663 m</span>.
                  </li>
                </ul>
              </div>

              <div className="card">
                <h3>Dataset Composition &amp; Split</h3>
                <ul className="bullet-list">
                  <li>
                    <strong>Total Patches:</strong> 12 unlabelled{" "}
                    <span className="mono">128×128</span> RGB PNGs (4 from{" "}
                    <span className="mono">128×128</span> windows + 8 from{" "}
                    <span className="mono">64×64</span> windows resized to{" "}
                    <span className="mono">128×128</span>).
                  </li>
                  <li>
                    <strong>Split:</strong> Deterministic{" "}
                    <span className="mono">random_state=42</span>,{" "}
                    <span className="mono">test_size=0.25</span> yielding 9
                    training patches (18 with horizontal flip) and 3 validation
                    patches (never augmented).
                  </li>
                  <li>
                    <strong>Spatial Overlap Caveat:</strong> Patch-level
                    splitting across overlapping 128×128 and 64×64 windows
                    creates geographic overlap between train and validation
                    splits; validation metrics are therefore optimistic.
                  </li>
                </ul>
              </div>
            </div>

            <div className="card">
              <h3>Preprocessing Methodology</h3>
              <ul className="bullet-list">
                <li>
                  <strong>Hillshade + Depth Rendering:</strong> Elevation
                  windows are rendered with NW illumination (azimuth{" "}
                  <span className="mono">315°</span>, altitude{" "}
                  <span className="mono">45°</span>) blended with fixed-scale
                  depth normalisation (<span className="mono">[-8000, 0] m</span>
                  ) via <span className="mono">0.6 × hillshade + 0.4 × norm_depth</span>.
                </li>
                <li>
                  <strong>Inference Preprocessing:</strong> Images are converted
                  to 3-channel RGB, resized to{" "}
                  <span className="mono">128×128</span> using{" "}
                  <span className="mono">BILINEAR</span> interpolation, and
                  scaled from <span className="mono">[0, 255]</span> to{" "}
                  <span className="mono">[0.0, 1.0]</span>{" "}
                  <span className="mono">float32</span>.
                </li>
                <li>
                  <strong>Attribution &amp; Safety Disclaimer:</strong> The
                  GEBCO Grid is in the public domain; use does not imply
                  endorsement by GEBCO, IHO, or IOC, and it must{" "}
                  <strong>not</strong> be used for navigation or safety at sea.
                </li>
              </ul>
            </div>
          </section>
        )}
      </main>

      <footer className="footer">
        ABYSSAL Undergraduate Deep Learning Prototype · Bathymetric data
        courtesy of GEBCO Compilation Group (2026) · Not for navigation or
        safety at sea.
      </footer>
    </div>
  );
}
