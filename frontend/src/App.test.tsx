import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type {
  HealthResponse,
  ModelInfoResponse,
  ReconstructionResponse,
} from "./types";

const MOCK_HEALTH: HealthResponse = {
  status: "ok",
  model_loaded: true,
  model_name: "abyssal_autoencoder",
  input_shape: [128, 128, 3],
  output_shape: [128, 128, 3],
};

const MOCK_MODEL_INFO: ModelInfoResponse = {
  name: "abyssal_autoencoder",
  model_type: "convolutional_autoencoder",
  architecture_summary: "Symmetric 3-stage Convolutional Autoencoder.",
  input_shape: [128, 128, 3],
  output_shape: [128, 128, 3],
  bottleneck_shape: [16, 16, 64],
  trainable_parameters: 84035,
  total_parameters: 84035,
  loss: "mse",
  optimizer: "Adam",
  metrics: ["mae"],
  training_config: {
    dataset_source: "dataset/unlabelled",
    original_train_patches: 9,
    fit_train_patches: 18,
    val_patches: 3,
    augmented: true,
    epochs: 40,
    batch_size: 4,
    random_seed: 42,
  },
  baseline_metrics: {
    train_mse: 0.001268,
    train_mae: 0.02647,
    val_mse: 0.000497,
    val_mae: 0.01464,
    note: "Demonstrative small-sample baseline.",
  },
  layers: [
    { name: "input_patch", layer_type: "InputLayer", output_shape: [128, 128, 3], params: 0 },
    { name: "enc_pool3", layer_type: "MaxPooling2D", output_shape: [16, 16, 64], params: 0 },
  ],
  scope_notice: "Demonstrative prototype only.",
};

const MOCK_RECON: ReconstructionResponse = {
  metrics: { mse: 0.001612, mae: 0.025526 },
  image_info: {
    filename: "sample_patch.png",
    original_width: 128,
    original_height: 128,
    original_mode: "RGB",
    processed_width: 128,
    processed_height: 128,
  },
  original_image_base64: "data:image/png;base64,iVBORw0KGgo=",
  reconstructed_image_base64: "data:image/png;base64,iVBORw0KGgo=",
  scope_notice: "Demonstrative prototype only.",
};

function mockFetch(reconImpl?: () => Promise<Response>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = String(input);
    if (url.endsWith("/api/health")) {
      return Promise.resolve(
        new Response(JSON.stringify(MOCK_HEALTH), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }
    if (url.endsWith("/api/model/info")) {
      return Promise.resolve(
        new Response(JSON.stringify(MOCK_MODEL_INFO), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }
    if (url.endsWith("/api/reconstruction")) {
      if (reconImpl) {
        return reconImpl();
      }
      return Promise.resolve(
        new Response(JSON.stringify(MOCK_RECON), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }
    return Promise.reject(new Error(`Unexpected fetch URL: ${url}`));
  });
}

describe("ABYSSAL Frontend Workstation", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("displays API readiness and navigates across all four sections", async () => {
    mockFetch();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("API Ready · Model Loaded")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Overview" }));
    expect(
      screen.getByText(/Unsupervised Bathymetric Texture Compression/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Model Information" }));
    expect(screen.getByText("84,035")).toBeInTheDocument();
    expect(screen.getByText("16×16×64")).toBeInTheDocument();
    expect(screen.getByText("enc_pool3")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Dataset Information" }));
    expect(
      screen.getAllByText(/Sangihe region, Indonesia/i).length
    ).toBeGreaterThan(0);
    expect(
      screen.getAllByText(/GEBCO 2026 Grid/i).length
    ).toBeGreaterThan(0);
  });

  it("uploads an image, shows processing state, displays metrics and download link", async () => {
    let resolveRecon!: (res: Response) => void;
    mockFetch(
      () =>
        new Promise<Response>((resolve) => {
          resolveRecon = resolve;
        })
    );

    render(<App />);

    const fileInput = screen.getByLabelText(/Select a Bathymetric Image Patch/i);
    expect(fileInput).toHaveAttribute(
      "accept",
      ".png,.jpg,.jpeg,.bmp,image/png,image/jpeg,image/bmp"
    );
    expect(
      screen.getByText(/Raw GEBCO GeoTIFF/i)
    ).toBeInTheDocument();
    const file = new File(["fake-png-bytes"], "sample_patch.png", {
      type: "image/png",
    });
    fireEvent.change(fileInput, { target: { files: [file] } });

    const runBtn = screen.getByRole("button", { name: "Run Reconstruction" });
    expect(runBtn).not.toBeDisabled();
    fireEvent.click(runBtn);

    expect(screen.getByRole("status")).toHaveTextContent(
      /Running autoencoder inference/i
    );

    resolveRecon(
      new Response(JSON.stringify(MOCK_RECON), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await waitFor(() => {
      expect(screen.getByTestId("metric-mse")).toHaveTextContent("0.001612");
      expect(screen.getByTestId("metric-mae")).toHaveTextContent("0.025526");
    });

    expect(
      screen.getByAltText("Preprocessed original bathymetric patch")
    ).toBeInTheDocument();
    expect(
      screen.getByAltText("Autoencoder reconstructed bathymetric patch")
    ).toBeInTheDocument();

    const downloadLink = screen.getByRole("link", {
      name: "Download Reconstructed PNG",
    });
    expect(downloadLink).toHaveAttribute(
      "download",
      "abyssal_reconstructed_sample_patch.png"
    );
  });

  it("displays an accessible error alert when reconstruction fails", async () => {
    mockFetch(() =>
      Promise.resolve(
        new Response(
          JSON.stringify({
            detail: "Uploaded file is not a valid readable image.",
          }),
          { status: 400, headers: { "Content-Type": "application/json" } }
        )
      )
    );

    render(<App />);

    const fileInput = screen.getByLabelText(/Select a Bathymetric Image Patch/i);
    const badFile = new File(["bad"], "corrupt.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });

    fireEvent.click(screen.getByRole("button", { name: "Run Reconstruction" }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Uploaded file is not a valid readable image."
      );
    });
  });
});
