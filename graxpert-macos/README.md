# Running GraXpert AI Models in Siril with CoreML on Apple Silicon

## Overview

`GraXpert-AI-AS.py` integrates GraXpert AI models with Siril. On Apple Silicon macOS, denoise and deconvolution use a sibling `.mlmodelc` bundle when one exists. If it does not, those operations fall back to ONNX Runtime. Other operations, such as background extraction, continue to use ONNX Runtime.

`Onnx2CoreML.py` discovers eligible local GraXpert ONNX models, converts them to CoreML, and precompiles them as `.mlmodelc` bundles. CoreML selects among the available compute units according to the requested configuration; using CoreML does not guarantee that a model runs on the Neural Engine or achieve a particular speedup.

## Model discovery and conversion

The converter is for Apple Silicon Macs (M-series) and searches the GraXpert application data directory for models in these folders:

- `denoise-ai-models`
- `deconvolution-stars-ai-models`
- `deconvolution-object-ai-models`

It searches for `model.onnx` files. Denoise models with a version below `3.0.0` are skipped; eligible deconvolution models are included. Models that already have a sibling `.mlmodelc` bundle are skipped.

For each model, the converter creates an intermediate `.mlpackage`, compiles it to `.mlmodelc`, and removes the intermediate package after successful compilation. For deconvolution, it also writes a `.coreml.json` sidecar containing the fixed batch size so the inference script can pad the final batch correctly.

### Model input shapes

- Denoise models use RGB tiles with shape `(batch, 256, 256, 3)` in NHWC layout.
- Deconvolution models use single-channel tiles with shape `(batch, 1, 512, 512)` in NCHW layout. Deconvolution also takes conditioning inputs: either a two-value `params` input or separate `sigma` and `strenght` inputs for object model version `1.0.0`.
- Denoise models declare a batch range from 1 to 32. Deconvolution models use a fixed batch size of `BATCH_SIZE` (8 by default) to avoid CoreML dynamic-batch resizing errors.

## Installation

1. Download `GraXpert-AI-AS.py` and `Onnx2CoreML.py` from this repository.
2. Copy them into your Siril scripts folder. You can put them in a subfolder.
3. In Siril, open **Scripts > Get Scripts**, add the actual folder path, then refresh and apply the changes.

## Convert the models

1. Run `Onnx2CoreML.py` from Siril's Scripts menu on an Apple Silicon Mac.
2. Conversion and compilation can take several minutes per model. Keep the script running until it finishes.
3. The converter reports models it finds and skips bundles that are already compiled. To reconvert a model, remove that model's existing `.mlmodelc` bundle first.

## Run GraXpert AI

Run `GraXpert-AI-AS.py` from Siril's Scripts menu and select denoise or deconvolution. On Apple Silicon, the script uses the compiled `.mlmodelc` bundle if available; otherwise, it falls back to ONNX Runtime.

## Notes

- Denoise and deconvolution use a runtime batch size (default 4), subject to the model's supported input shape and available resources.
- If conversion fails due to memory pressure during tracing, reducing `BATCH_SIZE` in `Onnx2CoreML.py` may help. For deconvolution, this also changes the model's fixed batch size; the integration reads the compiled model's batch size and adjusts its inference batches.
- The actual compute unit and performance depend on the model, CoreML, and the Mac hardware.
- Onnx2CoreML.py potentially downgrades the torch library to veriosn 2.7.0. Impact on other scripts is unknown.
