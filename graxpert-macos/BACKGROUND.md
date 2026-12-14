# Technical Background: GraXpert CoreML Inference

## Problem

GraXpert AI models are distributed as ONNX files. ONNX Runtime can run them through several execution providers, but the CoreML Execution Provider has been reported to fail while compiling or executing some denoise and deconvolution model versions, including shape or broadcasting errors. The exact behavior depends on the ONNX Runtime, CoreML, model, and macOS versions; CPU fallback remains available.

The CoreML conversion path provides an alternative to compiling these ONNX graphs at inference time. It converts eligible ONNX models ahead of time into CoreML models and precompiles them for use by CoreML.

## Model tensors and tiling

The Siril integration splits images into overlapping tiles and batches them for inference. Its current defaults are:

- Denoising: 256 × 256 pixel RGB tiles, NHWC layout `(batch, 256, 256, 3)`, with a stride of 128 pixels.
- Deconvolution: 512 × 512 pixel tiles, transformed to single-channel NCHW tensors `(batch, 1, 512, 512)`, with a stride of 448 pixels. Color images are processed as separate channels.

Deconvolution also supplies conditioning tensors:

- Most supported models use `params` with two values per input tile: normalized PSF size and strength.
- Object deconvolution model version `1.0.0` instead takes separate `sigma` and `strenght` tensors. The spelling `strenght` is the input name expected by that model.

The runtime pads images around tile boundaries, processes overlapping tiles, and crops/places the tile results back into the image. These image-level padding and overlap steps are performed by the Python integration, not by the CoreML compiler.

## Conversion

`Onnx2CoreML.py` scans the GraXpert data directories for `model.onnx` files. It skips denoise models with versions earlier than `3.0.0`; deconvolution models are included. For each eligible model it:

1. Converts the ONNX model to a PyTorch module with `onnx2torch` and switches it to evaluation mode.
2. Traces the module using example inputs with batch size 8.
3. Converts the traced model to a CoreML ML Program using float32 precision. Denoise models declare a dynamic batch dimension with `RangeDim(1, 32)`. Deconvolution models use a fixed batch dimension equal to `BATCH_SIZE` (8 by default), with fixed spatial dimensions and channel layouts as listed above.
4. Saves an intermediate `.mlpackage`, compiles it to a sibling `.mlmodelc` bundle, and removes the `.mlpackage` after successful compilation. For deconvolution, it also writes a `.coreml.json` sidecar recording the fixed batch size.

For denoising, `BATCH_SIZE = 8` is the trace example size; the CoreML model allows runtime batches from 1 through 32. For deconvolution, `BATCH_SIZE` is both the trace example size and the fixed CoreML batch size. The converter records that size in a `.coreml.json` sidecar, which the integration uses to adjust batches and pad the final batch. Existing compiled deconvolution models without this sidecar use the default fixed batch size of 8. Traced operations and CoreML device placement should still be validated with the actual model and target hardware.

## Runtime selection and compute units

For denoising and deconvolution, `GraXpert-AI-AS.py` selects the sibling `.mlmodelc` bundle on Apple Silicon macOS when that bundle exists. If it does not, those operations use ONNX Runtime. Other model operations, including background extraction, continue to use ONNX Runtime.

When CoreML is selected, the integration requests `ComputeUnit.ALL` when GPU acceleration is enabled and `ComputeUnit.CPU_ONLY` otherwise. If CoreML inference fails while using `ALL`, the integration retries with CPU-only compute. `ComputeUnit.ALL` lets CoreML choose among supported units; it does not guarantee that a particular operation runs on the GPU or Apple Neural Engine.

The denoise dynamic batch range, deconvolution fixed batch size, and compute-unit configuration do not guarantee a specific device placement or performance level. Results depend on the CoreML version, model graph, and Apple hardware.
