"""
GraXpert ONNX to CoreML converter
================================
This script discovers eligible GraXpert denoise and deconvolution ONNX models,
converts them to CoreML, and precompiles them for Apple Silicon macOS.

(c) Frank Benschop 2026
SPDX-License-Identifier: GPL-3.0-or-later

GraXpert website: https://graxpert.com
GraXpert is (c) the GraXpert Development Team
GraXpert code licensed as GPL-3.0-or-later
Models licensed as CC-BY-NC-SA-4.0
"""

# Version History
# 1.0.0  Initial release

import os
import platform
import json
import shutil
import sys
import time

VERSION = "1.0.0"

if platform.system() != "Darwin" or platform.machine() != "arm64":
    print("This script is only for Apple Silicon Macs (M1, M2, M3, and later).")
    sys.exit(1)

import sirilpy as s

s.ensure_installed("appdirs", "packaging")

from appdirs import user_data_dir
from packaging.version import Version, InvalidVersion

s.ensure_installed("torch", version_constraints="==2.7.0")
s.ensure_installed("torchvision", version_constraints="==0.22.0")
s.ensure_installed("onnx2torch", "coremltools")

import torch
import coremltools as ct
from onnx2torch import convert

BATCH_SIZE = 8


def find_model_files():
    graxpert_dir = user_data_dir(appname="GraXpert")
    model_directories = {
        "denoise": os.path.join(graxpert_dir, "denoise-ai-models"),
        "deconvolution-stars": os.path.join(graxpert_dir, "deconvolution-stars-ai-models"),
        "deconvolution-object": os.path.join(graxpert_dir, "deconvolution-object-ai-models"),
    }
    models = []

    for operation, models_dir in model_directories.items():
        if not os.path.isdir(models_dir):
            continue

        for dirpath, _, filenames in os.walk(models_dir):
            if "model.onnx" not in filenames:
                continue

            onnx_file_path = os.path.join(dirpath, "model.onnx")
            version_dir = os.path.basename(dirpath)

            if operation == "denoise":
                try:
                    if Version(version_dir) < Version("3.0.0"):
                        continue
                except InvalidVersion:
                    print(f"Skipping denoise model with unrecognized version: {version_dir}")
                    continue

            models.append((operation, onnx_file_path))

    return sorted(models)


def convert_model(operation, onnx_file_path):
    base_path = os.path.splitext(onnx_file_path)[0]
    mlpackage_path = base_path + ".mlpackage"
    mlmodelc_path = base_path + ".mlmodelc"

    if os.path.isdir(mlmodelc_path):
        print(f"Skipping already converted model: {mlmodelc_path}")
        return

    print(f"\nConverting {operation} model: {onnx_file_path}")
    print("Converting ONNX to PyTorch...")
    pytorch_model = convert(onnx_file_path)
    pytorch_model.eval()

    if operation == "denoise":
        batch_dim = ct.RangeDim(lower_bound=1, upper_bound=32)
        dummy_input = torch.randn(BATCH_SIZE, 256, 256, 3)
        traced_model = torch.jit.trace(pytorch_model, dummy_input)
        coreml_inputs = [
            ct.TensorType(
                shape=(batch_dim, 256, 256, 3),
                name="input",
            )
        ]
    else:
        dummy_image = torch.randn(BATCH_SIZE, 1, 512, 512)
        version_dir = os.path.basename(os.path.dirname(onnx_file_path))

        if operation == "deconvolution-object" and version_dir == "1.0.0":
            class DeconvolutionModel(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, input, sigma, strength):
                    return self.model(input, sigma, strength)

            traced_model = torch.jit.trace(
                DeconvolutionModel(pytorch_model),
                (
                    dummy_image,
                    torch.randn(BATCH_SIZE, 1),
                    torch.randn(BATCH_SIZE, 1),
                ),
            )
            coreml_inputs = [
                ct.TensorType(shape=(BATCH_SIZE, 1, 512, 512), name="input"),
                ct.TensorType(shape=(BATCH_SIZE, 1), name="sigma"),
                ct.TensorType(shape=(BATCH_SIZE, 1), name="strenght"),
            ]
        else:
            class DeconvolutionModel(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, input, params):
                    return self.model(input, params)

            traced_model = torch.jit.trace(
                DeconvolutionModel(pytorch_model),
                (
                    dummy_image,
                    torch.randn(BATCH_SIZE, 2),
                ),
            )
            coreml_inputs = [
                ct.TensorType(shape=(BATCH_SIZE, 1, 512, 512), name="input"),
                ct.TensorType(shape=(BATCH_SIZE, 2), name="params"),
            ]

    print(f"Tracing and converting to CoreML ({operation})...")
    mlmodel = ct.convert(
        traced_model,
        inputs=coreml_inputs,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
    )

    if os.path.exists(mlpackage_path):
        shutil.rmtree(mlpackage_path)
    mlmodel.save(mlpackage_path)
    print(f"Saved mlpackage to: {mlpackage_path}")

    print("Precompiling to .mlmodelc...")
    compiled_temp_path = ct.utils.compile_model(mlpackage_path)

    if os.path.exists(mlmodelc_path):
        shutil.rmtree(mlmodelc_path)
    shutil.move(compiled_temp_path, mlmodelc_path)
    print(f"Precompile done! Saved to: {mlmodelc_path}")

    if operation != "denoise":
        runtime_metadata_path = base_path + ".coreml.json"
        with open(runtime_metadata_path, "w", encoding="utf-8") as file:
            json.dump({"fixed_batch_size": BATCH_SIZE}, file)

    shutil.rmtree(mlpackage_path)
    print(f"Removed intermediate mlpackage: {mlpackage_path}")


print(f"GraXpert ONNX to CoreML Converter v{VERSION}")
models = find_model_files()
if not models:
    print("No eligible ONNX models found.")
else:
    print(f"Found {len(models)} eligible ONNX model(s):")
    for operation, onnx_file_path in models:
        print(f"- {operation}: {onnx_file_path}")

    warning_lines = [
        "WARNING: CoreML model conversion can take a long time.",
        "Each model may take several minutes to convert and compile.",
        "Please keep this process running until it finishes.",
        "",
        "The conversion will log a lot of RED text.",
        "   This is normal and can be ignored.",
    ]
    warning_width = max(map(len, warning_lines)) + 4
    print("\n+" + "-" * (warning_width - 2) + "+")
    for line in warning_lines:
        print(f"| {line.ljust(warning_width - 4)} |")
    print("+" + "-" * (warning_width - 2) + "+\n")

    total_start = time.perf_counter()
    try:
        for operation, onnx_file_path in models:
            model_start = time.perf_counter()
            try:
                convert_model(operation, onnx_file_path)
            finally:
                elapsed = time.perf_counter() - model_start
                print(f"Model conversion time ({operation}, {onnx_file_path}): "
                      f"{elapsed:.1f} seconds")
    finally:
        total_elapsed = time.perf_counter() - total_start
        print(f"Total model conversion time: {total_elapsed:.1f} seconds")
