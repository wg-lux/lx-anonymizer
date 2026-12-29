# LX Anonymizer


[![Built with devenv](https://devenv.sh/assets/devenv-badge.svg)](https://devenv.sh)

LX Anonymizer is a comprehensive toolkit for de-identifying endoscopy frames and medical reports. It combines advanced OCR pipelines, spaCy-based NER, heuristic sanitizers, and report-specific rules to redact or pseudonymize sensitive information while preserving clinical context.

## Core Components

### ReportReader
Specialized for medical report anonymization with support for:
- **Multi-format processing**: PDFs and images with automatic OCR fallback
- **Advanced metadata extraction**: LLM-powered extraction using DeepSeek, MedLLaMA, or Llama3
- **Ensemble OCR**: Combines Tesseract and TrOCR for improved accuracy
- **PDF anonymization**: Creates blackened PDFs with sensitive regions automatically masked
- **Batch processing**: Handles multiple reports with comprehensive error handling

### FrameCleaner
Designed for real-time video frame anonymization featuring:
- **Hardware-accelerated processing**: NVIDIA NVENC support with CPU fallback
- **Streaming video processing**: Processes videos without full re-encoding when possible
- **Adaptive frame sampling**: Optimizes performance for long videos (>10,000 frames)
- **Multiple anonymization strategies**: Frame removal or mask overlay techniques
- **ROI-based masking**: Device-specific region masking for endoscopic equipment

## Default Return Format

LX Anonymizer will return a sensitive meta compliant dict when running either of the main client functions above.

## Highlights
- **End-to-end anonymization** of PDFs and video sequences using OCR, NER, and pseudonymization helpers.
- **Modular pipeline** that lets you choose between Tesseract, TrOCR, ensemble OCR, and multiple metadata extractors.
- **Hardware optimization** with NVENC acceleration for real-time video processing and streaming capabilities.
- **Human-in-the-loop ready** outputs: original/anonymized text side by side, metadata JSON, and validation artefacts.
- **Extensible ruleset** covering device-specific renderers, fuzzy name matching, and language-specific replacements.

## Requirements
- Python 3.12+
- Linux or macOS
- NVIDIA GPU recommended for real-time video anonymization (CUDA 12.x). CPU-only processing works but is slower.
- spaCy `de_core_news_sm` 3.8.0 for German NER is bundled with source and wheel
  installations; no separate model install is needed.
- Optional extras:
  - Torch vision/audio for video OCR workloads
  - local or remote LLM-backed metadata extraction

## Installation

### From Nix

The repository exposes flake packages and can be consumed directly from another
project's `devenv.yaml`:

```yaml
inputs:
  lx-anonymizer:
    url: github:wg-lux/lx-anonymizer
```

After adding the input, reference the package through your own `devenv.nix` or
flake outputs. You do not need to commit or publish local `result` or
`result-app` symlinks for this to work.

### From PyPI
```bash
pip install lx-anonymizer
```

The base package includes report, frame, image, and DICOM processing with
Tesseract OCR and the bundled spaCy model. Install extras for the workloads
that use them.

| Extra | Workload |
| --- | --- |
| `dev` | Type checking, linting, tests and local Zig builds |
| `cpu`, `gpu` | RapidOCR and PyTorch OCR models on the selected hardware |
| `training` | Train a PHI detector with Ultralytics and export ONNX |
| `legacy` | Flair NER and CRAFT detection with Hezar |

For example, use `pip install "lx-anonymizer[cpu]"` for the CPU model stack.
Exhaustive video OCR requires the RapidOCR backend from `cpu` or `gpu`.
The `cpu` and `gpu` extras are mutually exclusive in uv. They select one ONNX
runtime and route `torch` and `torchvision` to the corresponding wheel index.

### From source

```bash
git clone https://github.com/wg-lux/lx-anonymizer.git
cd lx-anonymizer
uv sync --extra dev
source .venv/bin/activate
uvx maturin develop --uv --locked
```

When upgrading an existing virtual environment that had both OpenCV wheels,
run `uv sync --extra dev --reinstall-package opencv-python-headless` once to
restore the shared `cv2` files after removing the GUI wheel.

Add `--extra cpu` or `--extra gpu` to the sync command for model execution.
On a disconnected development machine, populate the Cargo cache with
`cargo fetch --locked` while online, then use `maturin develop --offline --locked`.
Build from a checkout containing the workspace member manifests alongside their
Rust sources.

### Nix development shell
```bash
direnv allow
nix develop
```
This loads GPU, OCR, and tooling dependencies declared in `devenv.nix`.

## Packaging

### Python package

The root `pyproject.toml` and `Cargo.toml` define one Maturin project.
Every wheel ships the required `lx_anonymizer._lx_anonymizer_native` extension
and its generated type stub. Python code imports it through `lx_anonymizer._native`.
Installing a matching wheel requires no Rust toolchain.

Source installs require Rust and Cargo. The source distribution includes the
locked workspace, PyO3 bindings in `rust/lx-anonymizer-native/src` and domain
crates in `rust/crates`. See the [binding guide](rust/README.md).

To check both artifacts locally from the repository root:

```bash
artifacts=$(mktemp -d)
uv build --out-dir "$artifacts"
python scripts/audit_distribution.py "$artifacts"/*.whl "$artifacts"/*.tar.gz
```

For a local Linux build with Zig on Nix, use `uv sync --extra dev` and
`uv run --extra dev make pypi-wheel PYPI_COMPATIBILITY=manylinux_2_34`.
CI uses a manylinux build image for published Linux wheels.

### Nix packages

The base CLI package includes the extension. The flake retains
`lx-anonymizer-with-native` as an alias:

```bash
nix build .#lx-anonymizer
nix build .#lx-anonymizer-with-native
```

Those commands create local `./result` symlinks for inspection on your machine.
They are build outputs, not repository contents, and should remain uncommitted.

### Release guidance

- Use `uv build --sdist` and `uv run python scripts/audit_distribution.py dist/*.tar.gz` to validate the source distribution locally.
- Use GitHub Actions to build release wheels with `maturin`.
- Use `nix build .#lx-anonymizer` or `nix build .#lx-anonymizer-with-native` to validate flake packaging.
- Do not commit `result` or `result-app`.
- Configure PyPI trusted publishing before the first tagged release.
- Prefer a TestPyPI dry run before the first production PyPI publication.

### Release workflow

The [release workflow](.github/workflows/publish.yml) builds wheels for Linux
x86-64 and ARM64, Intel and Apple Silicon macOS, and one source distribution.
The wheels use the CPython 3.12 stable ABI. Each platform installs its wheel
and checks the native extension and bundled German named-entity model.
CI runs the same builds on every change, except Apple Silicon macOS: GitHub often
has no free runner for it. A release is not published without that wheel.

Dispatch the workflow with the version field blank for a build-only run.
Push a `vX.Y.Z` tag matching `pyproject.toml` to publish the complete set.
A dispatch with a version bumps and tags the selected branch, then builds
and publishes that commit in the same run. Configure PyPI Trusted Publishing
for `publish.yml` and the `pypi` environment.

If a tagged build failed before publication, confirm that the original run
has stopped and the version is absent from PyPI. Dispatch Release from
`main` with the same version and the full tagged commit SHA in
`retry_commit`. The workflow checks the tag against that SHA and the history
of `main`, then rebuilds and tests every distribution without moving the tag.

## Configuration

Settings are loaded from environment variables and an optional `.env` file. See
[`SETTINGS.md`](SETTINGS.md) for the complete reference and example
configuration. The [documentation index](docs/README.md) links to the developer,
operations, contract, and evaluation guides.

## Model downloads
The default German spaCy model, `de_core_news_sm` 3.8.0, ships as package data.
It loads directly from the installed package and works offline, including after
`uv sync` or a fresh wheel install. A missing or corrupt bundled model raises an
error requiring package reinstallation; it never triggers a download or a blank
NER pipeline. The upstream MIT license, source attribution and file checksums
are retained under `lx_anonymizer/resources/spacy/`.

`LX_ANONYMIZER_SPACY_MODEL` still selects an external custom model. Install custom
models during environment provisioning. Automatic downloading is disabled by
default; the existing `LX_ANONYMIZER_SPACY_AUTO_DOWNLOAD=1` opt-in applies only to
external models. Clinical/strict deployments reject missing custom models;
nonclinical custom-model configurations retain the documented blank fallback.
See `feature-tracking/SpacyModelPackaging.yml` for the packaging contract.

Start a compatible LLM server exposing either an OpenAI-compatible API or Ollama:
```bash
# Default local Gemma 4 setup used for OCR and text recognition
bash scripts/provision_ollama_gemma4.sh
# In a devenv shell, the equivalent task is:
devenv tasks run ollama:provision-gemma4

# Alternative high-throughput setup
vllm serve Qwen/Qwen3.5-9B --port 8000
```
Caution: This is only recommended on devices with sufficient gpu capabilities

The EAST detector now downloads on first use, not on import. TrOCR and other optional OCR assets download only when those paths are exercised. For air-gapped deployments, pre-seed the required model files before running the relevant pipeline steps.

## Quickstart

### CLI Usage

Install the package, then use `lx-anonymizer --help` as the single command
index. Every workflow has its own help page:

```bash
# List all image, report, evaluation, dataset, export, and training commands
lx-anonymizer --help

# Show options for one workflow without importing or running the pipeline
lx-anonymizer report --help
lx-anonymizer evaluate-midi-b --help
```

#### Image / PDF Pixel Pipeline

```bash
# Process a single image or PDF
lx-anonymizer image frame.png

# Use a custom EAST model and device profile
lx-anonymizer image frame.png \
  --east /models/frozen_east_text_detection.pb \
  --device olympus_cv_1500

# Return validation metadata in addition to the output path
lx-anonymizer image report.pdf --validation

# The historical spelling remains available
lx-anonymizer -i frame.png
```

#### Report Pipeline

The report command validates the source snapshot and writes one unpublished PDF
candidate to an attempt-owned directory. Its standard output is one JSON object,
which can be consumed directly by shell tooling.

```bash
lx-anonymizer report report.pdf \
  --output-directory ./attempt-output \
  --no-llm

# Optional extraction modes and a caller-supplied attempt identity
lx-anonymizer report report.pdf \
  --output-directory ./attempt-output \
  --attempt-id 12345678-1234-5678-1234-567812345678 \
  --ensemble \
  --llm
```

The output directory may be new or existing, but the generated attempt artifact
must not already exist. A new UUID is generated when `--attempt-id` is omitted.

#### Evaluation, Export, Dataset, and Training Tools

The previously separate console scripts are also available as subcommands:

```bash
lx-anonymizer evaluate-midi-b --help
lx-anonymizer export-dicom --help
lx-anonymizer generate-phi-data --help
lx-anonymizer generate-endoscopy-stickers --help
lx-anonymizer generate-midi-b-phi-data --help
lx-anonymizer generate-radphi-data --help
lx-anonymizer train-phi --help
```

The historical `lx-anonymizer-evaluate-midi-b`,
`lx-anonymizer-export-dicom`, `lx-anonymizer-generate-*`, and
`lx-anonymizer-train-phi` executables remain as compatibility aliases.
`python -m lx_anonymizer.cli` provides the same command interface.

Video import is deliberately not exposed as a standalone production shell
workflow. `endoreg-db` owns durable attempts, leases, encrypted staging,
validation, and publication; it creates one `FrameCleaner` per attempt and uses
the Python API described below.

### Python API

The three central strands use the same shape: construct a typed request, then
call `processor.process(request)` to receive a typed result with an
`artifact_path`. The historical `main(...)`, `clean_video(...)`, and
`process_report(...)` methods remain compatibility wrappers.

#### Image/PDF API

```python
from pathlib import Path

from lx_anonymizer import ImageAnonymizer
from lx_anonymizer.processing_contracts import ImageAnonymizationRequest

attempt_directory = Path("/path/to/image-attempt")
attempt_directory.mkdir(parents=True)
result = ImageAnonymizer().process(
    ImageAnonymizationRequest(
        source_path=Path("/path/to/image.png"),
        output_directory=attempt_directory,
    )
)
print(result.artifact_path, result.metadata)
```

#### ReportReader API
```python
import hashlib
from pathlib import Path
from uuid import uuid4

from lx_anonymizer import ReportReader
from lx_anonymizer.report_contracts import (
    ReportAnonymizationOptions,
    ReportAnonymizationRequest,
)

source_path = Path("/path/to/report.pdf")
source_bytes = source_path.read_bytes()
attempt_directory = Path("/path/to/attempt")
attempt_directory.mkdir(parents=True)

request = ReportAnonymizationRequest(
    attempt_id=uuid4(),
    source_path=source_path,
    source_sha256=hashlib.sha256(source_bytes).hexdigest(),
    source_size_bytes=len(source_bytes),
    output_directory=attempt_directory,
    options=ReportAnonymizationOptions(use_ensemble=True, use_llm=True),
)

reader = ReportReader(locale="de_DE")
result = reader.process(request)
print(result.artifact_path, result.artifact_sha256)

# Advanced processing with region cropping
original, anonymized, meta, cropped_regions, anonymized_pdf = reader.process_report_with_cropping(
    pdf_path="/path/to/report.pdf",
    crop_output_dir="/path/to/cropped_regions",
    crop_sensitive_regions=True,
    use_llm=True
)
```

`ReportReader` is the canonical report-oriented entry point for immutable PDF
snapshots.

`ReportReader(...)` constructor:
- `report_root_path`: optional base path for report assets.
- `locale`: Faker locale for pseudonymized replacements.
- `employee_first_names` / `employee_last_names`: optional replacement pools.
- `flags`: optional parsing markers merged with `DEFAULT_SETTINGS["flags"]`.
- `text_date_format`: output format used for anonymized date text.

`process(...)` (and its compatibility alias `process_report(...)`) accepts one strictly validated
`ReportAnonymizationRequest`. The caller supplies the immutable source identity,
an attempt-owned output directory, and processing options. The method always
creates and validates an anonymized PDF without choosing a canonical publication
path.

It returns a frozen `ReportAnonymizationResult` containing original and
anonymized text, typed sensitive metadata, the attempt-local artifact path,
artifact size and SHA-256, structural PDF validation, and anonymizer provenance.

`process_report_with_cropping(...)` is a separate diagnostic helper with:
- `crop_output_dir`: where cropped sensitive regions are written.
- `crop_sensitive_regions`: enable or disable crop extraction.
- `anonymization_output_dir`: output directory for the crop-based anonymized PDF.

`process_report_with_cropping(...)` returns:
- `original_text`
- `anonymized_text`
- `report_meta`
- `cropped_regions_info`: mapping of cropped sensitive regions.
- `anonymized_pdf_path`: `Path | None`

#### FrameCleaner API
```python
from fractions import Fraction
from pathlib import Path

from lx_anonymizer.frame_cleaner import FrameCleaner
from lx_anonymizer.processing_contracts import VideoAnonymizationRequest

result = FrameCleaner(use_llm=True).process(
    VideoAnonymizationRequest(
        source_path=Path("endoscopy.mp4"),
        output_path=Path("attempt/candidate.mp4"),
        source_frame_rate=Fraction(25, 1),
        endoscope_image_roi={"x": 550, "y": 0, "width": 1350, "height": 1080},
        endoscope_data_roi_nested={
            "patient_info": {"x": 10, "y": 10, "width": 300, "height": 50}
        },
        technique="mask_overlay",
    )
)
print(result.artifact_path, result.metadata)
```

`FrameCleaner` is the video-oriented entry point for endoscopy footage and
frame-level overlays.

`FrameCleaner(...)` constructor:
- `use_llm`: enables provider-backed batch metadata enrichment when available.
- `use_minicpm` and `minicpm_config`: reserved for optional OCR backends.

`clean_video(...)` parameters:
- `video_path`: input video file.
- `endoscope_image_roi`: flat ROI dict for the visible endoscope image, typically with `x`, `y`, `width`, `height`.
- `endoscope_data_roi_nested`: nested ROI mapping for text-bearing overlay regions such as patient info blocks.
- `output_path`: optional explicit output path.
- `technique`: one of `mask_overlay`, `remove_frames`, or `extract_only`.
- `device`: device profile name, defaulting to `olympus_cv_1500`.

`clean_video(...)` behavior by technique:
- `mask_overlay`: preserves the timeline and overlays masks onto sensitive regions.
- `remove_frames`: drops sensitive frames and rewrites the stream.
- `extract_only`: does metadata extraction without producing a masked/removal-focused anonymization pass.

`clean_video(...)` returns:
- `output_video_path`: resulting video path. With `extract_only`, this is still the path chosen for the run.
- `sensitive_meta`: accumulated metadata dictionary extracted from sampled frames.

#### Retraining and using the region detector

Training is included in the standard installation. Its typed result creates the
checksum-pinned runtime configuration accepted by every strand:

```python
from pathlib import Path

from lx_anonymizer import ImageAnonymizer, ReportReader
from lx_anonymizer.frame_cleaner import FrameCleaner
from lx_anonymizer.text_detection.phi_region_detector import CustomPhiRegionDetector
from lx_anonymizer.text_detection.phi_region_detector_training import (
    PhiRegionDetectorTrainingConfig,
    train_phi_region_detector,
)

training = train_phi_region_detector(
    PhiRegionDetectorTrainingConfig(
        dataset_yaml=Path("datasets/phi/data.yaml"),
        output_dir=Path("runs/phi"),
    )
)
detector = CustomPhiRegionDetector(training.detector_config(required=True))

image_processor = ImageAnonymizer(region_detector=detector)
video_processor = FrameCleaner(region_detector=detector)
report_processor = ReportReader(region_detector=detector)
```

ROI guidance:
- Use `endoscope_image_roi` for the main picture area that may need masking.
- Use `endoscope_data_roi_nested` for device-specific overlay fields.
- The helper stack normalizes common ROI key variants, but using `x`, `y`, `width`, `height` directly is the least ambiguous form.

See [`tests/test_report_reader_init.py`](tests/test_report_reader_init.py) and [`tests/test_frame_cleaner.py`](tests/test_frame_cleaner.py) for concrete usage patterns.

The entry points have dedicated packages: `frame_cleaner/` contains `cleaner.py`
and the video helpers in `video.py`; `report_reader/` contains `reader.py`,
`extraction.py`, and `settings.py`. Existing processor imports remain supported.
Import each processor and its request/result types from its package and call
`process(request)` for the typed application boundary. Report attempt contracts
and both metadata schemas use the canonical `lx_dtypes` models; video invocation
validation remains in `processing_contracts.py`. Internal helper imports now use
the package paths above. Construct one `FrameCleaner` per attempt; outputs remain
unpublished candidates owned by the calling application.

## Advanced Features

### ReportReader Capabilities
- **Intelligent OCR Fallback**: Automatically switches to OCR when PDF text extraction yields poor results
- **Multi-LLM Support**: DeepSeek, MedLLaMA, and Llama3 integration for enhanced medical entity extraction
- **Ensemble OCR**: Combines multiple OCR engines (Tesseract + TrOCR) for improved accuracy
- **PDF Anonymization**: Creates masked PDFs with sensitive regions automatically blackened
- **Batch Processing**: Processes multiple reports with error recovery and progress tracking
- **Metadata Validation**: Cross-validates extracted information using multiple extraction methods

### FrameCleaner Capabilities
- **Adaptive Sampling**: Automatically samples frames for long videos (>10,000 frames) to optimize performance
- **Hardware Acceleration**: NVIDIA NVENC support with automatic CPU fallback for unsupported systems
- **Streaming Processing**: Uses FFmpeg streaming and named pipes to minimize memory usage and processing time
- **ROI-based Processing**: Device-specific region configurations for endoscopic equipment (Olympus CV-1500, etc.)
- **Multiple Anonymization Strategies**:
  - **Mask Overlay**: Blacks out sensitive regions while preserving video timeline
  - **Frame Removal**: Completely removes sensitive frames from the video stream
- **Quality Optimization**: Automatic pixel format conversion and codec selection for minimal quality loss

### Performance Optimizations
- **Stream Copy Operations**: Avoids re-encoding when possible, using FFmpeg's `-c copy` for maximum speed
- **Named Pipe Support**: In-memory video streaming for frame removal operations
- **Batch Metadata Extraction**: Processes multiple frames simultaneously for improved efficiency
- **Hardware Detection**: Automatically detects and uses available hardware acceleration (NVENC, QuickSync)

## Data directories
By default, outputs live in `~/etc/lx-anonymizer/{data,temp}`. Adjust them in
[`lx_anonymizer/setup/directory_setup.py`](lx_anonymizer/setup/directory_setup.py).
Clean `temp` regularly to avoid large intermediate artefacts.

## Development workflow

The shortest supported validation path is:

```bash
uv sync --extra dev --extra cpu
.devenv/state/venv/bin/pyright
uv run pytest -m "not gpu"
uv run flake8
```

Use `scripts/run_checks.sh` for the repository's full local check sequence. GPU
and LLM tests are opt-in (`-m gpu` and `-m llm`). See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the contributor workflow and
[`docs/README.md`](docs/README.md) for the detailed developer contracts.

## Testing Medical Workflows
- **ReportReader**: Test with sample medical PDFs in German and English
- **FrameCleaner**: Validate with endoscopic video files (MP4, AVI formats supported)
- **Integration**: Use `example_anonymize_pdf.py` for end-to-end testing scenarios

## Project status

LX Anonymizer is beta software for research and production integration work. It
must not be treated as a guarantee that every sensitive element has been
removed. Review the output and validate it for the intended clinical or
secondary-use workflow before release. Current work is tracked in the
repository's feature-tracking YAML files and in dated evaluation records under
[`docs/`](docs/).

## Contributing
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution guidelines, testing instructions, and communication channels.

## License
Released under the [MIT License](LICENSE).

## Contact
Questions? Email lux@coloreg.de .
