# Rust port plan: inventory and phased migration

Status: the Python entry points now use Rust for per-invocation video and
report state, media process ownership and planning, pixel kernels, PHI text
processing, and DICOM de-identification. The sections below preserve the original
inventory. The Python entry points, generated extension stub, and concurrency
contracts describe the current behavior.

## Goal and decision rule

Over time, Python code in `lx_anonymizer` that does not need to be Python should
move into the existing PyO3 crate (`rust/lx-anonymizer-native`, built by
maturin from the root `Cargo.toml`). Python stays only for:

1. **`ai-call`**: code that loads or invokes a model or model library directly.
   This covers torch, transformers, spaCy, flair, ultralytics/YOLO, CRAFT
   (hezar), EAST through `cv2.dnn`, RapidOCR/ONNX Runtime, tesserocr/pytesseract,
   Donut/TrOCR and the LLM provider clients. It also covers the model process
   supervisor that owns those workers.
2. **`django-boundary`**: the typed shapes that `endoreg-db` (the Django host)
   imports and persists. The package itself is compute-only: no module imports
   Django (checked with `grep -rl django lx_anonymizer`, no matches). The
   boundary is therefore just the Pydantic or dataclass contracts that
   endoreg-db consumes. Those are `sensitive_meta_interface.py`,
   `processing_contracts.py`, `report_contracts.py` and the `VideoExecutionHooks`
   part of `runtime_types.py`, all built on `lx_dtypes`.

All other code becomes `port` **only when Rust gives a concrete memory-safety or
type-safety benefit**. Examples are per-frame pixel buffers, box geometry,
masking arithmetic, OCR text normalization, regex PHI detection, DICOM tag
rewriting, ownership of FFmpeg processes, pipes and temporary directories,
parsing of untrusted input, and hot loops. Thin orchestration around AI calls,
offline research, evaluation and training tools, and trivial glue are
`keep-python`. Unused code is `delete-candidate`.

Classification values:

| Value | Meaning |
| --- | --- |
| `ai-call` | Directly loads or invokes a model or model library; stays Python. |
| `django-boundary` | Typed contract shape consumed by endoreg-db; stays Python (Pydantic on `lx_dtypes`). |
| `port` | Moves to Rust; the reason names the memory- or type-safety benefit. |
| `split` | Mixed; names which functions are AI or boundary and which are portable. |
| `keep-python` | No AI call, but Rust gives no meaningful safety or memory benefit (reason given). |
| `delete-candidate` | No importer in the package, `cli.py`, `pyproject.toml` entry points, tests or endoreg-db (evidence given). |

### How importers were checked

An AST import graph of all 114 package files was built, including relative
imports. Importers were collected from `lx_anonymizer/`, `tests/` and
`scripts/`. The checks also covered `[project.scripts]` in `pyproject.toml`,
string or `importlib` references (`cli.py`, `tests/test_imports.py`,
`tests/test_module.py`), and a read-only scan of
`/home/admin/endoreg-db/endoreg_db` and its tests for `lx_anonymizer` imports.

Endoreg-db imports these public symbols. Their Python facades must survive
every phase: `FrameCleaner`, `FrameCleanerQualityProfile`,
`runtime_types.VideoExecutionHooks`, `processing_contracts.ModelExecutionSummary`,
`sensitive_meta_interface`, `report_contracts`, `report_reader.ReportReader` /
`report_reader.reader`, `model_loading.ModelBlock` / `ModelChain`,
`config.settings`, `ner.spacy_extractor.SpacyModelManager` /
`PatientDataExtractor`, `ner.bundled_spacy.load_bundled_german_model`,
`ocr.ocr_frame.FrameOCR`, `ocr.tessdata.get_tessdata_path`,
`anonymization.masking.MaskApplication` / `MaskMode`,
`anonymization.detector_video_masking`, `video_processing.video_encoder.VideoEncoder`,
`video_processing.video_utils`, `text_detection.phi_region_detector_training`,
`frame_cleaner.cleaner.detect_phi_regions` and
`_native.require_native_capabilities`.

## 1. Package inventory (`lx_anonymizer/`, 114 files, 34,888 lines)

"Native today" lists functions already in `rust/lx-anonymizer-native/src/lib.rs`
(544 lines, 16 Python functions).

### Top-level modules

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `__init__.py` | 34 | keep-python | Lazy package exports. | – | – |
| `_model_supervisor.py` | 162 | ai-call | Private subprocess supervisor for model workers (process groups, sockets); it owns Python model interpreters, so Rust adds nothing. | stdlib | – |
| `_native.py` | 43 | keep-python | Loader and capability gate for the extension; endoreg-db calls `require_native_capabilities`. Becomes the typed import site in phase 1. | – | consumes `native_capabilities` |
| `asessment.py` | 132 | delete-candidate | One-off gold vs. prediction scorer with its own `main`; no importer anywhere (package, tests, scripts, pyproject, endoreg-db). | rapidfuzz, lx_dtypes | – |
| `cli.py` | 339 | keep-python | argparse CLI glue (`[project.scripts] lx-anonymizer`). | – | – |
| `config.py` | 163 | keep-python | pydantic-settings environment boundary, already typed; endoreg-db imports `config.settings`. | pydantic-settings | – |
| `dicom_anonymization.py` | 912 | split | **port:** `StablePseudonymRegistry` (HMAC digests, UID and patient mapping, date shift), `_sanitize_dataset` tag rules, `_should_map_uid`, `_map_uid_value`, `_shift_date_text`/`_shift_datetime_text`, `_normalize_grayscale`/`_normalize_color`/`_black_pixel_value`/`_replace_pixel_data` (pixel buffers), `_read_mapping_csv`/`_write_mapping_csv`/`_csv_cell`/`_validate_one_to_one` (untrusted CSV), `_assert_value_absent`. **keep:** pydicom dataset I/O, `_build_detector` and the detector call in `_mask_pixels` (ai-call), `build_parser`/`main` (pyproject `lx-anonymizer-export-dicom`). | pydicom, numpy, PIL | `fill_boxes` input only (Python) |
| `main_with_reassembly.py` | 286 | keep-python | Legacy image-strand CLI orchestration around OCR, EAST, CRAFT and LLM. | lx_dtypes | – |
| `metrics_provenance.py` | 101 | keep-python | Small Pydantic provenance summaries; no hot loop. | pydantic | – |
| `model_adapters.py` | 263 | ai-call | `ModelBlock` factories for the OCR, vision and metadata models. | PIL, lx_dtypes | – |
| `model_loading.py` | 362 | ai-call | `ModelChain` deadlines and fallback runner (endoreg-db imports it). | stdlib | – |
| `model_service.py` | 314 | ai-call | torch/transformers Phi and TrOCR loader. | torch, transformers | – |
| `paper_metrics.py` | 560 | keep-python | Paper evaluation metric shaping (Pydantic), imported at runtime by `cleaner.py` and `reader.py`; aggregation over few records, no safety gain. | pydantic | – |
| `pipeline_manager.py` | 709 | keep-python | Legacy image-strand orchestration (EAST, CRAFT, Tesseract, flair, spaCy, LLM); its geometry already lives in `box_operations`. | cv2, PIL, pymupdf | uses box ops and fuzzy match |
| `processing_contracts.py` | 245 | django-boundary | Pydantic request and result models (`ModelExecutionSummary` is imported by endoreg-db). | pydantic, lx_dtypes | – |
| `regex_patterns.py` | 159 | port | Single source of PHI and overlay regexes. Compiling them once in Rust gives one typed matcher per pattern and removes drift with the copies in `lib.rs`. Python constants stay as re-exports until every consumer is migrated. | – | partial copies (`time_re`, `date_re`, `case_re`, `compact_code_re`, `device_re`, `ratio_re`, `normalize_filter_re`) |
| `report_contracts.py` | 77 | django-boundary | Report exception taxonomy that endoreg-db catches. | lx_dtypes | – |
| `runtime_types.py` | 93 | django-boundary | `VideoExecutionHooks` (endoreg-db host hooks) plus the shared aliases `Box`, `ImageArray`, `PixelArray` and `OcrResult`, which the PyO3 stubs must match. | numpy | – |
| `sensitive_meta_interface.py` | 157 | django-boundary | `SensitiveMeta` over `lx_dtypes`; the standardized output. | pydantic, lx_dtypes | – |
| `settings.py` | 3 | keep-python | Compatibility alias for `config.settings` (tests import it). | – | – |
| `system_dependencies.py` | 136 | keep-python | CLI dependency check (FFmpeg, Tesseract, provider reachability). | pydantic, requests | – |

### `anonymization/`

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `anonymization/__init__.py` | 0 | keep-python | Package marker. | – | – |
| `anonymization/anonymizer.py` | 490 | ai-call | PDF page redaction driven by EAST, tesserocr and the PHI detector; geometry is delegated to `box_operations`, and pymupdf drawing has no Rust equivalent worth adopting. | PIL, pymupdf | via box ops |
| `anonymization/blur.py` | 102 | keep-python | `cv2.GaussianBlur` over boxes, used only by legacy `pipeline_manager`; port only if the legacy strand is kept. | cv2, numpy | – |
| `anonymization/detector_video_masking.py` | 180 | split | **ai-call:** detector inference per frame (`_mask_frames` detector part). **port:** the box fill on each frame (shares `fill_boxes`) and `_finalize_video_only` (FFmpeg remux ownership). Endoreg-db imports the facade. | PIL, cv2 | – |
| `anonymization/masking.py` | 621 | port | FFmpeg mask filter building (`_build_video_filter`, `_align_region_for_crop`, `_resolve_mask_region`, `_canonicalize_mask_config`), `_verify_output_dimensions`, `backfill_preserved_dimensions` and streaming process ownership. Benefits: typed region arithmetic and deterministic process and file cleanup. Endoreg-db keeps the `MaskApplication` and `MaskMode` facade. | lx_dtypes | – |
| `anonymization/sensitive_region_cropper.py` | 662 | split | **ai-call:** spaCy and OCR detection in `detect_sensitive_regions` / `_find_patient_data_regions`, plus pymupdf drawing. **port:** `_enclosing_box`, `_create_bounding_boxes_recursive`, `_create_bounding_box`, `_merge_nearby_regions`, `_regions_should_merge`, `_find_word_boxes_for_text_span` (geometry and span matching). | PIL, pymupdf, lx_dtypes | – |
| `anonymization/text_anonymizer.py` | 356 | split | **port:** `replace_umlauts`, `remove_titles`, `cutoff_leading_text`/`cutoff_trailing_text`, `replace_employee_names`, `_compile_name_patterns`, `_safe_sub_all`, `_preserve_case_like`, `_shift_date_iso`, `_date_string_variants`, and the substitution core of `anonymize_text` (regex PHI replacement, where a miss leaks identity). **keep:** `_seeded_faker` surrogate generation (Faker), passed in as surrogate strings; `replace_large_numbers` random digits (seeded in Python, or ported with a deterministic RNG). | faker, lx_dtypes | – |

### `frame_cleaner/` (video entry point; governed by the video concurrency contract)

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `frame_cleaner/__init__.py` | 26 | keep-python | Public facade (`FrameCleaner`, imported by endoreg-db). | – | – |
| `frame_cleaner/cleaner.py` | 1998 | split | **ai-call / orchestration (keep):** `_init_llm_pipeline`, `_exhaustive_frame_ocr`, `_detect_phi_regions_for_frame`, `_metadata_for_ocr_text`, `_unified_metadata_extract`, `extract_metadata`, `_extract_enriched_metadata_batch`, `_extract_llm_candidate`, `_first_valid_llm_candidate`, `_ensure_batch_llm_components`, `_model_chains`, `_model_execution_summary`. **port (last phase, as a typed invocation object):** `FrameCleanerSamplingProfile.__post_init__` / `from_quality_profile`, `_target_sample_count`, `_validate_video_invocation` (untrusted paths, output collision), `_build_frame_observation`, `_observation_source_tags`, `_frame_is_sensitive`, `_select_llm_video_text_candidates` / `_llm_candidate_value_is_valid` / `_validate_llm_metadata_candidate` (bounded retention), `_metadata_has_signal`, `_build_final_video_meta`, `_resolve_ocr_roi` / `_sticker_roi`, `_analysis_frame`, `_merge_sticker_ocr`. | cv2, PIL, numpy, lx_dtypes | – |
| `frame_cleaner/frame_screening.py` | 165 | port | Per-frame pixel buffers in a hot loop (every frame in exhaustive mode): `mucosa_fraction`, `is_inside_body`, `overlay_pixels`, `overlay_changed`, `screen_frame`. Rust avoids numpy temporaries and checks ROI bounds. | cv2, numpy | – |
| `frame_cleaner/sticker_detection.py` | 131 | port | Pixel masks: `white_mask`, `score_sticker`, `_enclosed_print_pixels` (HSV, 5x5 morphological open, 8-connected components, external contours). Stays local to lx-anonymizer (no lx_dtypes or endoreg-db export). | cv2, numpy | – |
| `frame_cleaner/video.py` | 536 | split | **port:** FFmpeg process, pipe and filter-script ownership (`_start_filter_process`, `_run_checked`, `_wait_checked`, `_terminate_filter_process`, `_remove_frames_via_named_pipe`, `_remove_frames_direct`, `_remove_frames_cpu_fallback`, the `*_cmd` builders, `_write_filter_script`, `_cleanup_filter_scripts`, `_build_frame_removal_plan`, `_verify_video_output`, `_validate_roi`). **keep for now:** `_iter_video` (`cv2.VideoCapture` decode that feeds OCR), until a Rust rawvideo pipe decoder is proven frame-exact against the host's frame-count checks. | cv2, numpy, lx_dtypes | – |

### `video_processing/` (governed by the video concurrency contract)

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `video_processing/__init__.py` | 0 | keep-python | Package marker. | – | – |
| `video_processing/analysis_budget.py` | 103 | port | Pure, typed budget arithmetic: `metadata_probe_frames`, `validate_analysis_budget`, `check_analysis_budget` (validated finite floats). | – | – |
| `video_processing/ffmpeg_filters.py` | 102 | port | Builds FFmpeg filter expressions from frame indices (`build_frame_drop_filters`, `frame_ranges`, `validated_frame_rate`). A typed builder rules out malformed or injected filter text. | – | – |
| `video_processing/video_encoder.py` | 163 | port | Encoder command building and the NVENC probe subprocess (`_detect_nvenc_support`, `build_encoder_cmd`). Endoreg-db keeps the `VideoEncoder` facade. | stdlib | – |
| `video_processing/video_processing_service.py` | 144 | delete-candidate | No importer in the package, tests, scripts or endoreg-db, yet listed as an entry point in `video_processing/structure.yml`. Deleting it requires a manifest update. | lx_dtypes | – |
| `video_processing/video_processor.py` | 297 | port | FFmpeg process lifecycle (`stream_copy_video`, `_stream_copy_with_pixel_conversion`, `mask_video`, `remove_frames_streaming`, `extract_frames`): one owner, bounded waits, kill and reap, and partial-output cleanup. | lx_dtypes | – |
| `video_processing/video_utils.py` | 296 | port | Untrusted ffprobe JSON parsing (`detect_video_format`, `detect_video_frame_rate`, `detect_video_time_base`, `parse_frame_rate`, `_coerce_*`), `named_pipe` FIFO ownership, `can_use_stream_copy`, `timestamp_preserving_output_args`. Endoreg-db imports the module. | lx_dtypes | – |

### `ocr/`

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `ocr/__init__.py` | 0 | keep-python | Package marker. | – | – |
| `ocr/medical_pytesseract.py` | 855 | delete-candidate | No package, CLI, pyproject or endoreg-db importer; imported only by `tests/test_medical_pytesseract.py` and `tests/test_tesseract_column_types.py`. Delete with those tests after owner sign-off. Its text cleanup uses lookbehind and backreferences. | pytesseract, cv2, PIL | – |
| `ocr/ocr.py` | 602 | ai-call | Tesseract, tesserocr, TrOCR and CRAFT calls for report pages. | pytesseract, tesserocr, torch, transformers | uses box ops |
| `ocr/ocr_GOT.py` | 80 | delete-candidate | No importer anywhere (GOT-OCR research loader). | torch, transformers | – |
| `ocr/ocr_diagnostic.py` | 518 | delete-candidate | No importer; `tests/test_ocr_diagnostic_simple.py` does not import it (only the name matches). | pytesseract, pandas, cv2 | – |
| `ocr/ocr_donut.py` | 495 | ai-call | Donut model. | torch, transformers | – |
| `ocr/ocr_ensemble.py` | 427 | ai-call | Tesseract + TrOCR + Donut ensemble; the selection logic is thin and tied to model outputs. | pytesseract, spellchecker, PIL | – |
| `ocr/ocr_frame.py` | 1053 | split | **ai-call:** `_ensure_rapidocr_engine`, `_new_rapidocr_engine`, `_run_rapidocr`, `_extract_text_rapidocr`, `_extract_text_pytesseract`, `_ocr_with_tesserocr`, `_extract_text_ollama`, `extract_text_*`. **port:** `_normalize_roi_input`, `_crop_frame`, `_validate_roi`, `_preprocess_frame`, `_parse_rapidocr_result` / `_rapidocr_entry` / `_normalize_confidence` / `_float_or_none` (untrusted model output parsing), `_is_valid_ocr_text`. Endoreg-db keeps `FrameOCR`. | rapidocr, onnxruntime, pytesseract, cv2 | indirect (`ocr_frame_tesserocr` helpers) |
| `ocr/ocr_frame_enhanced.py` | 431 | delete-candidate | No importer anywhere. | pytesseract, cv2 | – |
| `ocr/ocr_frame_tesserocr.py` | 813 | split | **ai-call:** `TesseOCRFrameProcessor._initialize_api`, `_configure_api_common`, `_ocr_processed_image`, `extract_text_from_frame*`. **port:** `_py_is_gibberish`, `_py_gibberish_score`, `_py_looks_structured_overlay_text`, `_py_normalize_ocr_text`, `_py_candidate_rank` (already native; Python duplicates to delete), `_choose_psm_for_box`, `_choose_whitelist_for_box`, `_preprocess_to_gray`, `_detect_text_regions`. | tesserocr (lazy), cv2, PIL | `is_gibberish`, `gibberish_score`, `looks_structured_overlay_text`, `normalize_ocr_text`, `candidate_rank` |
| `ocr/ocr_multi_scale.py` | 337 | delete-candidate | No package importer; only `tests/test_tesseract_column_types.py`. | pytesseract, cv2 | – |
| `ocr/ocr_preprocessing.py` | 272 | split | **port:** `expand_roi` (a duplicate of `region_detector.expand_roi`; merge both). **keep:** `adaptive_threshold`, `preprocess_image`, `optimize_image_for_medical_text`, `detect_table_structure`, `preprocess_for_handwriting`. These are thin cv2/PIL kernels whose output goes straight into Tesseract; a Rust reimplementation risks OCR recall drift with no boundary benefit. | cv2, PIL, numpy | – |
| `ocr/ocr_tesserocr.py` | 297 | ai-call | tesserocr page OCR. | tesserocr, PIL | – |
| `ocr/tessdata.py` | 83 | keep-python | tessdata path resolution (endoreg-db imports `get_tessdata_path`). | – | – |

### `ner/`, `nlp/`, `llm/`

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `ner/__init__.py` | 0 | keep-python | Package marker. | – | – |
| `ner/bundled_spacy.py` | 38 | ai-call | Loads the bundled spaCy model (endoreg-db imports it). | spacy | – |
| `ner/determine_gender.py` | 29 | keep-python | Thin wrapper over the `gender_guesser` dictionary; no safety gain. | gender_guesser | – |
| `ner/flair_NER.py` | 73 | ai-call | flair NER (lazy import). | flair | – |
| `ner/frame_metadata_extractor.py` | 525 | port | Regex PHI extraction on every OCR'd frame from untrusted text: `extract_metadata_from_frame_text`, `is_sensitive_content`, `is_complete`, `merge_metadata`, `_resolve_frame_dates`, `_collect_frame_date_candidates`, `_parse_compact_date`, `_extract_*`, `_is_valid_examiner`, `_parse_german_date`. The `dateparser` fallback is replaced with explicit chrono formats. | dateparser, lx_dtypes | – |
| `ner/spacy_NER.py` | 70 | ai-call | spaCy NER. | spacy | – |
| `ner/spacy_extractor.py` | 779 | split | **ai-call:** `SpacyModelManager`, plus `PatientDataExtractor`, `ExaminerDataExtractor` and `EndoscopeDataExtractor` (spaCy `Matcher` over `Doc`/`Token`). **port:** `_clean_date` / `clean_date_value`, `ExaminationDataExtractor._extract_format_1` / `_extract_format_2` / `_remove_title_words` (line regex parsing). | spacy | – |
| `ner/spacy_ner_fallback.py` | 100 | port | `extract_patient_info_from_text`: regex patient extraction over untrusted report text, a leaf over `regex_patterns.FALLBACK_*`. | – | – |
| `ner/spacy_regex.py` | 389 | delete-candidate | No importer; `"spacy_regex"` in `reader.py` and the tests is only a backend label string. | spacy | – |
| `nlp/best_frame_text.py` | 226 | delete-candidate | No importer; `MODEL_CALLS_AND_DECISIONS.md` confirms `BestFrameText` is unused. | – | – |
| `nlp/enhanced_best_frame_text.py` | 164 | delete-candidate | No importer (same evidence). | pydantic | – |
| `nlp/fuzzy_matching.py` | 85 | split | **port:** `fuzzy_match_snippet` (the native Jaro-Winkler path already exists). **keep:** `correct_box_for_new_text` (font metrics from `cv2.getTextSize`). Only consumer is legacy `pipeline_manager`. | cv2, numpy | `fuzzy_match_best` |
| `nlp/phrase_combination.py` | 60 | delete-candidate | No importer anywhere. | – | – |
| `llm/base.py` | 11 | delete-candidate | `BaseLLMExtractor` Protocol has no references; `report_reader/extraction.py` defines its own `LLMExtractorProtocol`. | – | – |
| `llm/connection.py` | 75 | ai-call | Provider connection and probe. | stdlib | – |
| `llm/factory.py` | 16 | ai-call | Metadata extractor factory. | – | – |
| `llm/llm_extractor.py` | 2090 | ai-call | Provider HTTP client, retries, model selection and response validation through Pydantic/`lx_dtypes`; untrusted LLM JSON is already validated by Pydantic at the boundary. | requests, pydantic, lx_dtypes | – |
| `llm/llm_service.py` | 227 | ai-call | Vision OCR and correction LLM calls. | requests, PIL | – |
| `llm/responses.py` | 84 | keep-python | Pydantic provider response schemas, so the typed boundary already exists. | pydantic, lx_dtypes | – |

### `text_detection/`, `region_processing/`, `utils/`

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `text_detection/craft_text_detection.py` | 214 | ai-call | CRAFT (hezar/torch). | hezar, torch | uses box ops |
| `text_detection/east_text_detection.py` | 523 | split | **ai-call:** `east_text_detection` network load and forward (`cv2.dnn`), `_ensure_east_model`, `atomic_download`, `sha256_file`. **port:** score/geometry map decoding loop, `non_max_suppression_with_indices`, `clip_box_to_image`, `merge_close_detections`, `sort_detections`, `Detection` geometry (hot loop over model tensors, checked bounds). | cv2, numpy, PIL, certifi | uses box ops |
| `text_detection/np_wrapper.py` | 38 | keep-python | Trivial cv2/PIL array conversion. | cv2, PIL | – |
| `text_detection/phi_region_detector.py` | 435 | split | **ai-call:** `CustomPhiRegionDetector.detect` session and inference, `_get_cached_detector`, `build_phi_region_detector`, `detect_phi_regions*`. **port:** `_as_detection_rows`, `_score_row`, `_convert_box`, `_nms_boxes`, `_prepare_model_input` / `_InputTransform` (letterbox arithmetic plus untrusted tensor-shape parsing), `_parse_class_ids`. | cv2, numpy, PIL | – |
| `text_detection/phi_region_detector_training.py` | 416 | ai-call | ultralytics training (pyproject `lx-anonymizer-train-phi`; endoreg-db imports it). | ultralytics | – |
| `text_detection/roi_processor.py` | 46 | keep-python | Thin dictionary accessor over `NormalizedRoi`; it vanishes once `roi_normalization` is native. | – | – |
| `text_detection/tesseract_text_detection.py` | 189 | ai-call | pytesseract word boxes. | pytesseract, cv2 | uses box ops |
| `region_processing/box_operations.py` | 355 | port | Box geometry (`filter_empty_boxes`, `combine_boxes`, `close_to_box`, `make_box_from_device_list`, `find_or_create_close_box`, `extend_boxes_if_needed`, `get_dominant_color`) and the `fill_boxes` pixel mask (DICOM/video redaction across dtypes). Typed boxes and checked indexing on pixel buffers. **keep:** `make_box_from_name` (cv2 font metrics; see the surprises section). | cv2, numpy | `filter_empty_boxes_native`, `combine_boxes_native`, `close_to_box_native`, `make_box_from_device_list_native`, `find_or_create_close_box_native`, `get_dominant_color_native`, `extend_boxes_if_needed_native`, `make_box_from_name_native` |
| `region_processing/region_detector.py` | 35 | port | `expand_roi` clamp geometry; merges with the `ocr_preprocessing.expand_roi` duplicate. | – | – |
| `utils/roi_normalization.py` | 116 | port | `normalize_roi_keys`: parses untrusted ROI mappings (aliases, int-like coercion, non-negativity) into a typed ROI used on every frame path. | pydantic | – |

### Image, PDF, legacy and setup modules

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `debug/ocr_debug.py` | 58 | delete-candidate | No importer anywhere (visual debug helper). | cv2 | – |
| `hardware/gpu_management.py` | 11 | ai-call | torch CUDA device query (legacy strand). | torch | – |
| `huggingface_cache/can_load_model.py` | 91 | ai-call | Hugging Face model cache availability probe used at `FrameCleaner` initialization. | – | – |
| `image_processing/image_loader.py` | 43 | keep-python | pymupdf PDF-to-image glue; PDF parsing stays inside MuPDF (C). A Rust rewrite would need its own PDF stack, with no gain. | pymupdf | – |
| `image_processing/image_processor.py` | 205 | keep-python | Legacy image-strand orchestration around OCR and LLM. | cv2, PIL, pytesseract | – |
| `image_processing/pdf_operations.py` | 81 | keep-python | pymupdf rendering glue (same reason). | pymupdf, PIL | – |
| `image_reassembly/image_reassembly.py` | 132 | delete-candidate | No importer anywhere; listed only in `lx_anonymizer/structure.yml` `files`. | cv2 | – |
| `metrics/__init__.py` | 27 | keep-python | Offline metrics exports (`tests/test_metrics.py`). | – | – |
| `metrics/utility.py` | 459 | keep-python | Offline pandas utility metrics, not on any runtime path. | pandas, numpy | – |
| `names_dict/ascii.py` | 26 | delete-candidate | One-off name-list preparation helper; no importer (the `.txt` data files stay). | – | – |
| `names_dict/firstandlastword/fn.py` | 49 | delete-candidate | Same: no importer. | – | – |
| `names_dict/firstandlastword/ln.py` | 49 | delete-candidate | Same: no importer. | – | – |
| `pseudonymization/names_adder.py` | 795 | keep-python | Draws surrogate names with PIL fonts on legacy-strand images (only importer: `names_generator`); font rendering in Rust costs much for a legacy path. Has a `.pyi`. | PIL, cv2, numpy | – |
| `pseudonymization/names_generator.py` | 259 | keep-python | Random name choice for the legacy strand (only importer: `pipeline_manager`); `gender_guesser` dictionary glue. Revisit if the legacy strand becomes canonical. | gender_guesser, lx_dtypes | – |
| `setup/custom_logger.py` | 67 | keep-python | Logging setup. | – | – |
| `setup/device_reader.py` | 280 | keep-python | Legacy-strand device JSON reader (repo-provided files). | cv2 | – |
| `setup/directory_setup.py` | 220 | keep-python | Legacy-strand working directories; not attempt-owned video temporaries. | – | – |
| `setup/private_settings.py` | 21 | delete-candidate | Compatibility shim; no package or endoreg-db importer, only `tests/test_report_reader_init.py`. | – | – |

### `report_reader/`

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `report_reader/__init__.py` | 15 | keep-python | Public `ReportReader` facade (endoreg-db). | lx_dtypes | – |
| `report_reader/extraction.py` | 652 | split | **ai-call / keep:** `_extract_patient_info` (spaCy), `extract_report_meta_with_llm`, `_extract_report_meta_via_llm`, `process_report_with_cropping`, `_crop_sensitive_regions`, `_create_pdf_from_crops`, `create_visualization_report`, `read_pdf` (pdfplumber), `pdf_hash*` (hashlib is already native). **port:** `_extract_patient_info_with_regex`, `_extract_line_report_meta`, `_merge_line_examiner_meta` / `_merge_line_examination_meta` / `_merge_line_endoscope_meta`, `_metadata_field_count`, `_report_metadata_has_signal`, `_should_attempt_report_llm`. | pdfplumber, PIL, lx_dtypes | – |
| `report_reader/reader.py` | 1016 | keep-python | Report workflow orchestration (OCR, LLM, spaCy, redaction) and request validation through Pydantic contracts; endoreg-db imports it. | pymupdf, faker, PIL, lx_dtypes | – |
| `report_reader/settings.py` | 87 | keep-python | pydantic-settings. | pydantic-settings | – |

### `evaluation/`, `training/` (offline, packaged)

| Path | Lines | Class | Reason / functions | Key 3rd-party deps | Native today |
| --- | ---: | --- | --- | --- | --- |
| `evaluation/__init__.py` | 23 | keep-python | Offline evaluation exports. | – | – |
| `evaluation/midi_b.py` | 649 | keep-python | Offline MIDI-B evaluation (`lx-anonymizer-evaluate-midi-b`). | pydicom, pytesseract | – |
| `evaluation/ocr_backend_matrix.py` | 2047 | keep-python | Offline OCR backend benchmark. | pytesseract, cv2 | – |
| `evaluation/pipeline_evaluation.py` | 560 | keep-python | Offline approach evaluation (`scripts/evaluate_pipeline_approach.py`). | rapidfuzz | – |
| `training/__init__.py` | 1 | keep-python | Offline dataset tooling. | – | – |
| `training/midi_b_phi_dataset.py` | 332 | keep-python | Offline dataset generator (pyproject script). | PIL | – |
| `training/radphi_dataset.py` | 251 | keep-python | Offline dataset generator (pyproject script). | – | – |
| `training/synthetic_endoscopy_stickers.py` | 443 | keep-python | Offline synthetic data (pyproject script). | cv2, numpy | – |
| `training/synthetic_phi_frames.py` | 646 | keep-python | Offline synthetic data (pyproject script). | cv2, pydicom | – |

### Counts

| Class | Files | Lines |
| --- | ---: | ---: |
| `ai-call` | 21 | 6,922 |
| `django-boundary` | 4 | 572 |
| `port` | 14 | 3,168 |
| `split` | 14 | 9,256 |
| `keep-python` | 43 | 11,288 |
| `delete-candidate` | 18 | 3,682 |
| **Total** | **114** | **34,888** |

About 3.2k lines are a full `port`, plus roughly 2.5–3.5k portable lines inside
`split` modules. That is roughly a fifth of the package. The `cleaner.py`
invocation state accounts for about 700 of those lines and is deferred to the
last phase. Deleting the candidates removes about 3.7k lines (11%) at no
porting cost. A third of the package (`keep-python`) stays Python mainly
because it is offline evaluation and training tooling (about 5k lines) or the
legacy image strand (`main_with_reassembly`, `pipeline_manager`,
`pseudonymization/*`).

## 2. Repository tooling outside the package

| Path | Runtime? | Class | Notes |
| --- | --- | --- | --- |
| `scripts/lint_structure.py` | dev tooling | keep-python | Manifest linter (stdlib only). |
| `scripts/audit_distribution.py`, `scripts/verify_packaged_report_privacy.py` | release tooling | keep-python | Wheel and sdist audits; the latter drives a Celery worker over the installed wheel. Phase 1 must extend the audit to require the `.pyi` stub. |
| `scripts/evaluate_pipeline_approach.py`, `scripts/evaluate_accumulation_metrics.py`, `scripts/plot_ocr_backend_matrix.py` | offline evaluation | keep-python | Research evidence. |
| `scripts/apply_main_reviewer_corrections.py`, `scripts/convert_publication_formulas_to_omml.py`, `scripts/sharpen_publication_methods.py`, `scripts/update_publication_official_midi.py` | publication one-offs | keep-python / delete-candidate after publication | Do not import `lx_anonymizer`. |
| `scripts/run_checks.sh`, `pre_commit_checks.sh`, `provision_ollama_gemma4.sh` | dev tooling | keep | Add `cargo fmt`, `clippy`, `cargo test` and stub drift checks in phase 1. |
| `MIDI_validation_script/` | offline, third-party | out of scope | Gitignored external MIDI-B validator (own devenv, `requirements.txt`, pandas). Never imported by the package. |
| `lx_anonymizer/training/` | offline, shipped as pyproject scripts | keep-python | Synthetic and benchmark dataset generators; no runtime path. |
| `lx_anonymizer/evaluation/` | offline, shipped | keep-python | MIDI-B and OCR matrix evaluation. |
| `lx_anonymizer/paper_metrics.py` | **runtime** (imported by `cleaner.py` and `reader.py`) | keep-python | Research metrics shaping on the production path; see the surprises section. |

## 3. Phased port plan

### Conventions for all phases (taken from endoreg-db's native crate, read-only)

- **Layout:** domain folders under `rust/lx-anonymizer-native/src/` mirror the
  Python package (`ocr/`, `region_processing/`, `ner/`, `anonymization/`,
  `frame_cleaner/`, `video_processing/`, `dicom/`). The crate root holds only
  `lib.rs` (registration), `capabilities.rs`, `errors.rs` and `stubs.rs`, plus
  `bin/stub_gen.rs`.
- **Errors:** `crate::errors` defines `ErrorKind` and `NativeError`, with
  Python classes created by `pyo3_stub_gen::create_exception!`. Each class
  subclasses the built-in it replaces, so existing `except ValueError` and
  `except RuntimeError` still work: `NativeValidationError(ValueError)`,
  `NativeIntegrityError(ValueError)` (video and DICOM integrity),
  `NativeTimelineError(ValueError)` (frame and timestamp invariants),
  `NativeProcessError(RuntimeError)` (FFmpeg ownership failures) and
  `NativeInvariantError(RuntimeError)` (defects). Pure Rust code returns
  `Result<_, NativeError>`, which is converted only in the binding.
- **No panics:** `lib.rs` sets
  `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable, clippy::todo, clippy::unimplemented))]`.
  A panic reaches Python as `PanicException`, a `BaseException` that the
  `except Exception` boundaries miss. The 10 current `expect()` calls on regex
  compilation and `#![allow(unsafe_op_in_unsafe_fn)]` must go.
- **Stubs:** `pyo3-stub-gen` generates `lx_anonymizer/_lx_anonymizer_native.pyi`
  through `cargo run --features stub-gen --bin stub_gen`; a CI drift check runs `git diff --exit-code`.
  Manual `stubs.rs` declarations are used where the generator would publish
  `Any` or a weaker type (numpy arrays, `#[pyo3(signature)]` defaults).
- **Capabilities:** endoreg-db calls
  `lx_anonymizer._native.require_native_capabilities(<names from settings>)`
  with **string names** (`endoreg_db/import_files/video_import_service.py`).
  Keep `native_capabilities() -> list[str]` and its existing names
  (`ocr_text_v1`, `roi_box_ops_v1`, `parallel_fuzzy_match_v1`) for as long as
  any deployed endoreg-db setting may name them. Add
  `native_capability_contracts() -> list[tuple[str, str, str]]` (name, contract
  version, implementation version) in the endoreg format. Bump a contract
  version whenever observable behaviour changes.
- **Python facade:** each ported module keeps its Python import path and
  signature, with a body that calls the typed native function. The facade is
  deleted only when nothing imports the path, and never for symbols endoreg-db
  imports (see the list above).
- **Parity first:** before any Python body is removed, parametrized golden tests
  hold the current Python behaviour, invalid-input tests pin the loud failures,
  and `cargo test` covers the pure Rust core.
- **Verification order:** `cargo fmt --check` → `cargo clippy --all-targets -- -D warnings` →
  `cargo test` → `uv sync --extra dev` (rebuilds the extension) → stub drift check →
  `.devenv/state/venv/bin/pyright` → `uv run pytest ...` → `python scripts/lint_structure.py`.

### Phase 0 (independent, deletion only)

Delete the 18 `delete-candidate` files after owner confirmation, together with
`tests/test_medical_pytesseract.py` and `tests/test_tesseract_column_types.py`
(the only importers of `medical_pytesseract` and `ocr_multi_scale`). The test
for `private_settings` is adjusted. Update `lx_anonymizer/structure.yml`
(`image_reassembly` and `names_dict` file entries), `ocr/structure.yml`,
`video_processing/structure.yml` (the `video_processing_service.py` entry
point) and `docs/MODEL_CALLS_AND_DECISIONS.md`. **Tests:** full `pytest`,
`tests/test_imports.py`, `tests/test_lint_structure.py` and
`tests/test_distribution_metadata.py`. Doing this first means no dead
code is ported.

### Phase 1: native foundation, OCR text quality, box geometry (consolidation)

See section 5 for the exact scope. It restructures the existing crate to
endoreg conventions and turns the existing native functions into the only
implementation. **Deletion criterion:** the `_py_*` OCR text functions and the
pure-Python fallback branches in `box_operations` are gone, and the native
module is required for those capabilities.

### Phase 2: PHI regex and text engine (leaf logic)

- **Python:** `regex_patterns.py`, `ner/spacy_ner_fallback.py`,
  `ner/frame_metadata_extractor.py`, `ner/spacy_extractor.py` (only
  `_clean_date`, `clean_date_value`, `ExaminationDataExtractor` line parsers and
  `_remove_title_words`), `report_reader/extraction.py` (`_merge_line_*`,
  `_extract_line_report_meta`, signal and count helpers),
  `anonymization/text_anonymizer.py` (the non-Faker parts).
- **Rust layout:** `src/ner/patterns.rs` (all compiled patterns with
  `OnceLock<Result<Regex, NativeError>>`), `src/ner/frame_metadata.rs`,
  `src/ner/dates.rs`, `src/ner/fallback.rs`, `src/anonymization/text.rs`.
- **Crates:** `regex` (existing), `chrono` (German date formats replacing
  `dateparser`), `unicode-normalization` (from phase 1). Avoid `fancy-regex` by
  rewriting the backreferences (`(.)\1{3,}`, `([.,:;])\1{1,}`, `(?P=separator)`)
  and lookarounds (`(?<!\d)`, `(?!\d)`) as explicit scanners. Each rewrite gets
  a parity test.
- **PyO3 API:** `extract_frame_metadata(text: str) -> FrameMetadata` as a
  `#[pyclass(frozen)]` with typed optional fields (`date` as
  `datetime.date`), converted to `SensitiveMeta` in Python at the
  `django-boundary`. Also `merge_frame_metadata(...)`,
  `is_sensitive_frame_metadata(...)`, `extract_patient_fallback(text) -> PatientFallback | None`,
  `clean_date_value(text) -> str | None`, and
  `anonymize_text(text, *, names: Sequence[str], surrogates: Mapping[str, str], date_shift_days: int, cutoff_flags: ...) -> str`.
  The surrogates are produced by Faker in Python.
- **Tests:** `test_frame_metadata_extractor_dates.py`, `test_frame_report_helper_logic.py`,
  `test_exhaustive_video_metadata.py`, `test_frame_cleaner.py`, `test_frame_screening.py`,
  `test_sticker_detection.py`, `test_report_reader_contract.py`, `test_report_reader_example_report.py`,
  `test_report_log_privacy.py`, `test_sensitive_meta_interface.py`, `test_gender_detection.py`,
  `test_blank_handling.py`, `test_llm_meta_helpers.py`, `test_video_anonymization_e2e.py`,
  plus new property tests (Python vs. Rust on generated OCR strings) run before the Python bodies go.
- **Deletion criterion:** `FrameMetadataExtractor` keeps only a delegating
  facade. `regex_patterns.py` has no importer outside facades (or is deleted).
  The `dateparser` dependency is dropped from `pyproject.toml`, and
  `test_type_contract_ownership.py` still passes.

### Phase 3: ROI and per-frame pixel kernels, detector post-processing

- **Python:** `utils/roi_normalization.py`, `region_processing/region_detector.py`,
  `ocr_preprocessing.expand_roi`, `box_operations.fill_boxes`,
  `frame_cleaner/frame_screening.py`, `frame_cleaner/sticker_detection.py`,
  `ocr_frame.py` (ROI, crop and RapidOCR result parsing),
  `east_text_detection.py` (decode, NMS, merge, sort),
  `phi_region_detector.py` (rows, scores, boxes, NMS, letterbox),
  `sensitive_region_cropper.py` (geometry), and the frame fill in
  `detector_video_masking.py`.
- **Rust layout:** `src/utils/roi.rs`, `src/region_processing/fill.rs`,
  `src/frame_cleaner/screening.rs`, `src/frame_cleaner/sticker.rs`,
  `src/text_detection/east_decode.rs`, `src/text_detection/phi_rows.rs`,
  `src/anonymization/region_merge.rs`, `src/image/hsv.rs`, `src/image/morphology.rs`.
- **Crates:** `numpy` (`PyReadonlyArray2/3`, `PyReadwriteArray`), `ndarray`, and
  optionally `imageproc` for connected components and contours. Prefer small
  in-crate kernels with OpenCV parity tests, because `cv2.cvtColor(BGR2HSV)`
  uses an 8-bit hue in 0–179 with specific rounding, and contour retrieval
  semantics must match.
- **PyO3 API:** `normalize_roi(mapping: Mapping[str, object] | None) -> Roi | None`
  (`Roi` is a frozen pyclass, mirrored by the `NormalizedRoi` TypedDict in Python).
  `fill_boxes(image: NDArray[uint8|uint16|int16|float32], boxes, fill_value) -> NDArray`,
  dispatched per dtype and returning a copy as today. `screen_frame(frame: NDArray[uint8], roi: Roi, reference: ScreenReference | None) -> ScreenDecision`,
  `score_sticker(frame, roi) -> StickerScore`,
  `decode_east(scores, geometry, min_confidence) -> list[Detection]`,
  `nms_boxes(...)` and `phi_rows_to_boxes(outputs, transform, score_format) -> list[Box]`.
  The GIL is released (`py.allow_threads`) around pure pixel work. Inputs must
  be C-contiguous (`NativeValidationError` otherwise; never a silent copy).
- **Tests:** `test_roi_normalization.py`, `test_frame_screening.py`, `test_sticker_detection.py`,
  `test_dicom_anonymization.py` (`fill_boxes`), `test_anonymizer.py`, `test_phi_region_detector.py`,
  `test_ocr_frame_rapidocr.py`, `test_create_mask_from_roi.py`, `test_frame_cleaner_example_frames.py`,
  `test_detector_video_masking.py`, `test_report_log_privacy.py`, `test_pipeline_optional_detectors.py`.
- **Deletion criterion:** the cv2 pixel code in `frame_screening`,
  `sticker_detection`, `fill_boxes` and the EAST/PHI post-processing is
  removed. cv2 stays only for model I/O (`cv2.dnn`), decode and font metrics.

### Phase 4: pure video planning (no processes yet)

- **Python:** `video_processing/analysis_budget.py`, `ffmpeg_filters.py`, the parsing
  half of `video_utils.py` (`parse_frame_rate`, `_coerce_*`, `detect_*` JSON
  interpretation; the ffprobe subprocess stays Python here),
  `video_encoder.build_encoder_cmd`, `masking.py` (filter and region arithmetic,
  `_canonicalize_mask_config`, `_align_region_for_crop`, `_build_video_filter`,
  dimension verification and backfill decisions), and the command builders in
  `frame_cleaner/video.py`.
- **Rust layout:** `src/video_processing/budget.rs`, `filters.rs`, `probe.rs`,
  `encoder.rs`, `src/anonymization/mask_plan.rs`.
- **Crates:** `serde` and `serde_json` (typed ffprobe schema; unknown or
  malformed fields raise `NativeValidationError`), `num-rational` (exact frame
  rates and time bases, matching `Fraction` in `VideoAnonymizationRequest`).
- **PyO3 API:** `metadata_probe_frames(total: int, max_probes: int) -> list[int]`,
  `check_analysis_budget(...) -> BudgetDecision`,
  `build_frame_drop_filters(indices: Sequence[int], frame_rate: float) -> FrameDropFilters`,
  `parse_ffprobe(json: bytes) -> VideoFormatInfo`, a pyclass mirrored onto the
  `lx_dtypes` video contract in Python. Also
  `build_encoder_command(...) -> list[str]` and
  `plan_mask(config, width, height, mode) -> MaskPlan`.
  Commands are returned as argv lists, never shell strings.
- **Tests:** `test_frame_analysis_budget.py`, `test_ffmpeg_filters.py`,
  `test_setup_and_utils_units.py` (format and frame-rate cases),
  `test_masking_crop.py`, `test_create_mask_from_roi.py`,
  `test_ffmpeg_audio_disabled.py`, `test_video_processor.py`.
- **Deletion criterion:** the Python bodies of these planners are removed. The
  facades that endoreg-db imports (`VideoEncoder`, `video_utils`,
  `MaskApplication`, `MaskMode`) stay as wrappers.

### Phase 5: FFmpeg process, pipe and temporary-file ownership

This phase must preserve the video concurrency contract, and must be
co-reviewed against `docs/VIDEO_IMPORT_CONCURRENCY_CONTRACT.md` and the
canonical endoreg-db contract, storage normalization runbook and
`VideoStorageNormalization.yml`:

- **One attempt owner:** a Rust `VideoAttemptResources` value (non-`Clone`,
  `#[pyclass(unsendable)]`) owns every child process, FIFO, filter script and
  temporary directory for one invocation. Python `FrameCleaner` creates exactly
  one per `clean_video` call. There is no module-level registry and no global
  state.
- **Bounded cancellation:** every wait carries a deadline. On deadline or
  cancellation, the process group receives SIGTERM, then SIGKILL after a grace
  period, and is reaped with a bounded wait. A reap failure raises
  `NativeProcessError`; it is never silently skipped.
- **Deterministic cleanup:** `Drop` plus an explicit `close()` that returns a
  typed cleanup report. Partial outputs are removed on any failure. The cleanup
  failure is attached to the original error, never swallowed.
- **Loud integrity failures:** no `bool` success returns. `_verify_video_output`,
  `stream_copy_video` and `_copy_video_stream` raise `NativeIntegrityError`.
  Frame-count mismatches raise `NativeTimelineError`. There is no silent
  fallback; the existing named CPU fallback for frame removal stays named and
  logged, and gets a test.
- **Host hooks:** when `VideoExecutionHooks` is installed, Rust **builds** the
  command and the Python host callback **executes** it under the host's process
  policy. Rust must not bypass the host encoder callback, and decoder
  observation context semantics are unchanged.
- **No authority creep:** no persistence, locks, leases, retries or
  publication; output paths remain caller-provided and attempt-owned.
- **Python:** `video_processing/video_processor.py`, `video_utils.named_pipe`
  and the ffprobe execution, `frame_cleaner/video.py` (all but `_iter_video`),
  the `masking.py` execution path and `detector_video_masking._finalize_video_only`.
- **Rust layout:** `src/video_processing/process.rs` (spawn, wait, kill, reap),
  `src/video_processing/fifo.rs`, `src/video_processing/attempt.rs`,
  `src/video_processing/ffprobe.rs`.
- **Crates:** `rustix` (`mkfifo`, process groups, signals) or `nix`, `tempfile`,
  and `wait-timeout` or a hand-rolled `pidfd`/poll loop. The GIL is released
  during waits.
- **Tests:** `test_video_processor.py`, `test_video_processor_ffmpeg.py`,
  `test_masking_crop.py`, `test_detector_video_masking.py`,
  `test_frame_cleaner_concurrency.py`, `test_video_anonymization_e2e.py`,
  `test_exhaustive_video_metadata.py`, `test_ffmpeg_audio_disabled.py` and
  `test_setup_and_utils_units.py::test_named_pipe_context_cleans_up`. Add new
  fault-injection tests: a killed FFmpeg, a hung FFmpeg past its deadline, a
  FIFO reader that never opens, and cleanup after `KeyboardInterrupt`. The
  endoreg-db video import contract tests are coordinated with that repository's
  owners, because this repository cannot edit them.
- **Deletion criterion:** no `subprocess.Popen` or `subprocess.run` for FFmpeg
  or FFprobe remains in `lx_anonymizer/` (grep gate), and every temporary path
  comes from `VideoAttemptResources`.

### Phase 6: DICOM rewriting

- **Python:** the `dicom_anonymization.py` port list. Pydicom keeps file I/O in
  the first step; Rust receives the extracted
  `(tag, VR, value)` element list and pixel buffers and returns rewritten
  elements. A later step may replace pydicom with the `dicom-object` and
  `dicom-pixeldata` crates only after MIDI-B parity.
- **Rust layout:** `src/dicom/pseudonym.rs` (HMAC registry), `src/dicom/rules.rs`
  (tag actions, UID map, date and datetime shift), `src/dicom/pixels.rs`
  (normalize, black value, replace), `src/dicom/mapping_csv.rs`.
- **Crates:** `hmac`, `sha2` (same versions as endoreg-db), `csv`, `chrono`.
- **PyO3 API:** `PseudonymRegistry` (pyclass: `patient_id`, `uid`,
  `date_shift_days`, `from_csv(bytes)`, `to_csv() -> bytes`),
  `sanitize_elements(elements: list[DicomElement], registry) -> SanitizeReport`,
  `shift_dicom_date(text, days) -> str`, `normalize_frame(...) -> NDArray[uint8]`.
- **Tests:** `test_dicom_anonymization.py`, `test_midi_b_evaluation.py`,
  `test_synthetic_phi_frames.py`, and a MIDI-B regression run with
  `lx-anonymizer-evaluate-midi-b` that compares against
  `docs/midi-b-evaluation-2026-07-14.md`.
- **Deletion criterion:** the private helpers listed above are gone from Python
  and the `main`/CLI wrapper is unchanged.

### Phase 7: typed video invocation state (`FrameCleaner` run state)

Only after phases 3–5. Separate `_reset_run_state` fields into a typed
`FrameAnalysisInvocation` (Rust pyclass, `unsendable`, one per attempt). It
owns observation accumulation (`max_retained_observations`, raising when the
bound is exceeded), the identical-pixel OCR reuse buffer, the per-video LRU
text cache, LLM candidate retention (`max_retained_texts`), sampling and probe
schedule, and final metadata assembly. Python keeps the OCR, detector and LLM
calls (ai-call) and pushes their results into the invocation. This is the
precondition the contract names before `FrameCleaner` could ever be shared:
explicit thread- and process-safety tests for shared model components remain
required, and `FrameCleaner` stays non-concurrent until they exist. **Tests:**
all `test_frame_cleaner*.py`, `test_processing_strands.py`,
`test_frame_analysis_budget.py`, `test_exhaustive_video_metadata.py`,
`test_video_anonymization_e2e.py`, `test_paper_metrics.py`. **Deletion
criterion:** `cleaner.py` contains only model orchestration and the public
facade.

## 4. Risks

1. **Contract shape drift.** `SensitiveMeta`, `processing_contracts`,
   `report_contracts`, `VideoExecutionHooks` and the `lx_dtypes` models are
   consumed by endoreg-db. Rust returns intermediate pyclasses that Python
   converts into these models at the facade. Rust never constructs the
   Pydantic contract objects itself, and no field is renamed.
   `tests/test_type_contract_ownership.py` forbids duplicate alias
   definitions; native pyclass names must not reuse `Box`, `Roi`,
   `OcrResult` and the other forbidden names.
2. **Strict Pyright at the PyO3 boundary.** Today `_native.native` is a
   `ModuleType | None`, accessed through `getattr` and `Protocol` casts
   (`box_operations._NativeBoxOperations`), which is effectively `Any`. A
   generated `.pyi` is mandatory. NumPy parameters need manual stub
   declarations (`npt.NDArray[np.uint8]`), because the generator emits `Any`.
   `#[pyo3(signature=...)]` defaults lose types in pyo3-stub-gen 0.6, so those
   must be declared in `stubs.rs`, as endoreg-db does. The stub must ship in
   the wheel (extend `scripts/audit_distribution.py` / `test_audit_distribution.py`).
3. **PyO3 and numpy versions.** The crate uses pyo3 0.21 with
   `abi3-py312` and numpy 0.21, while endoreg-db uses pyo3 0.22 and
   pyo3-stub-gen 0.6. Adopting the stub generator requires upgrading to pyo3
   and numpy 0.22. `extension-module` must become a feature enabled only by
   maturin, so that `cargo test` and the `stub_gen` binary can link libpython.
4. **Packaging.** Maturin builds from the root `Cargo.toml` with `zig = true`.
   Nix builds through devenv `languages.rust.import ./.`, and
   `nix/tests/package_test.nix` covers the package. New crates enlarge the
   vendored dependency set for Nix; update `Cargo.lock` and verify the Nix
   package test. If the stub binary is added as `[[bin]]`, maturin must exclude
   it from the wheel.
5. **Regex engine differences.** The Rust `regex` crate has no lookaround or
   backreferences, and these are used in `regex_patterns.py`
   (`REPEATED_CHAR_RE`, `REPEATED_PUNCT_RE`), `frame_metadata_extractor.py`
   (`(?<!\d)`, `(?!\d)`, `(?P=separator)`) and `medical_pytesseract.py` (a
   delete candidate). Python `str` patterns are Unicode-aware for
   `\w \d \s \b`, and Rust `regex` is also Unicode by default, but the two
   tables differ in Unicode version, so non-ASCII digits and whitespace need
   tests. `re.IGNORECASE` folding for `ß` and `ẞ` differs. Python's `str.strip()`
   and Rust's `trim()` agree on Unicode whitespace, but `\s` in Python includes
   `\x1c`–`\x1f`, which Rust does not. Leftmost-first alternation matches in
   both engines.
6. **Unicode normalization.** Python `_py_normalize_ocr_text` applies NFC;
   the native `normalize_ocr_text` does not (see the surprises section).
7. **OpenCV parity.** HSV conversion, morphology, connected components,
   contours and `getTextSize` must match bit-for-bit, or the screening and
   sticker decisions shift. Do not port font metrics.
8. **GIL and concurrency.** Releasing the GIL is safe only for pure functions
   over owned or borrowed read-only buffers. Rayon's global pool inside a
   Celery prefork worker multiplies threads per attempt, as the ONNX
   per-session thread cap in the video contract already warns. Cap rayon
   explicitly, or use it only where measured.
9. **Silent fallbacks today.** `box_operations` and `ocr_frame_tesserocr`
   fall back to Python when the native module or a method is missing, and the
   two paths behave differently. This violates "no silent fallback"; phase 1
   removes it.
10. **Panics.** Any `unwrap` or `expect` in the extension surfaces as
    `PanicException` (a `BaseException`) and bypasses the
    `except Exception` boundaries in Celery tasks. The lint gate is mandatory.
11. **Behaviour on non-u8 or non-RGB arrays.** `PyReadonlyArray3<u8>` raises
    `TypeError` for other dtypes, and the native colour function returns white
    for fewer than 3 channels. Both become explicit `NativeValidationError`
    with tests.
12. **Cross-repository deployment.** Capability renames would break endoreg-db
    settings (`LX_ANONYMIZER_REQUIRED_NATIVE_CAPABILITIES`). Add names, keep the
    old ones, and coordinate removal through
    `feature-tracking/VideoStorageNormalization.yml` in endoreg-db.

## 5. Recommended phase 1 scope (one agent, tests passing)

**Theme:** bring the existing native code up to endoreg-db conventions and make
it the only implementation for OCR text quality and box geometry. There are no
new algorithms. This is consolidation, a parity fix and typed stubs.

### Files

- `Cargo.toml`: pyo3 `0.22` and numpy `0.22`; add `pyo3-stub-gen = { version = "0.6", default-features = false }`
  and `unicode-normalization = "0.1"`. Set `crate-type = ["cdylib", "rlib"]`, add
  feature `extension-module = ["pyo3/extension-module"]`, and add a
  `[[bin]] stub_gen` target. In `pyproject.toml` `[tool.maturin]`, set
  `features = ["extension-module"]` and keep `module-name`.
- `rust/lx-anonymizer-native/src/lib.rs`: registration only, plus the
  `deny(clippy::unwrap_used, expect_used, panic, …)` gate. Drop
  `#![allow(unsafe_op_in_unsafe_fn)]`.
- `rust/lx-anonymizer-native/src/errors.rs`: `ErrorKind`, `NativeError`,
  `NativeValidationError(ValueError)`, `NativeInvariantError(RuntimeError)`.
- `rust/lx-anonymizer-native/src/capabilities.rs`: `native_capabilities() -> list[str]`
  with the existing names plus `ocr_text_v2` and `roi_box_ops_v2`;
  `native_capability_contracts() -> list[tuple[str, str, str]]`;
  `native_abi_version() -> int` (bumped to 2).
- `rust/lx-anonymizer-native/src/stubs.rs` and `src/bin/stub_gen.rs`, generating
  `lx_anonymizer/_lx_anonymizer_native.pyi` (committed and included in the wheel).
- `rust/lx-anonymizer-native/src/ocr/{mod.rs,text_quality.rs}`: move
  `normalize_ocr_text` (**add NFC**), `is_gibberish`, `gibberish_score`,
  `looks_structured_overlay_text`, `candidate_rank` and their regexes. Compile
  the regexes as `OnceLock<Result<Regex, NativeError>>` with no `expect`.
- `rust/lx-anonymizer-native/src/region_processing/{mod.rs,box_operations.rs}`:
  move `filter_empty_boxes`, `combine_boxes`, `close_to_box`,
  `make_box_from_device_list`, `find_or_create_close_box`, `extend_boxes_if_needed`,
  `get_dominant_color` and add `expand_roi`. Validate `min_text_len >= 0`,
  `w, h >= 0`, `x1 <= x2`, `y1 <= y2`, and array dtype u8 with at least 3
  channels; violations raise `NativeValidationError`.
  **Remove `make_box_from_name_native`.** Its 20 px-per-character
  approximation diverges from the Python `cv2.getTextSize` path, so the Python
  function stays (classified as font metrics).
- `rust/lx-anonymizer-native/src/nlp/{mod.rs,fuzzy_matching.rs}`: move `fuzzy_match_best`
  (validate `0.0 <= threshold <= 1.0`).
- `lx_anonymizer/_native.py`: import the stubbed module with static types
  (`from lx_anonymizer import _lx_anonymizer_native as native_module`). Remove the
  `ModuleType | None` / `getattr` access so callers use the stubbed module directly. Keep
  `available_native_capabilities` and `require_native_capabilities`
  signature-compatible for endoreg-db.
- `lx_anonymizer/ocr/ocr_frame_tesserocr.py`: delete the `_py_*` functions and
  the `_*_impl` dispatch; static methods call native directly.
- `lx_anonymizer/region_processing/box_operations.py`: delete the
  `_NativeBoxOperations` Protocol, the `_has_native_method` checks and the
  Python fallback bodies. Keep `fill_boxes` (phase 3) and `make_box_from_name`
  (cv2). Keep `extend_boxes_if_needed`'s injectable colour function if the
  tests need it, or rewrite the test against real pixels.
- `lx_anonymizer/region_processing/region_detector.py` and
  `ocr/ocr_preprocessing.py`: `expand_roi` delegates to native (one
  implementation).
- `lx_anonymizer/nlp/fuzzy_matching.py`: `fuzzy_match_snippet` calls native unconditionally.
- Tests: rewrite `tests/test_ocr_text_native.py` as parametrized golden cases.
  Include decomposed `"Müller"` → `"Müller"`, the existing samples, the
  `/-Ä` range cases, and invalid input (non-`str` raises `TypeError`). Add
  `tests/test_native_box_operations.py` (parametrized geometry, invalid boxes
  and dtypes raising `NativeValidationError`, `expand_roi` clamping). Update
  `test_setup_and_utils_units.py::test_box_operations_core_behaviors`. Add
  `#[cfg(test)]` unit tests in each Rust module.
- Manifests: `rust/structure.yml` (`files` for the new modules, `errors.rs`,
  `capabilities.rs` and `stubs.rs`; test command), `docs/structure.yml`.
  `lx_anonymizer/structure.yml` records the `.pyi`.
- Feature tracking: record phase 1 evidence in the appropriate existing
  `feature-tracking/*.yml` (do not create a parallel tracker).

### Out of scope for phase 1

`fill_boxes`, regex PHI extraction, anything under `video_processing/` or
`frame_cleaner/`, DICOM and capability removals.

### Verification commands

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
uv sync --extra dev
cargo run --features stub-gen --bin stub_gen && git diff --exit-code lx_anonymizer/_lx_anonymizer_native.pyi
.devenv/state/venv/bin/pyright
uv run pytest -q tests/test_ocr_text_native.py tests/test_native_box_operations.py \
  tests/test_setup_and_utils_units.py tests/test_dicom_anonymization.py \
  tests/test_imports.py tests/test_ocr_improvements.py tests/test_tesserocr_performance.py \
  tests/test_type_contract_ownership.py tests/test_pipeline_optional_detectors.py \
  tests/test_distribution_metadata.py tests/test_audit_distribution.py tests/test_lint_structure.py
uv run pytest -q   # full suite before merge
python scripts/lint_structure.py
```

### Done when

- No `_py_*` OCR text functions and no Python fallback branches remain in
  `box_operations`.
- `grep -n "unwrap()\|expect(" rust/` matches only inside `#[cfg(test)]`.
- The `.pyi` has no drift.
- `available_native_capabilities()` still contains `ocr_text_v1`,
  `roi_box_ops_v1` and `parallel_fuzzy_match_v1`.

## Surprises found during inventory

- **Native and Python OCR normalization differ.** `_py_normalize_ocr_text`
  applies `unicodedata.normalize("NFC")`; the Rust `normalize_ocr_text` does
  not. Decomposed umlauts from OCR therefore normalize differently, and the
  parity test does not cover them.
- **`OCR_ALLOWED_TEXT_RE = [^\w\s.,:;/-ÄÖÜäöüß]`** contains the range
  `/`–`Ä` (U+002F–U+00C4), not a literal `-`. It admits `<=>?@[\]^_{|}~` and
  Latin-1 symbols. Python and Rust agree, but the range is probably
  unintentional; phase 1 should pin it with a test and decide.
- **`make_box_from_name_native`** uses a fixed 20 px-per-character and
  22 px-high approximation, while the Python path uses `cv2.getTextSize`.
  Results depend on whether the extension is built.
- **Silent native fallbacks** (`getattr` and `hasattr` checks) run in
  production code paths, which the AGENTS.md "no silent fallback" rule forbids.
- **The native colour function returns white** for arrays with fewer than 3
  channels instead of failing.
- **`paper_metrics.py`** (research and paper evaluation) sits on both runtime
  entry points (`cleaner.py` and `reader.py`).
- **`video_processing_service.py`** is a manifest entry point with no
  importer anywhere.
- **`ocr/medical_pytesseract.py` and `ocr/ocr_multi_scale.py`** (about
  1.2k lines) are reachable only from tests.
- **Two `expand_roi` implementations** exist (`region_detector` and
  `ocr_preprocessing`).
- **pyo3 versions differ:** this crate uses 0.21, endoreg-db uses 0.22.
  `require_native_capabilities` in `_native.py` is not used inside the package
  but is a live cross-repository API.
