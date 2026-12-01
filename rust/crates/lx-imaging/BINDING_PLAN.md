# lx-imaging Python boundary

`rust/lx-anonymizer-native/src/bind_imaging.rs` exposes the crate through PyO3.
Python keeps every import path and signature as a thin facade; the facades
convert native results into the existing dataclasses / TypedDicts.

## Array rules

* The binding borrows NumPy views and validates their dtype and dimensions.
  Frame kernels take `uint8` gray or BGR buffers. Box filling supports
  boolean and standard signed, unsigned, and 32-bit or 64-bit float buffers.
* Read-only operations accept strided arrays. In-place detector masking
  requires a writable, C-contiguous BGR buffer.
* The binding holds the GIL over borrowed pixel views and releases it for
  work on owned inputs. A read-only binding borrow alone cannot protect
  against mutable Python aliases.

## Functions

| Native function | Crate API | Replaces Python body |
| --- | --- | --- |
| `normalize_roi(mapping) -> tuple[int,int,int,int] \| str` | `roi::normalize_roi` (`RoiScalar` narrowing in the binding: exact `int`, `float` subclass, `str`, `bool`, `None`; `np.int64` is `Other`, matching Pydantic) | `utils/roi_normalization.normalize_roi_keys` (facade logs the rejection reason and returns `None`) |
| `fill_boxes(image, boxes, fill_value) -> NDArray` | `fill::fill_boxes::<T>` dispatched on dtype; ints out of range raise `OverflowError` | `region_processing/box_operations.fill_boxes` |
| `fill_detector_regions(frame, regions) -> int` | `fill::fill_detector_regions` (in place) | the per-frame loop in `DetectorVideoMasker._mask_frames` |
| `mucosa_fraction(frame, x, y, w, h) -> float` | `screening::mucosa_fraction` | `frame_screening.mucosa_fraction` / `is_inside_body` |
| `overlay_pixels(frame, x, y, w, h) -> NDArray[uint8]` | `screening::overlay_pixels` | `frame_screening.overlay_pixels` |
| `overlay_changed(reference, current) -> bool` | `screening::overlay_changed` | `frame_screening.overlay_changed` |
| `screen_frame(frame, x, y, w, h, sticker, ref_shape, ref_overlay, ref_since, max_reuse) -> (reason, clean_inside, overlay)` | `screening::screen_frame` | `frame_screening.screen_frame` (facade builds `ScreenDecision`) |
| `white_mask(frame) -> NDArray[uint8]` | `sticker::white_mask` | `sticker_detection.white_mask` |
| `score_sticker(frame, x, y, w, h) -> (paper, print, roi_pixels)` | `sticker::score_sticker` | `sticker_detection.score_sticker` / `_enclosed_print_pixels` (facade builds `StickerScore`) |
| `east_nms(boxes, probs, overlap) -> list[int]` | `east::nms_indices` (f32 for int/f32 boxes, f64 for f64 boxes) | `east_text_detection.non_max_suppression_with_indices` |
| `east_postprocess(scores, geometry, min_conf, orig_w, orig_h, in_w, in_h) -> list[(sx,sy,ex,ey,conf)]` | `east::postprocess` | decode loop, NMS, scaling, filtering, `sort_detections`, `merge_close_detections` in `east_text_detection` |
| `east_clip_box`, `east_merge`, `east_sort` | `east::{clip_box_to_image, merge_close_detections, sort_detections}` | the same-named Python helpers |
| `phi_input_transform`, `phi_rows_to_boxes_native`, `phi_nms_native`, `phi_class_ids` | `phi_rows::*` | Postprocessing normalized NumPy detector rows after model inference |
| `ocr_crop_rect_native`, `ocr_detection_entry_native`, `ocr_confidence_native` | `ocr_roi::*` | Crop rectangles, detection geometry, and confidence normalization |
| `region_enclosing_box`, `region_bounding_box_xywh`, `region_split_recursive`, `region_merge_nearby`, `region_should_merge`, `region_word_span` | `region_merge::*` | `SensitiveRegionCropper._enclosing_box`, `_create_bounding_box`, `_create_bounding_boxes_recursive`, `_merge_nearby_regions`, `_regions_should_merge`, `_find_word_boxes_for_text_span` |

## Stays Python

* `anonymization/blur.py`: `cv2.GaussianBlur` on 8-bit data is OpenCV's
  bit-exact fixed-point path whose kernel comes from `softdouble` `exp` plus
  error-diffused `ufixedpoint16` rounding; reproducing OpenCV's softfloat `exp`
  bit-for-bit was not attempted, so the kernel is not ported (golden test pins it).
* PIL resizing in `_prepare_model_input`, `cv2.dnn` forward passes, RapidOCR,
  `cv2.VideoCapture`/`VideoWriter`, `cv2.imread`.
* `region_detector.expand_roi` is native in `lx-geometry` (Phase 1).

## Behaviour changes (documented, tested)

* EAST NMS sorts scores **stably**; numpy's argsort is not stable, so the pick
  order among exactly equal scores was implementation-defined.
* ROI coordinates must fit signed 64-bit integers. Fill values outside the
  target integer dtype raise `OverflowError`.
