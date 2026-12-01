//! Mask region arithmetic and FFmpeg mask filters
//! (port of the planning half of `anonymization/masking.py`, the
//! `VideoProcessor.mask_video` filter and `FrameCleanerVideoMixin._validate_roi`).
//!
//! Every decision is returned as a typed value. Where the Python returned
//! `None`/`""` and continued, this module reports a typed rejection; where the
//! Python returned an *unmasked* copy for a crop that collapsed after even
//! alignment, this module fails loudly instead.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use num_rational::Ratio;

use crate::error::{VideoError, VideoResult};
use crate::pycompat::{python_int_from_str, python_round_to_i64, python_trunc_to_i64};

/// `MaskMode` of the Python facade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    /// Black boxes outside the region; output keeps the input dimensions.
    PreserveDimensions,
    /// Legacy crop to the (even-aligned) region.
    Crop,
}

impl MaskMode {
    /// Strictly parses the enum value.
    pub fn parse(value: &str) -> VideoResult<Self> {
        match value {
            "preserve_dimensions" => Ok(Self::PreserveDimensions),
            "crop" => Ok(Self::Crop),
            other => Err(VideoError::validation(
                "mode",
                format!("{other:?} is not a valid MaskMode"),
            )),
        }
    }

    /// The enum value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PreserveDimensions => "preserve_dimensions",
            Self::Crop => "crop",
        }
    }
}

/// A validated `VideoMaskConfig` (the device default or a processor mask).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskConfig {
    /// Region origin x.
    pub x: i64,
    /// Region origin y.
    pub y: i64,
    /// Region width.
    pub width: i64,
    /// Region height.
    pub height: i64,
    /// Configured image width.
    pub image_width: i64,
    /// Configured image height.
    pub image_height: i64,
}

impl MaskConfig {
    /// Applies the `VideoMaskConfig` model invariants.
    pub fn validated(self) -> VideoResult<Self> {
        let fields = [
            ("x", self.x),
            ("y", self.y),
            ("width", self.width),
            ("height", self.height),
            ("image_width", self.image_width),
            ("image_height", self.image_height),
        ];
        if let Some((name, _)) = fields.iter().find(|(_, value)| *value < 0) {
            return Err(VideoError::validation(
                "mask_config",
                format!("{name} must be >= 0"),
            ));
        }
        if self.width <= 0 || self.height <= 0 || self.image_width <= 0 || self.image_height <= 0 {
            return Err(VideoError::validation(
                "mask_config",
                "width, height, image_width and image_height must be > 0",
            ));
        }
        if self.x.saturating_add(self.width) > self.image_width {
            return Err(VideoError::validation(
                "mask_config",
                "mask width exceeds image width",
            ));
        }
        if self.y.saturating_add(self.height) > self.image_height {
            return Err(VideoError::validation(
                "mask_config",
                "mask height exceeds image height",
            ));
        }
        Ok(self)
    }
}

/// One caller-supplied mask configuration value, as the Python mapping held it.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigValue {
    /// `int` (and `bool`, which Python treats as `int`).
    Int(i64),
    /// `float`; truncated toward zero like `int(value)`.
    Float(f64),
    /// `str`; parsed like `int(value)`.
    Text(String),
    /// `None`: the key falls back to the legacy key or the default.
    Missing,
    /// Any other type.
    Unsupported(String),
}

impl ConfigValue {
    fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }

    /// `MaskApplication._coerce_int`, but loud for values that cannot be integers.
    ///
    /// The Python silently used the default for non-numeric text and for
    /// unsupported types, which can move a clinical mask; that is rejected here.
    fn coerce(&self, key: &'static str, fallback: i64) -> VideoResult<i64> {
        match self {
            Self::Int(value) => Ok(*value),
            Self::Float(value) => python_trunc_to_i64(*value).ok_or_else(|| {
                VideoError::validation(key, "mask coordinate must be a finite number")
            }),
            Self::Text(text) => python_int_from_str(text).ok_or_else(|| {
                VideoError::validation(key, format!("mask coordinate {text:?} is not an integer"))
            }),
            Self::Missing => Ok(fallback),
            Self::Unsupported(type_name) => Err(VideoError::validation(
                key,
                format!("mask coordinate of type {type_name} is not supported"),
            )),
        }
    }
}

/// Canonical keys and their legacy aliases (`_canonicalize_mask_config`).
const CANONICAL_KEYS: [(&str, &str); 4] = [
    ("x", "endoscope_image_x"),
    ("y", "endoscope_image_y"),
    ("width", "endoscope_image_width"),
    ("height", "endoscope_image_height"),
];

/// The caller's mask mapping after legacy-key canonicalisation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CanonicalMaskOverrides {
    values: BTreeMap<&'static str, ConfigValue>,
}

impl CanonicalMaskOverrides {
    /// Canonicalises a caller mapping: a canonical key wins unless it is
    /// missing or `None`, then the legacy `endoscope_image_*` key applies.
    pub fn from_entries(entries: &BTreeMap<String, ConfigValue>) -> Self {
        let mut values = BTreeMap::new();
        for (canonical, legacy) in CANONICAL_KEYS {
            let canonical_value = entries.get(canonical).filter(|value| !value.is_missing());
            let chosen =
                canonical_value.or_else(|| entries.get(legacy).filter(|value| !value.is_missing()));
            if let Some(value) = chosen {
                values.insert(canonical, value.clone());
            }
        }
        for key in ["image_width", "image_height"] {
            if let Some(value) = entries.get(key).filter(|value| !value.is_missing()) {
                values.insert(key, value.clone());
            }
        }
        Self { values }
    }

    fn resolve(&self, key: &'static str, fallback: i64) -> VideoResult<i64> {
        self.values
            .get(key)
            .map_or(Ok(fallback), |value| value.coerce(key, fallback))
    }

    /// The canonical value for `key`, if the caller supplied one.
    pub fn get(&self, key: &str) -> Option<&ConfigValue> {
        self.values.get(key)
    }
}

/// The resolved mask region (`VideoMaskRegionCore`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskRegion {
    /// Effective origin x.
    pub x: i64,
    /// Effective origin y.
    pub y: i64,
    /// Effective width.
    pub width: i64,
    /// Effective height.
    pub height: i64,
    /// Input image width.
    pub image_width: i64,
    /// Input image height.
    pub image_height: i64,
    /// Configured origin x before scaling and clamping.
    pub configured_x: i64,
    /// Configured origin y.
    pub configured_y: i64,
    /// Configured width.
    pub configured_width: i64,
    /// Configured height.
    pub configured_height: i64,
}

/// Why no mask region can be derived (the Python returned `None` and the
/// public facade returned `False`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskRegionRejection {
    /// Neither the probe nor the configuration gives positive dimensions.
    DimensionsUnavailable,
    /// The (scaled) region has a non-positive size.
    NonPositiveSize {
        /// Scaled width.
        width: i64,
        /// Scaled height.
        height: i64,
    },
    /// The origin lies right of the image.
    OriginOutsideWidth {
        /// Effective x.
        x: i64,
        /// Image width.
        image_width: i64,
    },
    /// The origin lies below the image.
    OriginOutsideHeight {
        /// Effective y.
        y: i64,
        /// Image height.
        image_height: i64,
    },
}

/// Result of [`resolve_mask_region`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionResolution {
    /// A usable region.
    Region(MaskRegion),
    /// No region; the caller fails the masking request.
    Rejected(MaskRegionRejection),
}

/// How the configured region was mapped onto the probed dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbedDimensions {
    /// Probed width (<= 0 when unavailable).
    pub width: i64,
    /// Probed height (<= 0 when unavailable).
    pub height: i64,
}

fn scale(value: i64, ratio: f64, key: &'static str) -> VideoResult<i64> {
    // Python: int(round(value * ratio)) with value an int and ratio a float.
    #[allow(clippy::cast_precision_loss)]
    let product = value as f64 * ratio;
    python_round_to_i64(product)
        .ok_or_else(|| VideoError::validation(key, "scaled mask coordinate is out of range"))
}

/// `MaskApplication._resolve_mask_region` without the probe subprocess.
pub fn resolve_mask_region(
    default: MaskConfig,
    overrides: &CanonicalMaskOverrides,
    probed: ProbedDimensions,
) -> VideoResult<RegionResolution> {
    let config_image_width = overrides.resolve("image_width", default.image_width)?;
    let config_image_height = overrides.resolve("image_height", default.image_height)?;
    let configured_x = overrides.resolve("x", default.x)?;
    let configured_y = overrides.resolve("y", default.y)?;
    let configured_width = overrides.resolve("width", default.width)?;
    let configured_height = overrides.resolve("height", default.height)?;

    let (image_width, image_height) = if probed.width <= 0 || probed.height <= 0 {
        (config_image_width, config_image_height)
    } else {
        (probed.width, probed.height)
    };
    if image_width <= 0 || image_height <= 0 {
        return Ok(RegionResolution::Rejected(
            MaskRegionRejection::DimensionsUnavailable,
        ));
    }

    let rescale = config_image_width > 0
        && config_image_height > 0
        && (config_image_width != image_width || config_image_height != image_height);
    let (endoscope_x, endoscope_y, endoscope_width, endoscope_height) = if rescale {
        #[allow(clippy::cast_precision_loss)]
        let x_ratio = image_width as f64 / config_image_width as f64;
        #[allow(clippy::cast_precision_loss)]
        let y_ratio = image_height as f64 / config_image_height as f64;
        (
            scale(configured_x, x_ratio, "x")?,
            scale(configured_y, y_ratio, "y")?,
            scale(configured_width, x_ratio, "width")?,
            scale(configured_height, y_ratio, "height")?,
        )
    } else {
        (
            configured_x,
            configured_y,
            configured_width,
            configured_height,
        )
    };

    if endoscope_width <= 0 || endoscope_height <= 0 {
        return Ok(RegionResolution::Rejected(
            MaskRegionRejection::NonPositiveSize {
                width: endoscope_width,
                height: endoscope_height,
            },
        ));
    }
    let mask_x = endoscope_x.max(0);
    let mask_y = endoscope_y.max(0);
    if mask_x >= image_width {
        return Ok(RegionResolution::Rejected(
            MaskRegionRejection::OriginOutsideWidth {
                x: mask_x,
                image_width,
            },
        ));
    }
    let mask_width = endoscope_width.min(image_width - mask_x);
    if mask_y >= image_height {
        return Ok(RegionResolution::Rejected(
            MaskRegionRejection::OriginOutsideHeight {
                y: mask_y,
                image_height,
            },
        ));
    }
    let mask_height = endoscope_height.min(image_height - mask_y);

    // VideoMaskRegionCore validation raises (it is not a `None` return).
    if configured_x < 0 || configured_y < 0 {
        return Err(VideoError::validation(
            "mask_config",
            "configured x and y must be >= 0",
        ));
    }
    Ok(RegionResolution::Region(MaskRegion {
        x: mask_x,
        y: mask_y,
        width: mask_width,
        height: mask_height,
        image_width,
        image_height,
        configured_x,
        configured_y,
        configured_width,
        configured_height,
    }))
}

/// `MaskApplication._align_region_for_crop`: even origin and size.
///
/// `None` when the area collapses after alignment.
pub fn align_region_for_crop(region: MaskRegion) -> Option<MaskRegion> {
    let mut aligned = region;
    if aligned.x % 2 != 0 {
        aligned.x += 1;
        aligned.width -= 1;
    }
    if aligned.y % 2 != 0 {
        aligned.y += 1;
        aligned.height -= 1;
    }
    if aligned.width % 2 != 0 {
        aligned.width -= 1;
    }
    if aligned.height % 2 != 0 {
        aligned.height -= 1;
    }
    (aligned.width > 0 && aligned.height > 0).then_some(aligned)
}

/// The FFmpeg video filter for a region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskFilter {
    /// Apply this `-vf` expression.
    Filter(String),
    /// The region covers the whole frame; nothing needs masking. Without host
    /// hooks the Python copies the stream; with hooks it encodes `null`.
    Unchanged,
}

/// `MaskApplication._build_video_filter`.
///
/// A crop that collapses after even alignment is an error here; the Python
/// returned `""`, which made the caller copy the video unmasked.
pub fn build_mask_filter(region: MaskRegion, mode: MaskMode) -> VideoResult<MaskFilter> {
    match mode {
        MaskMode::Crop => {
            let aligned = align_region_for_crop(region).ok_or_else(|| {
                VideoError::validation("mask_region", "crop area is empty after even alignment")
            })?;
            if aligned.x == 0
                && aligned.y == 0
                && aligned.width == region.image_width
                && aligned.height == region.image_height
            {
                return Ok(MaskFilter::Unchanged);
            }
            Ok(MaskFilter::Filter(format!(
                "crop={}:{}:{}:{}",
                aligned.width, aligned.height, aligned.x, aligned.y
            )))
        }
        MaskMode::PreserveDimensions => {
            let mut filters: Vec<String> = Vec::new();
            if region.x > 0 {
                filters.push(format!("drawbox=0:0:{}:ih:color=black@1:t=fill", region.x));
            }
            let right_x = region.x + region.width;
            if right_x < region.image_width {
                filters.push(format!(
                    "drawbox={right_x}:0:iw-{right_x}:ih:color=black@1:t=fill"
                ));
            }
            if region.y > 0 {
                filters.push(format!("drawbox=0:0:iw:{}:color=black@1:t=fill", region.y));
            }
            let bottom_y = region.y + region.height;
            if bottom_y < region.image_height {
                filters.push(format!(
                    "drawbox=0:{bottom_y}:iw:ih-{bottom_y}:color=black@1:t=fill"
                ));
            }
            Ok(if filters.is_empty() {
                MaskFilter::Unchanged
            } else {
                MaskFilter::Filter(filters.join(","))
            })
        }
    }
}

/// The `-vf` expression for host-hooked masking: an unchanged region still
/// encodes (`null`) so the host observes an encoder receipt.
pub fn hooked_filter_expression(filter: &MaskFilter) -> &str {
    match filter {
        MaskFilter::Filter(expression) => expression,
        MaskFilter::Unchanged => "null",
    }
}

/// Output dimensions a masked video must have.
pub fn expected_output_dimensions(region: MaskRegion, mode: MaskMode) -> VideoResult<(i64, i64)> {
    match mode {
        MaskMode::PreserveDimensions => Ok((region.image_width, region.image_height)),
        MaskMode::Crop => align_region_for_crop(region)
            .map(|aligned| (aligned.width, aligned.height))
            .ok_or_else(|| {
                VideoError::validation("mask_region", "crop area is empty after even alignment")
            }),
    }
}

/// Outcome of comparing probed output dimensions with the expectation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimensionCheck {
    /// The output could not be probed.
    Unprobeable,
    /// Dimensions match.
    Match,
    /// Dimensions differ. The Python only logged this and reported success.
    Mismatch {
        /// Expected (width, height).
        expected: (i64, i64),
        /// Probed (width, height).
        actual: (i64, i64),
    },
}

/// `MaskApplication._verify_output_dimensions` as a typed comparison.
pub fn check_output_dimensions(expected: (i64, i64), probed: (i64, i64)) -> DimensionCheck {
    if probed.0 <= 0 || probed.1 <= 0 {
        DimensionCheck::Unprobeable
    } else if probed == expected {
        DimensionCheck::Match
    } else {
        DimensionCheck::Mismatch {
            expected,
            actual: probed,
        }
    }
}

/// `backfill_preserved_dimensions` decision before any encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackfillDecision {
    /// Source dimensions could not be probed.
    SourceUnprobeable,
    /// Anonymized dimensions could not be probed.
    AnonymizedUnprobeable,
    /// Nothing to repair.
    AlreadyValid,
    /// Dry run: a repair would be attempted.
    WouldRepair,
    /// Re-mask the source and replace the anonymized video.
    Repair,
}

impl BackfillDecision {
    /// The Python `DimensionBackfillResult.status` value.
    pub fn status(self) -> &'static str {
        match self {
            Self::SourceUnprobeable => "source_unprobeable",
            Self::AnonymizedUnprobeable => "anonymized_unprobeable",
            Self::AlreadyValid => "already_valid",
            Self::WouldRepair => "would_repair",
            Self::Repair => "repair",
        }
    }
}

/// Decides whether a cropped anonymized video needs a dimension backfill.
pub fn plan_dimension_backfill(
    source: (i64, i64),
    anonymized: (i64, i64),
    dry_run: bool,
) -> BackfillDecision {
    if source.0 <= 0 || source.1 <= 0 {
        BackfillDecision::SourceUnprobeable
    } else if anonymized.0 <= 0 || anonymized.1 <= 0 {
        BackfillDecision::AnonymizedUnprobeable
    } else if source == anonymized {
        BackfillDecision::AlreadyValid
    } else if dry_run {
        BackfillDecision::WouldRepair
    } else {
        BackfillDecision::Repair
    }
}

/// `{stem}.dimension-backfill.{pid}{suffix}` next to the anonymized video.
pub fn backfill_temp_output(anonymized: &Path, pid: u32) -> VideoResult<PathBuf> {
    let name = anonymized
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| VideoError::validation("anonymized_video", "path has no UTF-8 file name"))?;
    // Python pathlib: the suffix is the last ".ext" unless the name starts
    // with that dot or ends with a dot.
    let (stem, suffix) = match name.rfind('.') {
        Some(position) if position > 0 && position + 1 < name.len() => (
            name.get(..position).unwrap_or(name),
            name.get(position..).unwrap_or(""),
        ),
        _ => (name, ""),
    };
    Ok(anonymized.with_file_name(format!("{stem}.dimension-backfill.{pid}{suffix}")))
}

/// `VideoProcessor.mask_video` drawbox filter (explicit sizes, no `iw`/`ih`).
///
/// `None` when nothing is masked (the Python then stream-copies).
pub fn processor_mask_filter(config: MaskConfig) -> VideoResult<Option<String>> {
    let MaskConfig {
        x,
        y,
        width,
        height,
        image_width,
        image_height,
    } = config.validated()?;
    let mut boxes: Vec<String> = Vec::new();
    if x > 0 {
        boxes.push(format!(
            "drawbox=0:0:{x}:{image_height}:color=black@1:t=fill"
        ));
    }
    if x + width < image_width {
        boxes.push(format!(
            "drawbox={}:0:{}:{image_height}:color=black@1:t=fill",
            x + width,
            image_width - (x + width)
        ));
    }
    if y > 0 {
        boxes.push(format!("drawbox={x}:0:{width}:{y}:color=black@1:t=fill"));
    }
    if y + height < image_height {
        boxes.push(format!(
            "drawbox={x}:{}:{width}:{}:color=black@1:t=fill",
            y + height,
            image_height - (y + height)
        ));
    }
    Ok((!boxes.is_empty()).then(|| boxes.join(",")))
}

/// `MaskApplication._validated_source_frame_rate`.
pub fn validate_source_frame_rate(rate: Ratio<i64>) -> VideoResult<Ratio<i64>> {
    if *rate.numer() <= 0 || *rate.denom() <= 0 {
        return Err(VideoError::validation(
            "source_frame_rate",
            "source_frame_rate must be a positive rational frame rate",
        ));
    }
    Ok(rate)
}

/// Upper bound for ROI coordinates accepted by `_validate_roi`.
pub const ROI_COORDINATE_LIMIT: i64 = 5000;

/// `_validate_roi` decision on a normalised ROI box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoiValidity {
    /// Usable ROI.
    Valid,
    /// A negative coordinate.
    Negative,
    /// Zero width or height.
    Empty,
    /// A coordinate above [`ROI_COORDINATE_LIMIT`].
    TooLarge,
}

/// Bounds check of `FrameCleanerVideoMixin._validate_roi`.
pub fn validate_roi_bounds(x: i64, y: i64, width: i64, height: i64) -> RoiValidity {
    let values = [x, y, width, height];
    if values.iter().any(|value| *value < 0) {
        RoiValidity::Negative
    } else if width == 0 || height == 0 {
        RoiValidity::Empty
    } else if values.iter().any(|value| *value > ROI_COORDINATE_LIMIT) {
        RoiValidity::TooLarge
    } else {
        RoiValidity::Valid
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    const DEFAULT: MaskConfig = MaskConfig {
        x: 550,
        y: 0,
        width: 1350,
        height: 1080,
        image_width: 1920,
        image_height: 1080,
    };

    fn overrides(entries: &[(&str, ConfigValue)]) -> CanonicalMaskOverrides {
        let map: BTreeMap<String, ConfigValue> = entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect();
        CanonicalMaskOverrides::from_entries(&map)
    }

    fn region(entries: &[(&str, ConfigValue)], probed: (i64, i64)) -> RegionResolution {
        resolve_mask_region(
            DEFAULT,
            &overrides(entries),
            ProbedDimensions {
                width: probed.0,
                height: probed.1,
            },
        )
        .unwrap()
    }

    fn unwrap_region(resolution: RegionResolution) -> MaskRegion {
        match resolution {
            RegionResolution::Region(region) => region,
            RegionResolution::Rejected(rejection) => panic!("rejected: {rejection:?}"),
        }
    }

    #[test]
    fn default_region_on_matching_dimensions() {
        let resolved = unwrap_region(region(&[], (1920, 1080)));
        assert_eq!(
            (resolved.x, resolved.y, resolved.width, resolved.height),
            (550, 0, 1350, 1080)
        );
        assert_eq!(
            build_mask_filter(resolved, MaskMode::PreserveDimensions).unwrap(),
            MaskFilter::Filter(
                "drawbox=0:0:550:ih:color=black@1:t=fill,drawbox=1900:0:iw-1900:ih:color=black@1:t=fill"
                    .into()
            )
        );
        assert_eq!(
            build_mask_filter(resolved, MaskMode::Crop).unwrap(),
            MaskFilter::Filter("crop=1350:1080:550:0".into())
        );
    }

    #[test]
    fn legacy_keys_and_scaling() {
        let resolved = unwrap_region(region(
            &[
                ("endoscope_image_x", ConfigValue::Int(550)),
                ("endoscope_image_y", ConfigValue::Int(0)),
                ("endoscope_image_width", ConfigValue::Int(1350)),
                ("endoscope_image_height", ConfigValue::Int(1080)),
                ("x", ConfigValue::Missing),
            ],
            (960, 540),
        ));
        assert_eq!(
            (resolved.x, resolved.y, resolved.width, resolved.height),
            (275, 0, 675, 540)
        );
        assert_eq!(
            (resolved.configured_x, resolved.configured_width),
            (550, 1350)
        );
    }

    #[test]
    fn scaling_rounds_half_to_even() {
        // ratio 2.5: 1 -> 2.5 -> 2 ; 3 -> 7.5 -> 8
        let resolved = unwrap_region(
            resolve_mask_region(
                MaskConfig {
                    x: 1,
                    y: 1,
                    width: 3,
                    height: 1,
                    image_width: 4,
                    image_height: 4,
                },
                &CanonicalMaskOverrides::default(),
                ProbedDimensions {
                    width: 10,
                    height: 10,
                },
            )
            .unwrap(),
        );
        assert_eq!(
            (resolved.x, resolved.y, resolved.width, resolved.height),
            (2, 2, 8, 2)
        );
    }

    #[test]
    fn rejections_match_python_none_returns() {
        assert_eq!(
            region(&[("width", ConfigValue::Int(0))], (1920, 1080)),
            RegionResolution::Rejected(MaskRegionRejection::NonPositiveSize {
                width: 0,
                height: 1080
            })
        );
        assert_eq!(
            region(&[("x", ConfigValue::Int(1920))], (1920, 1080)),
            RegionResolution::Rejected(MaskRegionRejection::OriginOutsideWidth {
                x: 1920,
                image_width: 1920
            })
        );
        assert_eq!(
            region(&[("y", ConfigValue::Int(1080))], (1920, 1080)),
            RegionResolution::Rejected(MaskRegionRejection::OriginOutsideHeight {
                y: 1080,
                image_height: 1080
            })
        );
        assert_eq!(
            region(
                &[
                    ("image_width", ConfigValue::Int(0)),
                    ("image_height", ConfigValue::Int(0))
                ],
                (0, 0)
            ),
            RegionResolution::Rejected(MaskRegionRejection::DimensionsUnavailable)
        );
    }

    #[test]
    fn clamps_oversized_region() {
        let resolved = unwrap_region(region(&[("width", ConfigValue::Int(5000))], (1920, 1080)));
        assert_eq!(resolved.width, 1920 - 550);
    }

    #[test]
    fn coercion_is_loud_for_non_integers() {
        let resolved = unwrap_region(region(
            &[
                ("x", ConfigValue::Float(10.9)),
                ("y", ConfigValue::Text(" 4 ".into())),
            ],
            (1920, 1080),
        ));
        assert_eq!((resolved.x, resolved.y), (10, 4));
        for value in [
            ConfigValue::Float(f64::NAN),
            ConfigValue::Float(f64::INFINITY),
            ConfigValue::Text("abc".into()),
            ConfigValue::Unsupported("list".into()),
        ] {
            assert!(
                resolve_mask_region(
                    DEFAULT,
                    &overrides(&[("x", value.clone())]),
                    ProbedDimensions {
                        width: 1920,
                        height: 1080
                    }
                )
                .is_err(),
                "{value:?}"
            );
        }
        assert!(
            resolve_mask_region(
                DEFAULT,
                &overrides(&[("x", ConfigValue::Int(-5))]),
                ProbedDimensions {
                    width: 1920,
                    height: 1080
                }
            )
            .is_err()
        );
    }

    #[test]
    fn crop_alignment_and_collapse() {
        let base = MaskRegion {
            x: 1,
            y: 1,
            width: 5,
            height: 5,
            image_width: 10,
            image_height: 10,
            configured_x: 1,
            configured_y: 1,
            configured_width: 5,
            configured_height: 5,
        };
        let aligned = align_region_for_crop(base).unwrap();
        assert_eq!(
            (aligned.x, aligned.y, aligned.width, aligned.height),
            (2, 2, 4, 4)
        );
        let tiny = MaskRegion { width: 1, ..base };
        assert_eq!(align_region_for_crop(tiny), None);
        assert!(build_mask_filter(tiny, MaskMode::Crop).is_err());
        assert!(expected_output_dimensions(tiny, MaskMode::Crop).is_err());
        assert_eq!(
            expected_output_dimensions(tiny, MaskMode::PreserveDimensions).unwrap(),
            (10, 10)
        );
        let full = MaskRegion {
            x: 0,
            y: 0,
            width: 10,
            height: 10,
            ..base
        };
        assert_eq!(
            build_mask_filter(full, MaskMode::Crop).unwrap(),
            MaskFilter::Unchanged
        );
        assert_eq!(
            build_mask_filter(full, MaskMode::PreserveDimensions).unwrap(),
            MaskFilter::Unchanged
        );
        assert_eq!(hooked_filter_expression(&MaskFilter::Unchanged), "null");
    }

    #[test]
    fn all_four_boxes() {
        let inner = MaskRegion {
            x: 10,
            y: 20,
            width: 100,
            height: 80,
            image_width: 200,
            image_height: 160,
            configured_x: 10,
            configured_y: 20,
            configured_width: 100,
            configured_height: 80,
        };
        assert_eq!(
            build_mask_filter(inner, MaskMode::PreserveDimensions).unwrap(),
            MaskFilter::Filter(
                "drawbox=0:0:10:ih:color=black@1:t=fill,drawbox=110:0:iw-110:ih:color=black@1:t=fill,\
                 drawbox=0:0:iw:20:color=black@1:t=fill,drawbox=0:100:iw:ih-100:color=black@1:t=fill"
                    .into()
            )
        );
    }

    #[test]
    fn processor_filter_matches_python() {
        let config = MaskConfig {
            x: 10,
            y: 20,
            width: 100,
            height: 80,
            image_width: 200,
            image_height: 160,
        };
        assert_eq!(
            processor_mask_filter(config).unwrap().unwrap(),
            "drawbox=0:0:10:160:color=black@1:t=fill,drawbox=110:0:90:160:color=black@1:t=fill,\
             drawbox=10:0:100:20:color=black@1:t=fill,drawbox=10:100:100:60:color=black@1:t=fill"
        );
        let full = MaskConfig {
            x: 0,
            y: 0,
            width: 200,
            height: 160,
            image_width: 200,
            image_height: 160,
        };
        assert_eq!(processor_mask_filter(full).unwrap(), None);
        assert!(
            processor_mask_filter(MaskConfig {
                width: 300,
                ..config
            })
            .is_err()
        );
        assert!(processor_mask_filter(MaskConfig { x: -1, ..config }).is_err());
    }

    #[test]
    fn dimension_checks_and_backfill() {
        assert_eq!(
            check_output_dimensions((10, 10), (0, 10)),
            DimensionCheck::Unprobeable
        );
        assert_eq!(
            check_output_dimensions((10, 10), (10, 10)),
            DimensionCheck::Match
        );
        assert_eq!(
            check_output_dimensions((10, 10), (8, 10)),
            DimensionCheck::Mismatch {
                expected: (10, 10),
                actual: (8, 10)
            }
        );
        assert_eq!(
            plan_dimension_backfill((0, 1), (1, 1), false),
            BackfillDecision::SourceUnprobeable
        );
        assert_eq!(
            plan_dimension_backfill((1, 1), (0, 1), false),
            BackfillDecision::AnonymizedUnprobeable
        );
        assert_eq!(
            plan_dimension_backfill((2, 2), (2, 2), false),
            BackfillDecision::AlreadyValid
        );
        assert_eq!(
            plan_dimension_backfill((2, 2), (1, 1), true),
            BackfillDecision::WouldRepair
        );
        assert_eq!(
            plan_dimension_backfill((2, 2), (1, 1), false),
            BackfillDecision::Repair
        );
    }

    #[test]
    fn backfill_temp_names_follow_pathlib() {
        let path = |name: &str| backfill_temp_output(Path::new(name), 42).unwrap();
        assert_eq!(
            path("/a/out.mp4"),
            PathBuf::from("/a/out.dimension-backfill.42.mp4")
        );
        assert_eq!(
            path("/a/out.tar.mp4"),
            PathBuf::from("/a/out.tar.dimension-backfill.42.mp4")
        );
        assert_eq!(
            path("/a/.hidden"),
            PathBuf::from("/a/.hidden.dimension-backfill.42")
        );
        assert_eq!(
            path("/a/noext"),
            PathBuf::from("/a/noext.dimension-backfill.42")
        );
    }

    #[test]
    fn misc_validators() {
        assert!(validate_source_frame_rate(Ratio::new(30000, 1001)).is_ok());
        assert!(validate_source_frame_rate(Ratio::new(0, 1)).is_err());
        assert!(validate_source_frame_rate(Ratio::new(-1, 1)).is_err());
        assert_eq!(MaskMode::parse("crop").unwrap(), MaskMode::Crop);
        assert!(MaskMode::parse("CROP").is_err());
        assert_eq!(validate_roi_bounds(0, 0, 10, 10), RoiValidity::Valid);
        assert_eq!(validate_roi_bounds(-1, 0, 10, 10), RoiValidity::Negative);
        assert_eq!(validate_roi_bounds(0, 0, 0, 10), RoiValidity::Empty);
        assert_eq!(validate_roi_bounds(0, 0, 5001, 10), RoiValidity::TooLarge);
        assert_eq!(
            validate_roi_bounds(5000, 5000, 5000, 5000),
            RoiValidity::Valid
        );
    }
}
