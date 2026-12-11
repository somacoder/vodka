//! Live configuration, environment overrides, and hot-reloaded `dlss5.ini`
//! for DLSS 5 Neural Rendering (`crate::dlssnr`).
//!
//! Precedence (highest wins):
//! 1. Live `F10` / `F11` changes made after the last `dlss5.ini` reload (or
//!    re-applied when `dlss5.ini` changes on disk — whichever changed last).
//! 2. `dlss5.ini` beside `settings.ini` (polled at most once per second via
//!    file mtime, zero per-frame disk I/O).
//! 3. `settings.ini` (`dlss_nr*` keys via `larp_hle::settings`).
//! 4. Environment variables: only `LARP_DLSS_NR` (on/off),
//!    `LARP_DLSS_NR_PATH` (DLL location) and the HDR bridge's
//!    `LARP_DLSS_NR_HDR` / `LARP_DLSS_NR_HDR_CURVE`; all other tuning lives in
//!    `dlss5.ini` / `F10`.
//! 5. Safe defaults (`enabled = false`, Preset B, Remix-recommended strengths).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

/// Debounce window before create-time changes (`preset`, `passes`, `format`)
/// rebuild the NGX feature, preventing driver latch exhaustion while scrolling
/// values in `F10`.
pub(crate) const REBUILD_DEBOUNCE: Duration = Duration::from_millis(250);

/// How often `dlss5.ini` mtime is checked for live edits.
const INI_POLL_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Direct,
    Ngx,
}

impl Backend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "direct" | "compat" | "opennr" => Some(Self::Direct),
            "ngx" | "official" | "driver" => Some(Self::Ngx),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Ngx => "ngx",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Default = 0,
    A = 1,
    B = 2,
}

impl Preset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "default" => Some(Self::Default),
            "1" | "a" | "preset_a" | "main" => Some(Self::A),
            "2" | "b" | "preset_b" | "fast" | "light" => Some(Self::B),
            _ => None,
        }
    }

    pub const fn from_code(v: u32) -> Self {
        match v {
            0 => Self::Default,
            1 => Self::A,
            _ => Self::B,
        }
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Default => "Def",
            Self::A => "A",
            Self::B => "B",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    Default = 0,
    Natural = 1,
    Cinematic = 2,
}

impl Style {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "default" | "a" => Some(Self::Default),
            "1" | "natural" | "b" => Some(Self::Natural),
            "2" | "cinematic" | "c" => Some(Self::Cinematic),
            _ => None,
        }
    }

    pub const fn from_code(v: u32) -> Self {
        match v {
            1 => Self::Natural,
            2 => Self::Cinematic,
            _ => Self::Default,
        }
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Default => "Def",
            Self::Natural => "Nat",
            Self::Cinematic => "Cin",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskBlend {
    None = 0,
    Mean = 1,
    Min = 2,
    Max = 3,
}

impl MaskBlend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "none" => Some(Self::None),
            "1" | "mean" => Some(Self::Mean),
            "2" | "min" => Some(Self::Min),
            "3" | "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub const fn from_code(v: u32) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Mean,
            3 => Self::Max,
            _ => Self::Min,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFormat {
    Fp16,
    Rgba8,
}

impl ColorFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "rgba16f" | "f16" | "16" => Some(Self::Fp16),
            "rgba8" | "u8" | "8" | "unorm8" => Some(Self::Rgba8),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    Direct = 0,
    Mix = 1,
    Ratio = 2,
}

impl BlendMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "direct" | "replace" => Some(Self::Direct),
            "1" | "mix" | "lerp" | "blend" => Some(Self::Mix),
            "2" | "ratio" | "luma" => Some(Self::Ratio),
            _ => None,
        }
    }

    pub const fn from_code(v: u32) -> Self {
        match v {
            1 => Self::Mix,
            2 => Self::Ratio,
            _ => Self::Direct,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthMode {
    Engine = 0,
    Inverted = 1,
    Normal = 2,
    Off = 3,
}

impl DepthMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "engine" | "auto" => Some(Self::Engine),
            "1" | "inverted" | "inv" | "reversed" => Some(Self::Inverted),
            "2" | "normal" | "non_inverted" | "forward" => Some(Self::Normal),
            "3" | "off" | "none" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }

    pub const fn from_code(v: u32) -> Self {
        match v {
            1 => Self::Inverted,
            2 => Self::Normal,
            3 => Self::Off,
            _ => Self::Engine,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MvecMode {
    Engine = 0,
    Invert = 1,
    InvertX = 2,
    InvertY = 3,
    Zero = 4,
    Off = 5,
}

impl MvecMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "engine" | "auto" => Some(Self::Engine),
            "1" | "invert" | "flip" => Some(Self::Invert),
            "2" | "invert_x" | "flip_x" => Some(Self::InvertX),
            "3" | "invert_y" | "flip_y" => Some(Self::InvertY),
            "4" | "zero" => Some(Self::Zero),
            "5" | "off" | "none" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }

    pub const fn from_code(v: u32) -> Self {
        match v {
            1 => Self::Invert,
            2 => Self::InvertX,
            3 => Self::InvertY,
            4 => Self::Zero,
            5 => Self::Off,
            _ => Self::Engine,
        }
    }
}

/// Complete DLSS 5 Neural Rendering configuration snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub enabled: bool,
    pub backend: Backend,
    pub dll_path: Option<PathBuf>,
    pub allow_unverified: bool,
    pub preset: Preset,
    pub style: Style,
    pub intensity: f32,
    pub local_tone: f32,
    pub local_structure: f32,
    pub auto_mask: bool,
    pub skin_structure: f32,
    pub mask_blend: MaskBlend,
    pub passes: u32,
    pub color_format: ColorFormat,
    pub blend_mode: BlendMode,
    pub mix_amount: f32,
    pub depth_mode: DepthMode,
    pub mvec_mode: MvecMode,
    pub mvec_scale_mul: [f32; 2],
    pub compare_split: f32,
    pub hud_delta_gain: f32,
    pub control_mask_rgb: Option<[f32; 3]>,
    /// HDR bridge (`LARP_DLSS_NR_HDR`, `hdr_bridge`): with an HDR10 picture, NR works on a tone mapped SDR copy.
    pub hdr_bridge: bool,
    /// `LARP_DLSS_NR_HDR_CURVE`, `hdr_bridge_curve`: `channel` (default) or `maxrgb`.
    pub hdr_bridge_max_rgb: bool,
    /// `scale`: NR runs at this part of the output's size
    /// (0.25..1), and only its change is filtered up onto the full picture.
    pub scale: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: Backend::Auto,
            dll_path: None,
            allow_unverified: false,
            preset: Preset::B,
            // Safe colour defaults: `natural`, no local tone mapping and a 60% mix
            // keep the title's grade (the model's `default` style with local tone
            // 0.5 shifted hues and crushed shadows in SDR on the 5090 runs).
            style: Style::Natural,
            intensity: 1.0,
            local_tone: 0.0,
            local_structure: 0.8,
            auto_mask: true,
            skin_structure: 0.5,
            mask_blend: MaskBlend::Min,
            passes: 1,
            color_format: ColorFormat::Fp16,
            blend_mode: BlendMode::Mix,
            mix_amount: 0.6,
            depth_mode: DepthMode::Engine,
            mvec_mode: MvecMode::Engine,
            mvec_scale_mul: [1.0, 1.0],
            compare_split: 0.0,
            hud_delta_gain: 64.0,
            control_mask_rgb: None,
            hdr_bridge: false,
            hdr_bridge_max_rgb: false,
            scale: 1.0,
        }
    }
}

/// Fields whose change requires rebuilding the NGX feature handle.
///
/// In `nvngx_dlssnr.dll` `310.9.16`, the model latches its tuning parameters
/// (`Style`, `Intensity`, `LocalToneStrength`, `LocalStructureStrength`,
/// `SkinStructureStrength`, `UseAutoMask`) at `CreateFeature(18)` time; values
/// written only at `EvaluateFeature` are ignored by the `310.9.16` runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BuildKey {
    pub preset: Preset,
    pub style: Style,
    pub intensity_q: u16,
    pub local_tone_q: u16,
    pub local_structure_q: u16,
    pub auto_mask: bool,
    pub skin_structure_q: i16,
    pub passes: u32,
    pub color_format: ColorFormat,
}

fn quantize_u16(v: f32) -> u16 {
    (v.clamp(0.0, 2.0) * 1000.0).round() as u16
}

fn quantize_skin(v: f32) -> i16 {
    if v < 0.0 {
        -1
    } else {
        (v.clamp(0.0, 2.0) * 1000.0).round() as i16
    }
}

impl Config {
    pub(crate) fn build_key(&self) -> BuildKey {
        BuildKey {
            preset: self.preset,
            style: self.style,
            intensity_q: quantize_u16(self.intensity),
            local_tone_q: quantize_u16(self.local_tone),
            local_structure_q: quantize_u16(self.local_structure),
            auto_mask: self.auto_mask,
            skin_structure_q: quantize_skin(self.skin_structure),
            passes: self.passes.clamp(1, 2),
            color_format: self.color_format,
        }
    }

    /// True if any evaluate-time NGX input changed (meaning we should pulse
    /// `DLSSNR.Reset = 1` for one frame).
    pub(crate) fn eval_changed(&self, other: &Self) -> bool {
        self.style != other.style
            || (self.intensity - other.intensity).abs() > 1e-4
            || (self.local_tone - other.local_tone).abs() > 1e-4
            || (self.local_structure - other.local_structure).abs() > 1e-4
            || self.auto_mask != other.auto_mask
            || (self.skin_structure - other.skin_structure).abs() > 1e-4
            || self.mask_blend != other.mask_blend
            || self.depth_mode != other.depth_mode
            || self.mvec_mode != other.mvec_mode
            || (self.mvec_scale_mul[0] - other.mvec_scale_mul[0]).abs() > 1e-4
            || (self.mvec_scale_mul[1] - other.mvec_scale_mul[1]).abs() > 1e-4
            || self.control_mask_rgb != other.control_mask_rgb
            || self.hdr_bridge != other.hdr_bridge
            || self.hdr_bridge_max_rgb != other.hdr_bridge_max_rgb
    }

    pub(crate) fn apply_env(&mut self) {
        self.apply_env_with(|k| std::env::var(k).ok());
    }

    pub(crate) fn apply_env_with(&mut self, get: impl Fn(&str) -> Option<String>) {
        if let Some(v) = get("LARP_DLSS_NR").and_then(|s| parse_bool(&s)) {
            self.enabled = v;
        }
        if let Some(v) = get("LARP_DLSS_NR_PATH")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
        {
            self.dll_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get("LARP_DLSS_NR_HDR").and_then(|s| parse_bool(&s)) {
            self.hdr_bridge = v;
        }
        if let Some(v) = get("LARP_DLSS_NR_HDR_CURVE").and_then(|s| parse_curve(&s)) {
            self.hdr_bridge_max_rgb = v;
        }
    }

    /// Parses a `dlss5.ini` body into `self`, returning one-shot flags
    /// `(force_rebuild, force_reset)`.
    pub(crate) fn apply_ini_text(&mut self, text: &str) -> (bool, bool) {
        let mut force_rebuild = false;
        let mut force_reset = false;
        for raw in text.lines() {
            let line = raw
                .split('#')
                .next()
                .unwrap_or("")
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if val.is_empty()
                || val.eq_ignore_ascii_case("default")
                    && matches!(key.as_str(), "dll_path" | "control_mask_rgb")
            {
                continue;
            }
            match key.as_str() {
                "enabled" => {
                    if let Some(b) = parse_bool(val) {
                        self.enabled = b;
                    }
                }
                "backend" => {
                    if let Some(b) = Backend::parse(val) {
                        self.backend = b;
                    }
                }
                "dll_path" => {
                    let trimmed = val.trim_matches('"');
                    if !trimmed.is_empty() {
                        self.dll_path = Some(PathBuf::from(trimmed));
                    }
                }
                "allow_unverified" => {
                    if let Some(b) = parse_bool(val) {
                        self.allow_unverified = b;
                    }
                }
                "preset" => {
                    if let Some(p) = Preset::parse(val) {
                        self.preset = p;
                    }
                }
                "style" => {
                    if let Some(s) = Style::parse(val) {
                        self.style = s;
                    }
                }
                "intensity" => {
                    if let Some(f) = parse_strength(val) {
                        self.intensity = f;
                    }
                }
                "local_tone" => {
                    if let Some(f) = parse_strength(val) {
                        self.local_tone = f;
                    }
                }
                "local_structure" => {
                    if let Some(f) = parse_strength(val) {
                        self.local_structure = f;
                    }
                }
                "auto_mask" => {
                    if let Some(b) = parse_bool(val) {
                        self.auto_mask = b;
                    }
                }
                "skin_structure" => {
                    if let Some(f) = parse_skin(val) {
                        self.skin_structure = f;
                    }
                }
                "mask_blend" => {
                    if let Some(m) = MaskBlend::parse(val) {
                        self.mask_blend = m;
                    }
                }
                "passes" => {
                    if let Ok(n) = val.parse::<u32>() {
                        self.passes = n.clamp(1, 2);
                    }
                }
                "color_format" => {
                    if let Some(f) = ColorFormat::parse(val) {
                        self.color_format = f;
                    }
                }
                "blend_mode" => {
                    if let Some(m) = BlendMode::parse(val) {
                        self.blend_mode = m;
                    }
                }
                "mix_amount" => {
                    if let Some(f) = parse_unit(val) {
                        self.mix_amount = f;
                    }
                }
                "depth_mode" => {
                    if let Some(m) = DepthMode::parse(val) {
                        self.depth_mode = m;
                    }
                }
                "mvec_mode" => {
                    if let Some(m) = MvecMode::parse(val) {
                        self.mvec_mode = m;
                    }
                }
                "mvec_scale_x" => {
                    if let Some(f) = parse_finite(val) {
                        self.mvec_scale_mul[0] = f.clamp(-16.0, 16.0);
                    }
                }
                "mvec_scale_y" => {
                    if let Some(f) = parse_finite(val) {
                        self.mvec_scale_mul[1] = f.clamp(-16.0, 16.0);
                    }
                }
                "compare_split" => {
                    if let Some(f) = parse_unit(val) {
                        self.compare_split = f;
                    }
                }
                "hud_delta_gain" => {
                    if let Some(f) = parse_finite(val) {
                        self.hud_delta_gain = f.clamp(1.0, 256.0);
                    }
                }
                "scale" => {
                    if let Some(f) = parse_finite(val) {
                        self.scale = f.clamp(0.25, 1.0);
                    }
                }
                    "hdr_bridge" => {
                        if let Some(b) = parse_bool(val) {
                            self.hdr_bridge = b;
                        }
                    }
                    "hdr_bridge_curve" => {
                        if let Some(b) = parse_curve(val) {
                            self.hdr_bridge_max_rgb = b;
                        }
                    }
                "control_mask_rgb" => {
                    if matches!(val.to_ascii_lowercase().as_str(), "off" | "none" | "0") {
                        self.control_mask_rgb = None;
                    } else if let Some(rgb) = parse_rgb(val) {
                        self.control_mask_rgb = Some(rgb);
                    }
                }
                "force_rebuild" => {
                    if parse_bool(val) == Some(true) {
                        force_rebuild = true;
                    }
                }
                "force_reset" => {
                    if parse_bool(val) == Some(true) {
                        force_reset = true;
                    }
                }
                _ => {}
            }
        }
        (force_rebuild, force_reset)
    }
}

/// `hdr_bridge_curve`: `maxrgb` -> true, `channel` -> false.
fn parse_curve(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "maxrgb" | "max_rgb" | "max-rgb" => Some(true),
        "channel" | "per_channel" => Some(false),
        _ => None,
    }
}

pub(crate) fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn parse_finite(s: &str) -> Option<f32> {
    let f = s.trim().parse::<f32>().ok()?;
    f.is_finite().then_some(f)
}

fn parse_unit(s: &str) -> Option<f32> {
    let trimmed = s.trim();
    if let Some(pct) = trimmed.strip_suffix('%') {
        return parse_finite(pct).map(|v| (v / 100.0).clamp(0.0, 1.0));
    }
    parse_finite(trimmed).map(|v| v.clamp(0.0, 1.0))
}

fn parse_strength(s: &str) -> Option<f32> {
    let trimmed = s.trim();
    if let Some(pct) = trimmed.strip_suffix('%') {
        return parse_finite(pct).map(|v| (v / 100.0).clamp(0.0, 2.0));
    }
    parse_finite(trimmed).map(|v| v.clamp(0.0, 2.0))
}

fn parse_skin(s: &str) -> Option<f32> {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("follow") || trimmed.eq_ignore_ascii_case("auto") {
        return Some(-1.0);
    }
    if let Some(pct) = trimmed.strip_suffix('%') {
        let v = parse_finite(pct)? / 100.0;
        return Some(if v < 0.0 { -1.0 } else { v.clamp(0.0, 2.0) });
    }
    let v = parse_finite(trimmed)?;
    Some(if v < 0.0 { -1.0 } else { v.clamp(0.0, 2.0) })
}

fn parse_rgb(s: &str) -> Option<[f32; 3]> {
    let parts: Vec<f32> = s.split(',').filter_map(parse_unit).collect();
    if parts.len() == 3 {
        Some([parts[0], parts[1], parts[2]])
    } else {
        None
    }
}

/// Default template written to `dlss5.ini` on first enable if the file does
/// not already exist, so every live-tunable variable is self-documented.
pub(crate) const INI_TEMPLATE: &str = "\
# DLSS 5 Neural Rendering (DLSS-NR) live configuration for VODKA
# Edited values reload automatically within ~1 second while the game is running.
# Lines starting with '#' are comments; leave commented to follow F10 / settings.ini.

[dlss5]
# enabled = off
# backend = auto             # auto | direct (RTX 40/30/20 openNR) | ngx (RTX 50 official)
# dll_path =                 # optional explicit path to nvngx_dlssnr.dll
# allow_unverified = off     # allow non-golden SHA-256 nvngx_dlssnr.dll builds

# Model & Quality (create-time; debounced 250ms rebuild)
# preset = B                 # B (fast 310.9.16 lightweight) | A (main) | default
# passes = 1                 # 1 | 2
# color_format = fp16        # fp16 | rgba8

# Appearance (model tuning rebuilds after a 250ms debounce)
# style = natural            # default | natural | cinematic
# intensity = 1.00           # 0.00..2.00
# local_tone = 0.00          # 0.00..2.00
# local_structure = 0.80     # 0.00..2.00
# auto_mask = on             # on | off (built-in character/skin mask)
# skin_structure = 0.50      # follow (-1) | 0.00..2.00
# mask_blend = min           # min | none | mean | max
# control_mask_rgb = off     # off | r,g,b (e.g. 1.0,1.0,1.0)

# Composition & Guide Buffers (live testing switches)
# blend_mode = mix           # direct | mix | ratio
# mix_amount = 0.60          # 0.00..1.00 (used when blend_mode = mix or ratio)
# depth_mode = engine        # engine | inverted | normal | off
# mvec_mode = engine         # engine | invert | invert_x | invert_y | zero | off
# mvec_scale_x = 1.0         # extra multiplier on engine MVecScaleX
# mvec_scale_y = 1.0         # extra multiplier on engine MVecScaleY
# hud_delta_gain = 64.0      # single-plane HUD re-composite sensitivity (1..256)
# compare_split = 0.0        # 0.0..1.0 (left = original, right = DLSS 5; Ctrl+F11 toggles 0.5)
# scale = 1.0                # 0.25..1.0: NR runs at this part of the output's size and only its change
#                            # is filtered up onto the full picture (1.0: as before)

# HDR10 (LARP_HDR=1)
# hdr_bridge = off           # on: NR gets a tone mapped SDR copy of the PQ picture and only its change
#                            # comes back (linear light, faded out from 1x to 2x paper white); off: as before
# hdr_bridge_curve = channel # maxrgb: the shoulder keeps the colour ratios (NR's saturation change
#                            # is not amplified in bright areas); channel: per channel, as before

# One-shot debug triggers (set to 1 and save to trigger once)
# force_rebuild = 0
# force_reset = 0
";

/// Live configuration state shared across UI, hotkeys, and render threads.
pub(crate) struct Store {
    config: Config,
    ini_path: Option<PathBuf>,
    ini_mtime: Option<SystemTime>,
    last_poll: Option<Instant>,
    template_written: bool,
    pub(crate) eval_epoch: u64,
    pub(crate) rebuild_epoch: u64,
    pub(crate) applied_build: BuildKey,
    pub(crate) pending_rebuild_at: Option<Instant>,
    pub(crate) force_rebuild: bool,
    pub(crate) force_reset: bool,
}

impl Store {
    fn new() -> Self {
        let mut config = Config::default();
        config.apply_env();
        let applied_build = config.build_key();
        Self {
            config,
            ini_path: None,
            ini_mtime: None,
            last_poll: None,
            template_written: false,
            eval_epoch: 0,
            rebuild_epoch: 0,
            applied_build,
            pending_rebuild_at: None,
            force_rebuild: false,
            force_reset: false,
        }
    }

    pub(crate) fn snapshot(&self) -> Config {
        self.config.clone()
    }

    /// Updates config via `mutate`, recording whether evaluate reset or
    /// debounced feature rebuild is needed.
    pub(crate) fn update(&mut self, now: Instant, mutate: impl FnOnce(&mut Config)) {
        let before = self.config.clone();
        mutate(&mut self.config);
        self.record_diff(&before, now, false, false);
    }

    fn record_diff(
        &mut self,
        before: &Config,
        now: Instant,
        force_rebuild: bool,
        force_reset: bool,
    ) {
        if self.config.eval_changed(before) || force_reset {
            self.eval_epoch = self.eval_epoch.wrapping_add(1);
            self.force_reset |= force_reset;
        }
        let next_key = self.config.build_key();
        if next_key != self.applied_build || force_rebuild {
            self.pending_rebuild_at = Some(now + REBUILD_DEBOUNCE);
            if force_rebuild {
                self.force_rebuild = true;
            }
        }
        ENABLED_FAST.store(self.config.enabled, Ordering::Relaxed);
    }

    /// Called once per frame on the present path: polls `dlss5.ini` at most
    /// once per second and advances debounced rebuilds when due.
    pub(crate) fn poll(&mut self, now: Instant) {
        let should_poll = self
            .last_poll
            .is_none_or(|t| now.duration_since(t) >= INI_POLL_INTERVAL);
        if should_poll {
            self.last_poll = Some(now);
            self.reload_ini_if_changed(now);
        }
        if let Some(due) = self.pending_rebuild_at
            && now >= due
        {
            self.pending_rebuild_at = None;
            self.applied_build = self.config.build_key();
            self.rebuild_epoch = self.rebuild_epoch.wrapping_add(1);
        }
    }

    pub(crate) fn set_ini_path(&mut self, path: PathBuf) {
        self.ini_path = Some(path);
        self.ini_mtime = None;
        self.last_poll = None;
        self.reload_ini_if_changed(Instant::now());
    }

    pub(crate) fn ensure_template(&mut self) {
        if self.template_written {
            return;
        }
        let Some(path) = &self.ini_path else { return };
        if !path.exists() {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if std::fs::write(path, INI_TEMPLATE).is_ok() {
                tracing::info!(path = %path.display(), "dlssnr: wrote live config template dlss5.ini");
                self.ini_mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
            }
        }
        self.template_written = true;
    }

    fn reload_ini_if_changed(&mut self, now: Instant) {
        let Some(path) = self.ini_path.clone() else {
            return;
        };
        let Ok(meta) = std::fs::metadata(&path) else {
            return;
        };
        let Ok(mtime) = meta.modified() else { return };
        if self.ini_mtime == Some(mtime) {
            return;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        self.ini_mtime = Some(mtime);
        let before = self.config.clone();
        let (force_rebuild, force_reset) = self.config.apply_ini_text(&text);
        self.record_diff(&before, now, force_rebuild, force_reset);
        if self.config != before || force_rebuild || force_reset {
            tracing::info!(
                path = %path.display(),
                enabled = self.config.enabled,
                preset = self.config.preset.short_name(),
                style = self.config.style.short_name(),
                intensity = self.config.intensity,
                split = self.config.compare_split,
                force_rebuild,
                force_reset,
                "dlssnr: reloaded live configuration from dlss5.ini"
            );
        }
    }
}

/// Fast lock-free check used on dispatch and present paths.
static ENABLED_FAST: AtomicBool = AtomicBool::new(false);

static STORE: OnceLock<Mutex<Store>> = OnceLock::new();

pub(crate) fn store() -> std::sync::MutexGuard<'static, Store> {
    STORE
        .get_or_init(|| {
            let s = Store::new();
            ENABLED_FAST.store(s.config.enabled, Ordering::Relaxed);
            Mutex::new(s)
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(crate) fn enabled_fast() -> bool {
    // Ensure env-driven default has been read at least once.
    if STORE.get().is_none() {
        drop(store());
    }
    ENABLED_FAST.load(Ordering::Relaxed)
}

/// The settings that differ between `before` and `after`, as
/// `name old -> new` joined by `, `; empty when none does.
pub(crate) fn changes(before: &Config, after: &Config) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut f = |name: &str, a: String, b: String| {
        if a != b {
            out.push(format!("{name} {a} -> {b}"));
        }
    };
    f(
        "enabled",
        before.enabled.to_string(),
        after.enabled.to_string(),
    );
    f(
        "preset",
        before.preset.short_name().into(),
        after.preset.short_name().into(),
    );
    f(
        "style",
        before.style.short_name().into(),
        after.style.short_name().into(),
    );
    f(
        "intensity",
        format!("{:.2}", before.intensity),
        format!("{:.2}", after.intensity),
    );
    f(
        "local_tone",
        format!("{:.2}", before.local_tone),
        format!("{:.2}", after.local_tone),
    );
    f(
        "local_structure",
        format!("{:.2}", before.local_structure),
        format!("{:.2}", after.local_structure),
    );
    f(
        "auto_mask",
        before.auto_mask.to_string(),
        after.auto_mask.to_string(),
    );
    f(
        "skin_structure",
        format!("{:.2}", before.skin_structure),
        format!("{:.2}", after.skin_structure),
    );
    f(
        "mask_blend",
        format!("{:?}", before.mask_blend),
        format!("{:?}", after.mask_blend),
    );
    f(
        "passes",
        before.passes.to_string(),
        after.passes.to_string(),
    );
    f(
        "blend_mode",
        format!("{:?}", before.blend_mode),
        format!("{:?}", after.blend_mode),
    );
    f(
        "mix_amount",
        format!("{:.2}", before.mix_amount),
        format!("{:.2}", after.mix_amount),
    );
    f(
        "depth_mode",
        format!("{:?}", before.depth_mode),
        format!("{:?}", after.depth_mode),
    );
    f(
        "mvec_mode",
        format!("{:?}", before.mvec_mode),
        format!("{:?}", after.mvec_mode),
    );
    f(
        "compare_split",
        format!("{:.2}", before.compare_split),
        format!("{:.2}", after.compare_split),
    );
    f(
        "scale",
        format!("{:.2}", before.scale),
        format!("{:.2}", after.scale),
    );
    out.join(", ")
}

pub(crate) fn default_ini_path(settings_path: &Path) -> PathBuf {
    settings_path.with_file_name("dlss5.ini")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_latched_change_asks_for_a_rebuild_and_a_blend_change_does_not() {
        let mut store = Store::new();
        let t0 = Instant::now();
        store.update(t0, |c| c.local_tone = 0.2);
        assert!(
            store.pending_rebuild_at.is_some(),
            "local tone latches at CreateFeature: rebuild"
        );
        store.poll(t0 + REBUILD_DEBOUNCE);
        assert_eq!(
            store.applied_build,
            store.snapshot().build_key(),
            "the rebuild takes the new value"
        );
        let epoch = store.rebuild_epoch;
        store.update(t0, |c| c.mix_amount = 0.85);
        assert!(
            store.pending_rebuild_at.is_none(),
            "mix is applied at evaluate, no rebuild"
        );
        assert_eq!(store.rebuild_epoch, epoch);
        assert!((store.snapshot().mix_amount - 0.85).abs() < 1e-6);
    }

    #[test]
    fn changes_names_each_setting_old_to_new() {
        let a = Config::default();
        let mut b = a.clone();
        b.local_tone = 0.2;
        b.mix_amount = 0.85;
        assert_eq!(
            changes(&a, &b),
            "local_tone 0.00 -> 0.20, mix_amount 0.60 -> 0.85"
        );
        assert_eq!(changes(&a, &a), "");
    }

    #[test]
    fn env_sets_only_switch_and_path_and_ini_covers_all_tuning_knobs() {
        let mut cfg = Config::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.preset, Preset::B);
        assert_eq!(cfg.style, Style::Natural);
        assert!(cfg.local_tone.abs() < 1e-6);
        assert_eq!(cfg.blend_mode, BlendMode::Mix);
        assert!((cfg.mix_amount - 0.6).abs() < 1e-6);
        assert!((cfg.local_structure - 0.8).abs() < 1e-6);

        // Only the switch and the DLL path come from the environment; tuning
        // names are ignored so dlss5.ini / F10 stay the one place to tune.
        cfg.apply_env_with(|k| match k {
            "LARP_DLSS_NR" => Some("1".into()),
            "LARP_DLSS_NR_PATH" => Some(r"C:\nr\nvngx_dlssnr.dll".into()),
            "LARP_DLSS_NR_PRESET" => Some("A".into()),
            "LARP_DLSS_NR_STYLE" => Some("cinematic".into()),
            "LARP_DLSS_NR_ALLOW_UNVERIFIED" => Some("1".into()),
            _ => None,
        });
        assert!(cfg.enabled);
        assert_eq!(cfg.dll_path, Some(PathBuf::from(r"C:\nr\nvngx_dlssnr.dll")));
        assert_eq!(cfg.preset, Preset::B);
        assert_eq!(cfg.style, Style::Natural);
        assert!(!cfg.allow_unverified);

        let (rebuild, reset) = cfg.apply_ini_text(
            "
            [dlss5]
            # comment
            enabled = on
            preset = B
            style = natural
            intensity = 0.65
            local_tone = 0.45
            local_structure = 0.85
            auto_mask = off
            skin_structure = 0.4
            mask_blend = max
            blend_mode = ratio
            mix_amount = 0.75
            depth_mode = inverted
            mvec_mode = invert_y
            mvec_scale_x = -1.0
            mvec_scale_y = 2.0
            hud_delta_gain = 48
            control_mask_rgb = 1.0, 0.5, 0.25
            force_rebuild = 1
            force_reset = true
            ",
        );
        assert!(rebuild);
        assert!(reset);
        assert_eq!(cfg.preset, Preset::B);
        assert_eq!(cfg.style, Style::Natural);
        assert!((cfg.intensity - 0.65).abs() < 1e-6);
        assert!((cfg.local_tone - 0.45).abs() < 1e-6);
        assert!((cfg.local_structure - 0.85).abs() < 1e-6);
        assert!(!cfg.auto_mask);
        assert!((cfg.skin_structure - 0.4).abs() < 1e-6);
        assert_eq!(cfg.mask_blend, MaskBlend::Max);
        assert_eq!(cfg.blend_mode, BlendMode::Ratio);
        assert!((cfg.mix_amount - 0.75).abs() < 1e-6);
        assert_eq!(cfg.depth_mode, DepthMode::Inverted);
        assert_eq!(cfg.mvec_mode, MvecMode::InvertY);
        assert_eq!(cfg.mvec_scale_mul, [-1.0, 2.0]);
        assert!((cfg.hud_delta_gain - 48.0).abs() < 1e-6);
        assert_eq!(cfg.control_mask_rgb, Some([1.0, 0.5, 0.25]));
    }

    #[test]
    fn hdr_bridge_curve_parses_and_is_per_channel_by_default() {
        assert!(!Config::default().hdr_bridge_max_rgb);
        let mut cfg = Config::default();
        cfg.apply_env_with(|k| (k == "LARP_DLSS_NR_HDR_CURVE").then(|| "MaxRGB".into()));
        assert!(cfg.hdr_bridge_max_rgb);
        cfg.apply_env_with(|k| (k == "LARP_DLSS_NR_HDR_CURVE").then(|| "bogus".into()));
        assert!(cfg.hdr_bridge_max_rgb, "an unreadable value leaves it as it was");
        cfg.apply_ini_text("[dlss5]\nhdr_bridge_curve = channel\n");
        assert!(!cfg.hdr_bridge_max_rgb);
        let on = Config { hdr_bridge_max_rgb: true, ..Config::default() };
        assert!(on.eval_changed(&Config::default()));
        assert_eq!(on.build_key(), Config::default().build_key());
        assert!(INI_TEMPLATE.contains("# hdr_bridge_curve = channel"));
    }

    #[test]
    fn hdr_bridge_option_parses_and_is_off_by_default() {
        assert!(!Config::default().hdr_bridge);
        let mut cfg = Config::default();
        cfg.apply_env_with(|k| (k == "LARP_DLSS_NR_HDR").then(|| "1".into()));
        assert!(cfg.hdr_bridge);
        cfg.apply_env_with(|k| (k == "LARP_DLSS_NR_HDR").then(|| "off".into()));
        assert!(!cfg.hdr_bridge);
        cfg.apply_env_with(|k| (k == "LARP_DLSS_NR_HDR").then(|| "maybe".into()));
        assert!(!cfg.hdr_bridge, "an unreadable value leaves it as it was");
        cfg.apply_ini_text("[dlss5]\nhdr_bridge = on\n");
        assert!(cfg.hdr_bridge);
        // Switching it pulses an NR reset without a feature rebuild.
        assert!(cfg.eval_changed(&Config::default()));
        assert_eq!(cfg.build_key(), Config::default().build_key());
        // The template documents it, commented out.
        assert!(INI_TEMPLATE.contains("# hdr_bridge = off"));
    }

    #[test]
    fn scale_parses_clamped_and_is_full_size_by_default() {
        assert!((Config::default().scale - 1.0).abs() < 1e-6);
        let mut cfg = Config::default();
        cfg.apply_ini_text("[dlss5]\nscale = 0.67\n");
        assert!((cfg.scale - 0.67).abs() < 1e-6);
        cfg.apply_ini_text("[dlss5]\nscale = 2\n");
        assert!((cfg.scale - 1.0).abs() < 1e-6, "above 1 is the full size");
        cfg.apply_ini_text("[dlss5]\nscale = 0.1\n");
        assert!((cfg.scale - 0.25).abs() < 1e-6, "below a quarter is a quarter");
        cfg.apply_ini_text("[dlss5]\nscale = half\n");
        assert!((cfg.scale - 0.25).abs() < 1e-6, "an unreadable value leaves it as it was");
        // A new size is a new feature (`nr_size` keys it), not an NR reset of the old one.
        assert_eq!(cfg.build_key(), Config::default().build_key());
        assert!(INI_TEMPLATE.contains("# scale = 1.0"));
    }

    #[test]
    fn preset_and_model_tuning_are_debounced_while_guide_change_resets_immediately() {
        let mut s = Store::new();
        let t0 = Instant::now();

        // Guide-only change bumps eval_epoch immediately and does not schedule rebuild.
        s.update(t0, |c| c.mvec_mode = MvecMode::Invert);
        assert_eq!(s.eval_epoch, 1);
        assert_eq!(s.rebuild_epoch, 0);
        assert!(s.pending_rebuild_at.is_none());

        // Rapid create-time/tuning changes reset the 250ms debounce window.
        s.update(t0 + Duration::from_millis(10), |c| c.preset = Preset::A);
        s.poll(t0 + Duration::from_millis(200));
        assert_eq!(s.rebuild_epoch, 0);

        s.update(t0 + Duration::from_millis(200), |c| {
            c.passes = 2;
            c.intensity = 1.25;
        });
        s.poll(t0 + Duration::from_millis(400));
        assert_eq!(s.rebuild_epoch, 0);

        // Once 250ms elapse without another edit, rebuild_epoch advances once.
        s.poll(t0 + Duration::from_millis(460));
        assert_eq!(s.rebuild_epoch, 1);
        assert_eq!(s.applied_build.preset, Preset::A);
        assert_eq!(s.applied_build.passes, 2);
        assert_eq!(s.applied_build.intensity_q, 1250);
    }
}
