//! Native DLSS 5 Neural Rendering (`DLSS-NR`, NGX Feature `18`) integration.
//!
//! Ported from larpcity/larp PR #3157 (morphberry), continuing PR #579
//! (Git-Uzair), at 174e50bbf2f3459e0774b21367068b37af1b3e22.
//! Runs post-tonemap on display-encoded SDR frames before frame generation
//! or presentation, reusing `crate::dlssfg`'s captured depth and motion
//! vectors. VODKA currently passes the full frame, including its HUD.
//!
//! HDR10 (`LARP_HDR=1`): the title renders its picture itself in PQ /
//! BT.2020 (`R10G10B10A2_UNORM`), and NR, whose model takes SDR, would read
//! those codes as SDR (wrong picture). With `LARP_DLSS_NR_HDR=1`
//! (`hdr_bridge = on` in `dlss5.ini`; off by default) NR works on an SDR
//! working copy: the PQ picture is tone mapped to SDR for NR and only NR's
//! change is brought back, in linear light, faded out from 1x to 2x paper
//! white, and added to the unchanged HDR picture ([`bridge`]). It is not HDR
//! processing by NR, and it does nothing in SDR or with another format. It
//! adds no HUD-less capture: NR sees the same frame as without it.
//!
//! External seam (4 call sites):
//! - `apps/larp/src/run.rs` -> [`prepare`]
//! - `crates/larp-gpu/src/dlssfg.rs` -> [`active`], [`apply`], [`before_resize`]
//! - `crates/larp-gpu/src/host.rs` -> [`poll`], [`active`]
//! - `crates/larp-gpu/src/overlay/perf.rs` -> [`perf_line`]

// The Rust copy of the bridge's shader math is only run by the tests.
#[cfg_attr(not(test), allow(dead_code))]
mod bridge;
pub mod config;
pub(crate) mod runtime;
mod shaders;
mod timing;

use std::any::Any;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::dlss::{Map, Params, succeeded};
use crate::host::{Host, transition};

use self::config::{
    BlendMode, BuildKey, ColorFormat, Config, DepthMode, MaskBlend, MvecMode, Preset, Style,
};
use self::runtime::{DiscoveredDll, Runtime};

const FAILURES_TO_DISABLE: u32 = 3;

/// Startup readiness discovered by [`prepare`].
struct Prepared {
    dll: Option<DiscoveredDll>,
    summary: String,
}

static PREPARED: OnceLock<Prepared> = OnceLock::new();
/// True once [`prepare`] confirms either official NGX Feature 18 or a usable
/// `nvngx_dlssnr.dll` exists on disk.
static READY: AtomicBool = AtomicBool::new(false);
/// Circuit-breaker flag (set after `FAILURES_TO_DISABLE` consecutive evaluate
/// failures; cleared when the user toggles DLSS 5 off->on or sets `force_rebuild`).
static TRIPPED: AtomicBool = AtomicBool::new(false);

static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// Called once at startup after `crate::dlss::prepare()`. Never downloads any
/// binary, never calls `LoadLibraryExW`, and allocates no GPU resources until
/// the user explicitly enables DLSS 5.
pub fn prepare(data_dir: Option<&Path>) -> String {
    let cfg = config::store().snapshot();
    let official_available = runtime::probe_official_ngx().unwrap_or(false);
    let dll = runtime::discover_dll(cfg.dll_path.as_deref(), data_dir).and_then(|path| {
        match runtime::inspect_dll(&path) {
            Ok(info) => Some(info),
            Err(why) => {
                tracing::warn!("dlssnr: {why}");
                None
            }
        }
    });

    let usable = official_available || dll.is_some();
    READY.store(usable, Ordering::Relaxed);

    let summary = match (official_available, &dll) {
        (true, _) => "ready (official driver NGX Feature 18)".to_owned(),
        (false, Some(info))
            if info.build == runtime::KnownBuild::Unknown && !cfg.allow_unverified =>
        {
            format!(
                "refused by default (unverified SHA-256 {}… at {}; set allow_unverified=on in dlss5.ini to allow)",
                &info.sha256[..12],
                info.path.display()
            )
        }
        (false, Some(info)) => format!(
            "ready (direct compat: {}, SHA-256 {}…, {})",
            info.build.label(),
            &info.sha256[..12],
            info.path.display()
        ),
        (false, None) => {
            let hint = data_dir
                .map(|d| {
                    d.join("runtime")
                        .join("nvngx_dlssnr.dll")
                        .display()
                        .to_string()
                })
                .unwrap_or_else(|| "LarpData\\runtime\\nvngx_dlssnr.dll".to_owned());
            format!(
                "unavailable (place openNR 310.9.16 nvngx_dlssnr.dll at {hint} or set LARP_DLSS_NR_PATH)"
            )
        }
    };

    tracing::info!(
        official_available,
        dll = dll.as_ref().map(|d| d.path.display().to_string()),
        sha256 = dll.as_ref().map(|d| d.sha256.as_str()),
        "dlssnr: {summary}"
    );
    let _ = PREPARED.set(Prepared {
        dll,
        summary: summary.clone(),
    });
    summary
}

/// Registers the `dlss5.ini` path beside `settings.ini` for 1 Hz hot-reload.
pub fn set_settings_path(settings_path: &Path) {
    let ini = config::default_ini_path(settings_path);
    config::store().set_ini_path(ini);
}

/// Poll even while off or tripped, so an ini edit can enable or re-arm NR.
pub(crate) fn poll() {
    if !ready() {
        return;
    }
    let mut s = config::store();
    s.poll(Instant::now());
    if s.force_rebuild {
        TRIPPED.store(false, Ordering::Relaxed);
    }
}

/// Fast lock-free predicate for the dispatch and present paths.
#[inline]
pub fn active() -> bool {
    READY.load(Ordering::Relaxed) && !TRIPPED.load(Ordering::Relaxed) && config::enabled_fast()
}

pub fn ready() -> bool {
    READY.load(Ordering::Relaxed)
}

// ---------- Live F10 / settings.ini / hotkey controls ----------

fn update_live(f: impl FnOnce(&mut Config)) {
    let mut s = config::store();
    let before = s.snapshot();
    s.update(Instant::now(), f);
    let changes = config::changes(&before, &s.snapshot());
    if !changes.is_empty() {
        // One line per change, so a run's log shows what the menu (or
        // settings.ini at start, or a hotkey) gave NR, old -> new.
        tracing::info!("dlssnr: setting changed: {changes}");
    }
    if s.snapshot().enabled {
        s.ensure_template();
    }
}

pub fn ask_enabled(on: bool) {
    if !on {
        TRIPPED.store(false, Ordering::Relaxed);
        timing::clear();
    } else if TRIPPED.swap(false, Ordering::Relaxed) {
        tracing::info!("dlssnr: re-armed after previous error");
    }
    update_live(|c| c.enabled = on);
}

pub fn toggle() -> bool {
    let next = !config::store().snapshot().enabled;
    ask_enabled(next);
    tracing::info!(enabled = next, "dlssnr: toggled live (F11)");
    next
}

pub fn cycle_split() -> f32 {
    let mut next = 0.0;
    update_live(|c| {
        next = if c.compare_split > 0.05 { 0.0 } else { 0.5 };
        c.compare_split = next;
    });
    tracing::info!(
        compare_split = next,
        "dlssnr: split-screen A/B toggled (Ctrl+F11)"
    );
    next
}

pub fn ask_preset(code: u32) {
    update_live(|c| c.preset = Preset::from_code(code));
}

pub fn ask_style(code: u32) {
    update_live(|c| c.style = Style::from_code(code));
}

pub fn ask_intensity(v: f64) {
    update_live(|c| c.intensity = (v as f32).clamp(0.0, 2.0));
}

pub fn ask_local_tone(v: f64) {
    update_live(|c| c.local_tone = (v as f32).clamp(0.0, 2.0));
}

pub fn ask_local_structure(v: f64) {
    update_live(|c| c.local_structure = (v as f32).clamp(0.0, 2.0));
}

pub fn ask_auto_mask(on: bool) {
    update_live(|c| c.auto_mask = on);
}

pub fn ask_skin_structure(v: f64) {
    update_live(|c| {
        let f = v as f32;
        c.skin_structure = if f < 0.0 { -1.0 } else { f.clamp(0.0, 2.0) };
    });
}

pub fn ask_mask_blend(code: u32) {
    update_live(|c| c.mask_blend = MaskBlend::from_code(code));
}

pub fn ask_passes(count: u32) {
    update_live(|c| c.passes = count.clamp(1, 2));
}

pub fn ask_blend_mode(code: u32) {
    update_live(|c| c.blend_mode = BlendMode::from_code(code));
}

pub fn ask_mix_amount(v: f64) {
    update_live(|c| c.mix_amount = (v as f32).clamp(0.0, 1.0));
}

pub fn ask_depth_mode(code: u32) {
    update_live(|c| c.depth_mode = DepthMode::from_code(code));
}

pub fn ask_mvec_mode(code: u32) {
    update_live(|c| c.mvec_mode = MvecMode::from_code(code));
}

pub fn ask_compare_split(v: f64) {
    update_live(|c| c.compare_split = (v as f32).clamp(0.0, 1.0));
}

/// The part of the output's size NR runs at (`scale`, F10 `dlss_nr_scale`).
pub fn ask_scale(v: f64) {
    update_live(|c| c.scale = (v as f32).clamp(0.25, 1.0));
}

/// The configuration NR runs with now (menu, settings.ini, dlss5.ini and
/// hotkeys applied).
pub fn current() -> Config {
    config::store().snapshot()
}

/// Status string for the `F10` settings menu help area.
pub fn status() -> String {
    let cfg = config::store().snapshot();
    if TRIPPED.load(Ordering::Relaxed) {
        return "DLSS 5 stopped after errors (see play.log; toggle Off/On to retry)".to_owned();
    }
    let Some(prep) = PREPARED.get() else {
        return "DLSS 5: not initialized".to_owned();
    };
    if !READY.load(Ordering::Relaxed) {
        return format!("DLSS 5: {}", prep.summary);
    }
    if !cfg.enabled {
        return format!("DLSS 5 off — {} (F11 toggles live)", prep.summary);
    }
    let gpu = timing::eval_ms()
        .map(|ms| format!(", {ms:.2} ms GPU"))
        .unwrap_or_default();
    let delta = timing::delta_pct()
        .map(|d| format!(", delta {d:.2}%"))
        .unwrap_or_default();
    let split = if cfg.compare_split > 0.01 {
        format!(", split {}%", (cfg.compare_split * 100.0).round() as u32)
    } else {
        String::new()
    };
    format!(
        "DLSS 5 active: Preset {}, {}, {}%{}{}{}{}",
        cfg.preset.short_name(),
        cfg.style.short_name(),
        (cfg.intensity * 100.0).round() as u32,
        if cfg.passes > 1 { " (2x)" } else { "" },
        split,
        gpu,
        delta
    )
}

/// Concise 1-line string for the `F9` performance overlay (`None` when inactive).
pub(crate) fn perf_line() -> Option<String> {
    if !active() {
        return None;
    }
    let cfg = config::store().snapshot();
    let pct = (cfg.intensity * 100.0).round() as u32;
    let ms = match (timing::eval_ms(), timing::total_ms()) {
        (Some(e), Some(t)) => format!("{e:.1}/{t:.1} ms"),
        (Some(e), None) => format!("{e:.1} ms"),
        _ => "warming".to_owned(),
    };
    let delta = timing::delta_pct()
        .map(|d| format!("  d={d:.2}%"))
        .unwrap_or_default();
    // Reduced size: the part of the output NR runs at.
    let scale = if cfg.scale < 0.999 { format!(" x{:.2}", cfg.scale) } else { String::new() };
    Some(format!(
        "{}/{} {}%{scale}  {ms}{delta}",
        cfg.preset.short_name(),
        cfg.style.short_name(),
        pct
    ))
}

// ---------- GPU Feature, Surface Pool, and Per-Frame Orchestration ----------

/// Guide buffers forwarded from the frame's upscaler dispatch (if captured).
pub(crate) struct Guides<'a> {
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
}

/// Result of [`apply`]: caller keeps `keep_alive` until its command list fence
/// completes on the GPU.
pub(crate) struct Applied {
    /// Enhanced pre-HUD frame (in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`).
    pub bare: ID3D12Resource,
    /// Enhanced frame with untouched HUD re-composited (only when `shown_with_hud`
    /// differed from `bare_in`; in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`).
    #[allow(
        dead_code,
        reason = "no HUD-less picture is captured to re-composite over yet"
    )]
    pub with_hud: Option<ID3D12Resource>,
    /// Fence-retirable guard holding textures & feature handles used on `list`.
    pub keep_alive: Box<dyn Any + Send>,
}

struct NrFeature {
    runtime: Arc<Runtime>,
    handles: Vec<(usize, usize)>, // (handle, params) per pass
    size: [u32; 2],
    build: BuildKey,
    rebuild_epoch: u64,
}

// SAFETY: NGX handles & params are accessed exclusively under `crate::dlss::lock()`.
unsafe impl Send for NrFeature {}
unsafe impl Sync for NrFeature {}

impl Drop for NrFeature {
    fn drop(&mut self) {
        for (handle, params) in self.handles.drain(..) {
            self.runtime.release_feature(handle);
            let _held = crate::dlss::lock();
            self.runtime.destroy_params(params as *mut Params);
        }
    }
}

struct Surfaces {
    size: [u32; 2],
    /// NR's size: `size`, or less with `scale` below 1 ([`nr_size`]).
    nr_size: [u32; 2],
    /// With `nr_size` below `size`: what NR was given, kept for the resolve
    /// (at rest in `NON_PIXEL_SHADER_RESOURCE`).
    nr_keep: Option<ID3D12Resource>,
    nr_format: DXGI_FORMAT,
    out_format: DXGI_FORMAT,
    /// Ping-pong textures for NR input/output (at rest in `NON_PIXEL_SHADER_RESOURCE`).
    nr_a: ID3D12Resource,
    nr_b: ID3D12Resource,
    /// Optional constant `ControlMask` (`R8G8B8A8_UNORM`, at rest in `NON_PIXEL_SHADER_RESOURCE`).
    mask: ID3D12Resource,
    /// Zeroed fallback guide textures (`64x64`) so `DLSSNR.Depth` and `DLSSNR.MVec`
    /// are never passed as `NULL` (menus, loading screens, or `depth=off`/`mvec=off`).
    zero_depth: ID3D12Resource,
    zero_mvec: ID3D12Resource,
    /// Double-buffered resolved outputs (at rest in `NON_PIXEL_SHADER_RESOURCE`).
    out_bare: [ID3D12Resource; 2],
    out_hud: [ID3D12Resource; 2],
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Surfaces {}
unsafe impl Sync for Surfaces {}

struct Session {
    runtime: Option<Arc<Runtime>>,
    feature: Option<Arc<NrFeature>>,
    surfaces: Option<Arc<Surfaces>>,
    timer: Option<timing::GpuTimer>,
    next_out: usize,
    last_eval_epoch: u64,
    last_log: Instant,
    failures: u32,
}

static SESSION: Mutex<Option<Session>> = Mutex::new(None);

fn lock_session() -> std::sync::MutexGuard<'static, Option<Session>> {
    SESSION.lock().unwrap_or_else(|e| e.into_inner())
}

fn make_uav_texture(size: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
}

fn make_zero_guide(format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
}

/// NR's size for an output `size` at `scale`: the output's below 1, each side
/// even and at least 64.
fn nr_size(size: [u32; 2], scale: f32) -> [u32; 2] {
    if scale >= 0.999 {
        return size;
    }
    let side = |n: u32| (((n as f32 * scale).round() as u32) & !1).clamp(64.min(n), n);
    [side(size[0]), side(size[1])]
}

impl Surfaces {
    fn new(size: [u32; 2], nr_size: [u32; 2], nr_format: DXGI_FORMAT, out_format: DXGI_FORMAT) -> Option<Self> {
        let nr_keep = if nr_size == size { None } else { Some(make_uav_texture(nr_size, nr_format)?) };
        Some(Self {
            size,
            nr_size,
            nr_keep,
            nr_format,
            out_format,
            nr_a: make_uav_texture(nr_size, nr_format)?,
            nr_b: make_uav_texture(nr_size, nr_format)?,
            mask: make_uav_texture(nr_size, DXGI_FORMAT_R8G8B8A8_UNORM)?,
            zero_depth: make_zero_guide(DXGI_FORMAT_R32_FLOAT)?,
            zero_mvec: make_zero_guide(DXGI_FORMAT_R16G16_FLOAT)?,
            out_bare: [
                make_uav_texture(size, out_format)?,
                make_uav_texture(size, out_format)?,
            ],
            out_hud: [
                make_uav_texture(size, out_format)?,
                make_uav_texture(size, out_format)?,
            ],
        })
    }
}

fn set_model_tuning(map: &Map, cfg: &Config, pass_idx: usize) {
    let local_tone = if pass_idx == 0 { cfg.local_tone } else { 0.0 };
    map.set_f32(c"DLSSNR.Intensity", cfg.intensity);
    map.set_u32(c"DLSSNR.Style", cfg.style as u32);
    map.set_f32(c"DLSSNR.LocalToneStrength", local_tone);
    map.set_f32(c"DLSSNR.LocalStructureStrength", cfg.local_structure);
    map.set_f32(c"DLSSNR.SkinStructureStrength", cfg.skin_structure);
    map.set_u32(c"DLSSNR.UseAutoMask", u32::from(cfg.auto_mask));
}

fn create_nr_feature(
    runtime: &Arc<Runtime>,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    cfg: &Config,
    build: BuildKey,
    rebuild_epoch: u64,
) -> Result<NrFeature, String> {
    let passes = build.passes.clamp(1, 2) as usize;
    let mut handles = Vec::with_capacity(passes);
    for pass_idx in 0..passes {
        let _held = crate::dlss::lock();
        let map = runtime.allocate_params()?;
        // `nvngx_dlssnr.dll` 310.9.16 latches all tuning parameters at CreateFeature(18)
        // time (see OptiScaler DlssNr_Proxy.cpp); every key must be populated BEFORE create.
        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"Width", size[0]);
        map.set_u32(c"Height", size[1]);
        map.set_u32(c"OutWidth", size[0]);
        map.set_u32(c"OutHeight", size[1]);
        map.set_u32(c"DLSSNR.Enabled", 1);
        map.set_u32(c"DLSSNR.Width", size[0]);
        map.set_u32(c"DLSSNR.Height", size[1]);
        map.set_u32(c"DLSSNR.Hint.Render.Preset", build.preset as u32);
        map.set_f32(c"DLSSNR.ScalingRatio", 1.0);
        set_model_tuning(&map, cfg, pass_idx);
        map.set_u32(c"DLSSNR.UICorrection", 1);
        map.set_resource(c"DLSSNR.ControlMask", std::ptr::null_mut());
        map.set_resource(c"DLSSNR.UI", std::ptr::null_mut());
        map.set_resource(c"DLSSNR.UIAlpha", std::ptr::null_mut());
        map.set_resource(c"DLSSNR.Backbuffer", std::ptr::null_mut());
        for zero_key in [
            c"DLSSNR.UISubrectBaseX",
            c"DLSSNR.UISubrectBaseY",
            c"DLSSNR.UISubrectWidth",
            c"DLSSNR.UISubrectHeight",
            c"DLSSNR.UIAlphaSubrectBaseX",
            c"DLSSNR.UIAlphaSubrectBaseY",
            c"DLSSNR.UIAlphaSubrectWidth",
            c"DLSSNR.UIAlphaSubrectHeight",
            c"DLSSNR.BackbufferSubrectBaseX",
            c"DLSSNR.BackbufferSubrectBaseY",
            c"DLSSNR.BackbufferSubrectWidth",
            c"DLSSNR.BackbufferSubrectHeight",
        ] {
            map.set_u32(zero_key, 0);
        }
        match runtime.create_feature(list, map.params) {
            Ok(handle) => handles.push((handle, map.params as usize)),
            Err(code) => {
                runtime.destroy_params(map.params);
                drop(_held);
                for (h, p) in handles.drain(..) {
                    runtime.release_feature(h);
                    let _reheld = crate::dlss::lock();
                    runtime.destroy_params(p as *mut Params);
                }
                return Err(format!(
                    "CreateFeature(18, pass {pass_idx}) failed ({code:#x}) for {}x{} Preset {}",
                    size[0],
                    size[1],
                    build.preset.short_name()
                ));
            }
        }
    }
    tracing::info!(
        size = format_args!("{}x{}", size[0], size[1]),
        preset = build.preset.short_name(),
        style = cfg.style.short_name(),
        intensity = cfg.intensity,
        local_tone = cfg.local_tone,
        local_structure = cfg.local_structure,
        skin_structure = cfg.skin_structure,
        auto_mask = cfg.auto_mask,
        passes,
        format = ?build.color_format,
        backend = %runtime.summary(),
        "dlssnr: feature created"
    );
    Ok(NrFeature {
        runtime: runtime.clone(),
        handles,
        size,
        build,
        rebuild_epoch,
    })
}

fn set_subrect(map: &Map, prefix: &str, size: [u32; 2]) {
    use std::ffi::CString;
    for (suffix, val) in [
        ("SubrectBaseX", 0u32),
        ("SubrectBaseY", 0u32),
        ("SubrectWidth", size[0]),
        ("SubrectHeight", size[1]),
    ] {
        if let Ok(name) = CString::new(format!("{prefix}{suffix}")) {
            map.set_u32(&name, val);
        }
    }
}

/// Evaluates DLSS 5 Neural Rendering into `list` on `GRAPHICS`.
///
/// Preconditions:
/// - `bare_in` is in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE` (display-encoded SDR, pre-HUD;
///   PQ / BT.2020 `R10G10B10A2_UNORM` with HDR10, see the module doc).
/// - `shown_with_hud`, if provided, is also in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`.
/// - `guides`, if provided, has `depth` and `vectors` in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`.
///
/// Leaves all input textures in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`.
pub(crate) fn apply(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    src_format: DXGI_FORMAT,
    bare_in: &ID3D12Resource,
    shown_with_hud: Option<&ID3D12Resource>,
    guides: Option<&Guides<'_>>,
) -> Option<Applied> {
    if !READY.load(Ordering::Relaxed) || TRIPPED.load(Ordering::Relaxed) {
        return None;
    }
    let (cfg, applied_build, eval_epoch, rebuild_epoch, force_reset) = {
        let mut s = config::store();
        let cfg = s.snapshot();
        if !cfg.enabled {
            return None;
        }
        s.ensure_template();
        let force_reset = std::mem::take(&mut s.force_reset);
        if std::mem::take(&mut s.force_rebuild) {
            s.rebuild_epoch = s.rebuild_epoch.wrapping_add(1);
        }
        (
            cfg,
            s.applied_build,
            s.eval_epoch,
            s.rebuild_epoch,
            force_reset,
        )
    };

    let shaders = match shaders::shared(&host.device) {
        Ok(s) => s,
        Err(why) => {
            tracing::error!("dlssnr: {why}; disabling for this session");
            TRIPPED.store(true, Ordering::Relaxed);
            return None;
        }
    };

    let mut guard = lock_session();
    let session = guard.get_or_insert_with(|| Session {
        runtime: None,
        feature: None,
        surfaces: None,
        timer: host
            .graphics_timestamp_frequency()
            .and_then(|f| timing::GpuTimer::new(&host.device, f)),
        next_out: 0,
        last_eval_epoch: eval_epoch,
        last_log: Instant::now(),
        failures: 0,
    });

    if session.runtime.is_none() {
        let discovered = PREPARED.get().and_then(|p| p.dll.as_ref());
        match Runtime::open(&cfg, discovered) {
            Ok(rt) => {
                tracing::info!(backend = %rt.summary(), "dlssnr: runtime initialized");
                session.runtime = Some(Arc::new(rt));
            }
            Err(why) => {
                tracing::error!("dlssnr: runtime init failed: {why}");
                TRIPPED.store(true, Ordering::Relaxed);
                return None;
            }
        }
    }
    let runtime = session.runtime.as_ref()?.clone();

    let nr_format = match applied_build.color_format {
        ColorFormat::Fp16 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        ColorFormat::Rgba8 => DXGI_FORMAT_R8G8B8A8_UNORM,
    };
    let out_format = crate::host::swap_format(src_format).unwrap_or(DXGI_FORMAT_R8G8B8A8_UNORM);
    let build = applied_build;
    // Reduced size only where its shader variants compiled (else as before, logged once by `shaders`).
    let nr_size = if shaders.scaled_ready() { nr_size(size, cfg.scale) } else { size };

    let mut retired: Vec<Box<dyn Any + Send>> = Vec::new();
    let surfaces_ok = session
        .surfaces
        .as_ref()
        .is_some_and(|s| s.size == size && s.nr_size == nr_size && s.nr_format == nr_format && s.out_format == out_format);
    if !surfaces_ok {
        if let Some(old) = session.surfaces.take() {
            retired.push(Box::new(old));
        }
        session.surfaces = Surfaces::new(size, nr_size, nr_format, out_format).map(Arc::new);
        if nr_size != size {
            tracing::info!(
                output = format_args!("{}x{}", size[0], size[1]),
                nr = format_args!("{}x{}", nr_size[0], nr_size[1]),
                scale = cfg.scale,
                "dlssnr: reduced size: NR runs smaller, its change is filtered up"
            );
        }
    }
    let surfaces = session.surfaces.as_ref()?.clone();

    let feature_ok = session
        .feature
        .as_ref()
        .is_some_and(|f| f.size == nr_size && f.build == build && f.rebuild_epoch == rebuild_epoch);
    if !feature_ok {
        if let Some(old) = session.feature.take() {
            retired.push(Box::new(old));
        }
        match create_nr_feature(&runtime, list, nr_size, &cfg, build, rebuild_epoch) {
            Ok(feat) => {
                session.feature = Some(Arc::new(feat));
                // Creation commands must execute on the GPU before the first EvaluateFeature(18);
                // skip evaluate on this 1 creation frame and evaluate starting on the next frame.
                session.last_eval_epoch = eval_epoch.wrapping_sub(1);
                return None;
            }
            Err(why) => {
                tracing::error!("dlssnr: {why}");
                session.failures += 1;
                FAILED.fetch_add(1, Ordering::Relaxed);
                if session.failures >= FAILURES_TO_DISABLE {
                    TRIPPED.store(true, Ordering::Relaxed);
                }
                return None;
            }
        }
    }
    let feature = session.feature.as_ref()?.clone();

    let out_slot = session.next_out % 2;
    session.next_out = session.next_out.wrapping_add(1);
    let reset =
        force_reset || session.last_eval_epoch != eval_epoch || guides.is_some_and(|g| g.reset);
    session.last_eval_epoch = eval_epoch;

    let bridge_on = bridge::wanted(
        cfg.hdr_bridge,
        crate::hdr::hdr_active(),
        src_format == DXGI_FORMAT_R10G10B10A2_UNORM,
    ) && shaders.bridge_ready();
    let hdr_bridge = bridge_on.then(|| {
        let max_nits = crate::hdr::display_info().map_or(1000.0, |[_, max, _]| max);
        bridge::Params { max_rgb: cfg.hdr_bridge_max_rgb, ..bridge::Params::new(crate::hdr::paper_white(), max_nits) }
    });
    if let Some(b) = &hdr_bridge {
        // Logged again when the curve is switched live (1 = channel, 2 = maxrgb).
        static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let curve = 1 + b.max_rgb as u8;
        if SAID.swap(curve, std::sync::atomic::Ordering::Relaxed) != curve {
            tracing::info!(
                paper_white = b.paper_white,
                white_rel = b.white_rel,
                knee = b.knee,
                fade = format_args!("{}..{}", b.fade_lo, b.fade_hi),
                curve = if b.max_rgb { "maxrgb" } else { "channel" },
                "dlssnr: HDR bridge on (PQ picture tone mapped for NR, its change brought back in linear light)"
            );
        }
    }

    let timer_slot = session.timer.as_mut().map(|t| t.begin(list));
    let delta_uav = session.timer.as_ref().map(|t| t.delta_uav().clone());

    // PASS 0 (PASS 2 with the HDR bridge): prepare display-encoded SDR input into `surfaces.nr_a` (+ optional control mask).
    let write_mask = cfg.control_mask_rgb.is_some();
    let prep_targets: Vec<&ID3D12Resource> = std::iter::once(&surfaces.nr_a)
        .chain(write_mask.then_some(&surfaces.mask))
        .chain(surfaces.nr_keep.as_ref())
        .collect();
    // SAFETY: open command list; resources start in `NON_PIXEL_SHADER_RESOURCE`.
    unsafe {
        let to_uav: Vec<_> = prep_targets
            .iter()
            .map(|r| transition(r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
            .collect();
        list.ResourceBarrier(&to_uav);
    }
    shaders.record_prep(
        &host.device,
        list,
        size,
        bare_in,
        src_format,
        &surfaces.nr_a,
        nr_format,
        write_mask.then_some(&surfaces.mask),
        cfg.control_mask_rgb,
        delta_uav.as_ref(),
        hdr_bridge.as_ref(),
        surfaces.nr_keep.as_ref().map(|keep| (nr_size, keep)),
    );
    // SAFETY: transition prepared input back to SRV for NGX evaluate.
    unsafe {
        let to_srv: Vec<_> = prep_targets
            .iter()
            .map(|r| transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
            .collect();
        list.ResourceBarrier(&to_srv);
    }

    // Evaluate 1 or 2 DLSS-NR passes (ping-ponging nr_a -> nr_b [-> nr_a]).
    if let (Some(t), Some(slot)) = (session.timer.as_ref(), timer_slot) {
        t.mark_eval_start(list, slot);
    }
    let ngx = crate::dlss::ngx()?;
    let mut final_nr_in_b = true;
    let mut eval_error: Option<u32> = None;

    for (pass_idx, &(handle, params_raw)) in feature.handles.iter().enumerate() {
        let (in_tex, out_tex) = if pass_idx % 2 == 0 {
            (&surfaces.nr_a, &surfaces.nr_b)
        } else {
            (&surfaces.nr_b, &surfaces.nr_a)
        };
        final_nr_in_b = pass_idx % 2 == 0;

        // SAFETY: output enters UAV for NGX evaluate.
        unsafe {
            list.ResourceBarrier(&[transition(
                out_tex,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }

        let res = {
            let _held = crate::dlss::lock();
            let map = Map {
                params: params_raw as *mut Params,
                layout: ngx.layout,
            };
            map.set_resource(c"DLSSNR.Color", in_tex.as_raw());
            map.set_resource(c"DLSSNR.Output", out_tex.as_raw());
            set_subrect(&map, "DLSSNR.Color", nr_size);
            set_subrect(&map, "DLSSNR.Output", nr_size);

            // Depth input: always provide a valid non-null resource (fallback 64x64 zero depth).
            let (depth_res, depth_size, depth_inv) = match (cfg.depth_mode, guides) {
                (DepthMode::Off, _) | (_, None) => (&surfaces.zero_depth, [64, 64], 0u32),
                (DepthMode::Engine, Some(g)) => (g.depth, g.render, u32::from(g.depth_inverted)),
                (DepthMode::Inverted, Some(g)) => (g.depth, g.render, 1u32),
                (DepthMode::Normal, Some(g)) => (g.depth, g.render, 0u32),
            };
            map.set_resource(c"DLSSNR.Depth", depth_res.as_raw());
            map.set_u32(c"DLSSNR.DepthInverted", depth_inv);
            set_subrect(&map, "DLSSNR.Depth", depth_size);

            // Motion vectors: always provide a valid non-null resource (fallback 64x64 zero MVs).
            let (mvec_res, mvec_size, mv_scale) = match (cfg.mvec_mode, guides) {
                (MvecMode::Off, _) | (_, None) => (&surfaces.zero_mvec, [64, 64], [0.0f32, 0.0]),
                (MvecMode::Zero, Some(_)) => (&surfaces.zero_mvec, [64, 64], [0.0, 0.0]),
                (mode, Some(g)) => {
                    let base = [
                        if g.vectors_scale[0] == 0.0 {
                            1.0
                        } else {
                            g.vectors_scale[0]
                        },
                        if g.vectors_scale[1] == 0.0 {
                            1.0
                        } else {
                            g.vectors_scale[1]
                        },
                    ];
                    let sign = match mode {
                        MvecMode::Invert => [-1.0, -1.0],
                        MvecMode::InvertX => [-1.0, 1.0],
                        MvecMode::InvertY => [1.0, -1.0],
                        _ => [1.0, 1.0],
                    };
                    (
                        g.vectors,
                        g.vectors_size,
                        [
                            base[0] * sign[0] * cfg.mvec_scale_mul[0],
                            base[1] * sign[1] * cfg.mvec_scale_mul[1],
                        ],
                    )
                }
            };
            map.set_resource(c"DLSSNR.MVec", mvec_res.as_raw());
            map.set_f32(c"DLSSNR.MVecScaleX", mv_scale[0]);
            map.set_f32(c"DLSSNR.MVecScaleY", mv_scale[1]);
            set_subrect(&map, "DLSSNR.MVec", mvec_size);

            // Optional ControlMask (only set MaskBlendMode when a real mask is bound).
            if write_mask {
                map.set_resource(c"DLSSNR.ControlMask", surfaces.mask.as_raw());
                set_subrect(&map, "DLSSNR.ControlMask", nr_size);
                map.set_u32(c"DLSSNR.MaskBlendMode", cfg.mask_blend as u32);
            } else {
                map.set_resource(c"DLSSNR.ControlMask", std::ptr::null_mut());
            }

            // Scalar controls (unsigned ints matching NGX 310.9.16 parameter types).
            map.set_u32(c"DLSSNR.Enabled", 1);
            map.set_u32(c"DLSSNR.Width", nr_size[0]);
            map.set_u32(c"DLSSNR.Height", nr_size[1]);
            map.set_u32(c"DLSSNR.Reset", u32::from(reset));
            set_model_tuning(&map, &cfg, pass_idx);

            runtime.evaluate_feature(list, handle, map.params)
        };

        // SAFETY: restore output to SRV for next pass or resolve shader.
        unsafe {
            list.ResourceBarrier(&[transition(
                out_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }

        if !succeeded(res) {
            eval_error = Some(res);
            break;
        }
    }

    if let (Some(t), Some(slot)) = (session.timer.as_ref(), timer_slot) {
        t.mark_eval_end(list, slot);
    }

    if let Some(code) = eval_error {
        if let (Some(t), Some(slot)) = (session.timer.as_mut(), timer_slot) {
            t.end(list, slot);
        }
        FAILED.fetch_add(1, Ordering::Relaxed);
        session.failures += 1;
        tracing::error!(
            result = format_args!("{code:#x}"),
            failures = session.failures,
            "dlssnr: EvaluateFeature(18) failed"
        );
        if session.failures >= FAILURES_TO_DISABLE {
            tracing::error!(
                "dlssnr: {FAILURES_TO_DISABLE} consecutive failures; disabling DLSS 5 (toggle F11 or F10 to retry)"
            );
            TRIPPED.store(true, Ordering::Relaxed);
        }
        return None;
    }

    session.failures = 0;
    EVALUATED.fetch_add(1, Ordering::Relaxed);

    // PASS 1: resolve NR output (+ optional single-plane HUD re-composite + split-screen A/B).
    let nr_result = if final_nr_in_b {
        &surfaces.nr_b
    } else {
        &surfaces.nr_a
    };
    let dst_bare = &surfaces.out_bare[out_slot];
    let dst_hud = &surfaces.out_hud[out_slot];

    // SAFETY: transition resolved output(s) to UAV, run resolve pass, restore to SRV.
    unsafe {
        if shown_with_hud.is_some() {
            list.ResourceBarrier(&[
                transition(
                    dst_bare,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                transition(
                    dst_hud,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
        } else {
            list.ResourceBarrier(&[transition(
                dst_bare,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    shaders.record_resolve(
        &host.device,
        list,
        size,
        bare_in,
        src_format,
        nr_result,
        nr_format,
        dst_bare,
        out_format,
        shown_with_hud.map(|src_hud| (src_hud, dst_hud)),
        delta_uav.as_ref(),
        cfg.blend_mode as u32,
        cfg.mix_amount,
        cfg.compare_split,
        cfg.hud_delta_gain,
        hdr_bridge.as_ref(),
        surfaces.nr_keep.as_ref().map(|kept| (nr_size, kept)),
    );

    // SAFETY: transition resolved output(s) back to SRV for caller (`dlssfg` or `host` present).
    unsafe {
        if shown_with_hud.is_some() {
            list.ResourceBarrier(&[
                transition(
                    dst_bare,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                transition(
                    dst_hud,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
            ]);
        } else {
            list.ResourceBarrier(&[transition(
                dst_bare,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
    }

    if let (Some(t), Some(slot)) = (session.timer.as_mut(), timer_slot) {
        t.end(list, slot);
    }

    if session.last_log.elapsed() >= std::time::Duration::from_secs(5) {
        session.last_log = Instant::now();
        let depth_fmt = guides
            .map(|g| unsafe { g.depth.GetDesc().Format.0 })
            .unwrap_or(0);
        let mvec_fmt = guides
            .map(|g| unsafe { g.vectors.GetDesc().Format.0 })
            .unwrap_or(0);
        tracing::info!(
            evaluated = EVALUATED.load(Ordering::Relaxed),
            eval_ms = timing::eval_ms()
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "?".into()),
            total_ms = timing::total_ms()
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "?".into()),
            delta_pct = timing::delta_pct()
                .map(|v| format!("{v:.2}%"))
                .unwrap_or_else(|| "?".into()),
            guides = guides.is_some(),
            depth_fmt,
            mvec_fmt,
            hudless = shown_with_hud.is_some(),
            preset = cfg.preset.short_name(),
            style = cfg.style.short_name(),
            intensity = cfg.intensity,
            local_tone = cfg.local_tone,
            local_structure = cfg.local_structure,
            "dlssnr: running"
        );
    }

    retired.push(Box::new((feature, surfaces.clone())));
    Some(Applied {
        bare: dst_bare.clone(),
        with_hud: shown_with_hud.map(|_| dst_hud.clone()),
        keep_alive: Box::new(retired),
    })
}

/// Drops resolution-dependent DLSS-NR feature handles and surfaces after the
/// caller has drained `GRAPHICS` / `present_queue` before `ResizeBuffers`.
pub(crate) fn before_resize() {
    let mut guard = lock_session();
    if let Some(session) = guard.as_mut() {
        session.feature = None;
        session.surfaces = None;
        timing::clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn ini_polling_can_enable_nr_while_off_and_rearm_it_after_failure() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("vodka-nr-{}-{stamp}.ini", std::process::id()));
        std::fs::write(&path, "enabled = off\n").unwrap();
        config::store().set_ini_path(path.clone());
        READY.store(true, Ordering::Relaxed);
        assert!(!current().enabled);

        std::fs::write(&path, "enabled = on\n").unwrap();
        let changed = SystemTime::now() + Duration::from_secs(2);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(changed)
            .unwrap();
        poll();
        assert!(current().enabled);

        TRIPPED.store(true, Ordering::Relaxed);
        std::fs::write(&path, "enabled = on\nforce_rebuild = 1\n").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(changed + Duration::from_secs(2))
            .unwrap();
        std::thread::sleep(Duration::from_millis(1050));
        poll();
        assert!(!TRIPPED.load(Ordering::Relaxed));
        assert!(config::store().force_rebuild);

        ask_enabled(false);
        READY.store(false, Ordering::Relaxed);
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
mod scale_tests {
    use super::nr_size;

    /// NR's size: the output's at 1, else each side scaled, rounded, even
    /// and at least 64 (or the output's side where that is smaller).
    #[test]
    fn nr_size_is_the_output_at_one_and_even_sides_below_it() {
        assert_eq!(nr_size([7680, 2160], 1.0), [7680, 2160]);
        assert_eq!(nr_size([7680, 2160], 0.999), [7680, 2160]);
        assert_eq!(nr_size([7680, 2160], 0.75), [5760, 1620]);
        assert_eq!(nr_size([7680, 2160], 0.67), [5146, 1446]);
        assert_eq!(nr_size([7680, 2160], 0.5), [3840, 1080]);
        assert_eq!(nr_size([3841, 2161], 0.5), [1920, 1080]);
        assert_eq!(nr_size([100, 80], 0.25), [64, 64]);
        assert_eq!(nr_size([40, 30], 0.25), [40, 30]);
    }
}
