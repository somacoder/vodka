//! The built-in HDR tone mapper (the `hdr_tone_mapping` option, #2182):
//! sov87's PsychoV35 with hdr-larp's preset, worked in the game's final
//! composite by its replacements (`shaders/replace/hdr_tonemap.hlsli`).
//! They read their settings from a buffer every view heap shows at one slot,
//! two past the heap view's ([`show`]), laid out as
//! `shaders/replace/hdr_tonemap_params.hlsli` says.
//!
//! The buffer lies in upload memory the CPU keeps mapped and is written in
//! place, so a change from the F10 menu shows from the next frame. It says
//! the tone mapper is on only while the option is on, the swap chain
//! presents HDR10 and every program the tone mapper changes runs as its
//! replacement: while it is on, the PQ pass's replacement leaves out the
//! game's highlight shoulder, so a composite run without the tone mapper
//! would clip its highlights.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;
use crate::hostmem::Pool;

/// The programs the tone mapper changes, all pixel programs: the twelve
/// variants of the PostFX composite, which map the scene, and the PQ pass
/// (`76cf21306691cd0c`), which then leaves out the game's shoulder.
pub(crate) const PROGRAMS: [&str; 13] = [
    "04162eaed327d750",
    "0d516ef9c316e80e",
    "21da915f3071c7a5",
    "31d25b75128c30a0",
    "5970ee6dbc47ec61",
    "6318f669e4f17d65",
    "76cf21306691cd0c",
    "7a5b7c591df68abf",
    "7c649c422f6208e4",
    "7e423c68e6346a24",
    "be9c4e3519c1360a",
    "bfd618d6a92d6fbd",
    "edc1d860ca8cdb6f",
];

/// The slot the replacements read the settings at, a constant there:
/// `HEAP_VIEW_SLOT + 2` on the 1,000,000-view heap
/// (`shaders/replace/view_heap_layout.hlsli`).
const SHADER_SLOT: u32 = 606_785;

const BYTES: u64 = 96;
const MAGIC: u32 = 0x4D54_4856; // "VHTM"
const VERSION: u32 = 1;
const ACTIVE: u32 = 1;

/// hdr-larp's scene paper white (`game_nits`), in nits.
const GAME_NITS: f32 = 203.0;

/// The option, as asked by `settings.ini` or the F10 menu.
static ASKED: AtomicBool = AtomicBool::new(false);
/// The player's HDR peak brightness, as `f32` bits (`0`: not set).
static PEAK_ASKED: AtomicU32 = AtomicU32::new(0);
/// The first of [`PROGRAMS`] made without its replacement, and whether a
/// screen effect left out of it was why: the tone mapper stays off until
/// the next start.
static UNREPLACED: OnceLock<(String, bool)> = OnceLock::new();

struct Made {
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

static MADE: OnceLock<Option<Made>> = OnceLock::new();
/// Keeps writes whole: the buffer always holds one state.
static WRITING: Mutex<()> = Mutex::new(());

fn made() -> Option<&'static Made> {
    MADE.get_or_init(|| {
        let (buffer, data) = host()?.upload_buffer(Pool::Upload, BYTES)?;
        crate::host::name(&buffer, || "HDR tone mapper settings".into());
        Some(Made {
            buffer,
            data: data as usize,
        })
    })
    .as_ref()
}

/// Turns the tone mapper on or off (`settings.ini`, the F10 menu): it maps
/// from the next frame where it can ([`status`]).
pub fn ask(on: bool) {
    ASKED.store(on, Relaxed);
    write();
}

/// The peak the tone mapper maps to: the player's HDR peak brightness
/// (`hdr_peak_brightness`), or `None` for the display's peak as Windows
/// reports it (`LARP_HDR_MAX_NITS` overrides that).
pub fn ask_peak(nits: Option<f32>) {
    let bits = nits
        .filter(|n| n.is_finite() && *n > 0.0)
        .map_or(0, f32::to_bits);
    if PEAK_ASKED.swap(bits, Relaxed) != bits {
        write();
    }
}

/// The swap chain's output changed (`crate::hdr::apply_swap_chain`).
pub(crate) fn refresh() {
    write();
}

/// Program `hash` was made without its replacement: refused or missing,
/// or translated without a screen effect (`stripped`, the Vignette or Dark
/// screen edges option off; the replacement has them). If it is one the
/// tone mapper changes, the tone mapper stays off until the next start.
pub(crate) fn not_replaced(hash: &str, stripped: bool) {
    if !PROGRAMS.contains(&hash) || UNREPLACED.set((hash.to_owned(), stripped)).is_err() {
        return;
    }
    if ASKED.load(Relaxed) {
        tracing::warn!(
            hash,
            stripped,
            "HDR tone mapping: a program it changes runs without its replacement, so it stays off until the next start"
        );
    } else {
        tracing::debug!(
            hash,
            stripped,
            "HDR tone mapping: a program it changes runs without its replacement"
        );
    }
    write();
}

/// Shows the settings in view heap `heap` at the slot the replacements
/// read, if `first_dynamic`, the heap's first dynamic slot, is the heap
/// view's where they look for it.
pub(crate) fn show(heap: &crate::descriptor::host::HostHeap, first_dynamic: u32) {
    let slot = first_dynamic + 2;
    if first_dynamic != larp_shader::emit::heap_view_slot() || slot != SHADER_SLOT {
        tracing::debug!(
            first_dynamic,
            "HDR tone mapping: not shown in a view heap whose slots lie elsewhere"
        );
        return;
    }
    if let Some(made) = made() {
        write_to(made);
        heap.raw_at(slot, &made.buffer, 0, BYTES);
    }
}

fn write() {
    if let Some(Some(made)) = MADE.get() {
        write_to(made);
    }
}

fn write_to(made: &Made) {
    let _whole = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let active = off().is_none();
    let words = words(peak().0, active);
    let data = made.data as *mut u32;
    // SAFETY: the buffer's mapping of BYTES bytes, kept for the process. The card may read it
    // meanwhile: the flags go off first and on last, so a pass never maps with half-written
    // values. The composite and the output pass read the buffer at different times, so the frame
    // a change lands in can have them disagree on the flag (one frame, once per change).
    unsafe {
        if !active {
            data.add(2).write_volatile(0);
        }
        for (i, &w) in words.iter().enumerate().filter(|&(i, _)| i != 2) {
            data.add(i).write_volatile(w);
        }
        data.add(2).write_volatile(words[2]);
    }
}

/// The buffer's dwords for a `peak` in nits: hdr-larp's PsychoV35 preset
/// (`apply_preset(c, 7)`) as its `compute_shader_data` gives it to the shader.
fn words(peak: f32, active: bool) -> [u32; 24] {
    let f = f32::to_bits;
    // The background anchor stays below the peak in scene paper white units.
    let background = 0.18f32.min((0.99 * peak / GAME_NITS.min(peak)).min(4.0));
    #[rustfmt::skip]
    let words = [
        MAGIC, VERSION, if active { ACTIVE } else { 0 }, 0,
        // peak, paper white, exposure, highlights
        f(peak), f(GAME_NITS), f(1.0), f(1.0),
        // shadows, contrast, saturation, flare
        f(0.5), f(1.25), f(1.25), f(0.0),
        // grade strength, cone response exponent, adaptive anchor, background anchor
        f(1.0), f(1.0), f(0.18), f(background),
        // gamut compression, target gamut (BT.2020), compression, human gamut conditioning
        f(1.0), 1, f(1.0), 0,
        // gamut fill, fit mode (A exact), fit power, reserved
        0, 2, f(0.0), 0,
    ];
    words
}

/// The peak in nits, 200..=4000 as in hdr-larp, and where it comes from:
/// the player's, else the display's while HDR10 is presented, else 1000.
fn peak() -> (f32, &'static str) {
    let display = || {
        crate::hdr::hdr_active()
            .then(crate::hdr::display_info)
            .flatten()
            .map(|[_, max, _]| max)
    };
    let (nits, from) = match PEAK_ASKED.load(Relaxed) {
        0 => display().map_or((1000.0, "default"), |nits| (nits, "display's peak")),
        bits => (f32::from_bits(bits), "HDR peak brightness"),
    };
    (nits.clamp(200.0, 4000.0), from)
}

/// Why the tone mapper does not map, `None` when it does. Each reason fits
/// the F10 menu's status row (74 columns).
fn off() -> Option<String> {
    if !ASKED.load(Relaxed) {
        return Some(String::new());
    }
    if !crate::hdr::hdr_active() {
        return Some("No effect while HDR10 is inactive.".into());
    }
    if !crate::shader_replace::has_all(&PROGRAMS, "pixel") {
        return Some("Off: its shader replacements are missing or unusable here.".into());
    }
    if matches!(MADE.get(), Some(None)) {
        return Some("Off: its settings buffer could not be created (see log).".into());
    }
    let strips = crate::shader_cache::postfx_asked();
    if strips.vignette || strips.gradient {
        return Some("Off until restarted with Vignette and Dark screen edges on.".into());
    }
    match UNREPLACED.get() {
        Some((_, true)) => {
            Some("Off until restarted with Vignette and Dark screen edges on.".into())
        }
        Some((hash, false)) => Some(format!(
            "Off until restart: shader {hash} is not replaced (see log)."
        )),
        None => None,
    }
}

/// Status line for the in-game F10 settings menu.
pub fn status() -> String {
    off().unwrap_or_else(|| {
        let (nits, from) = peak();
        format!("Active: PsychoV35 mapped to {nits:.0} nits ({from}).")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shaders_read_what_is_written() {
        let params = include_str!("../../../shaders/replace/hdr_tonemap_params.hlsli");
        let layout = include_str!("../../../shaders/replace/view_heap_layout.hlsli");
        for line in [
            format!("HDR_TONEMAP_MAGIC = 0x{MAGIC:08X}u"),
            format!("HDR_TONEMAP_VERSION = {VERSION}u"),
            format!("HDR_TONEMAP_BYTES = {BYTES}u"),
            format!("HDR_TONEMAP_ACTIVE = {ACTIVE}u"),
            "HDR_TONEMAP_SLOT (HEAP_VIEW_SLOT + 2u)".to_owned(),
        ] {
            assert!(params.contains(&line), "{line}");
        }
        assert!(layout.contains("#define LARP_VIEW_HEAP_SIZE 1000000u"));
        assert_eq!(SHADER_SLOT, 1_000_000 - 2 - (1 << 17) - (1 << 18) + 1 + 2);
    }

    #[test]
    fn words_follow_the_byte_table() {
        let w = words(1000.0, true);
        assert_eq!(w.len() as u64 * 4, BYTES);
        assert_eq!(w[..3], [MAGIC, VERSION, ACTIVE]);
        assert_eq!(words(1000.0, false)[2], 0);
        let f = |i: usize| f32::from_bits(w[i]);
        assert_eq!([f(4), f(5)], [1000.0, GAME_NITS]);
        assert_eq!([f(8), f(9), f(10)], [0.5, 1.25, 1.25]);
        assert_eq!([w[17], w[19], w[20], w[21]], [1, 0, 0, 2]);
        assert_eq!(f(15), 0.18);
    }
}
