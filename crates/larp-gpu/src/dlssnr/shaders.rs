//! Compute shaders (`cs_5_1`) for DLSS 5 Neural Rendering preparation and
//! presentation resolve:
//! - `PASS 0` (`prep`): converts any display-encoded SDR swap-chain format
//!   (`R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, `R10G10B10A2_UNORM`,
//!   `R16G16B16A16_FLOAT`) into finite `[0, 1]` SDR for `DLSSNR.Color`, and
//!   optionally fills `DLSSNR.ControlMask`.
//! - `PASS 1` (`resolve`): composes `DLSSNR.Output` back with `direct`,
//!   `mix`, or luminance-`ratio` blending, preserves alpha, re-composites the
//!   untouched HUD delta `(shown - bare)` in single-plane mode (matching
//!   `mvfg.hlsl` `PASS 7`), and renders an optional live split-screen A/B
//!   divider (`compare_split > 0`).
//! - `PASS 2` / `PASS 3`: the same two steps for an HDR10 picture (PQ /
//!   BT.2020) through the HDR bridge (`LARP_DLSS_NR_HDR=1`, see `bridge.rs`,
//!   whose Rust copy of these functions the tests run). Passes 0 and 1 are
//!   unchanged: with the bridge off nothing differs.
//! - Reduced size (`scale` in `dlss5.ini` below 1): the prep
//!   passes filter the picture down to NR's size and keep a copy of what NR
//!   was given (`u2`); the resolve passes take NR's change (its output minus
//!   that copy), filter it up and add it to the full-size picture, which is
//!   never resampled itself.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::bridge;

const TABLE: u32 = 8; // t0..t3 (4 SRVs), u0..u3 (4 UAVs)
const SRVS: u32 = 4;
const TABLES: u32 = 64;
const CONSTANTS: u32 = 18;

const PASS_PREP: usize = 0;
const PASS_RESOLVE: usize = 1;
const PASS_PREP_HDR: usize = 2;
const PASS_RESOLVE_HDR: usize = 3;

const FLAG_WRITE_MASK: u32 = 1;
const FLAG_HAS_HUD_OVERLAY: u32 = 2;
const FLAG_MEASURE_DELTA: u32 = 4;
/// HDR bridge: the NR surface is `R8G8B8A8_UNORM` (else fp16), for rounding as it stores.
const FLAG_NR_RGBA8: u32 = 8;
/// HDR bridge: max-RGB shoulder (`bridge::Params::max_rgb`).
const FLAG_MAX_RGB: u32 = 16;
/// Reduced size: NR runs at `other_w` x `other_h` (resolve) or reads a picture
/// that size (prep); the SCALED variants of the passes run ([`Shared::dispatch`]).
const FLAG_SCALED: u32 = 32;

const SOURCE: &str = r#"
Texture2D<float4> srcBare : register(t0);
Texture2D<float4> srcNr   : register(t1);
Texture2D<float4> srcHud  : register(t2);
Texture2D<float4> srcPad  : register(t3);

RWTexture2D<float4> dst0 : register(u0);
RWTexture2D<float4> dst1 : register(u1);
RWTexture2D<float4> dst2 : register(u2);
RWByteAddressBuffer deltaBuf : register(u3);

cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint blend_mode;     // 0 = direct, 1 = mix, 2 = ratio
    uint flags;          // bit 0: write control mask; bit 1: re-composite HUD into dst1
    float mix_amount;
    float split_x;       // 0 = off, >0 = pixel x of A/B split (left=orig, right=NR)
    float hud_delta_gain;
    float mask_r;
    float mask_g;
    float mask_b;
    float paper_white;   // HDR bridge only (`bridge::Params`)
    float white_rel;
    float knee;
    float fade_lo;
    float fade_hi;
    uint other_w;        // reduced size (flag 32): the other grid's size, the full
    uint other_h;        // picture's in prep and NR's in resolve
    float pad6;
};

float3 sanitize_sdr(float3 c) {
    return saturate(isfinite(c) ? c : float3(0.0, 0.0, 0.0));
}

float luma709(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// HDR bridge (PASS 2 and 3). Rust copy in `bridge.rs`: keep in step
// (test `hlsl_has_the_same_constants`).
static const float PQ_M1 = 0.1593017578125;
static const float PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375;
static const float PQ_C2 = 18.8515625;
static const float PQ_C3 = 18.6875;
static const float SDR_GAMMA = 2.2;

float3 pq_to_nits(float3 e) {
    float3 p = pow(saturate(e), 1.0 / PQ_M2);
    // max(): bases FXC can see are not negative (same values in range).
    return pow(max(max(p - PQ_C1, 0.0) / max(PQ_C2 - PQ_C3 * p, 1e-6), 0.0), 1.0 / PQ_M1) * 10000.0;
}

float3 nits_to_pq(float3 n) {
    float3 y = pow(saturate(n / 10000.0), PQ_M1);
    return pow(max((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y), 0.0), PQ_M2);
}

float3 bt2020_to_709(float3 c) {
    return float3(
        dot(c, float3(1.6604910, -0.5876411, -0.0728499)),
        dot(c, float3(-0.1245505, 1.1328999, -0.0083494)),
        dot(c, float3(-0.0181507, -0.1005789, 1.1187296)));
}

float3 bt709_to_2020(float3 c) {
    return float3(
        dot(c, float3(0.6274039, 0.3292830, 0.0433131)),
        dot(c, float3(0.0690973, 0.9195404, 0.0113623)),
        dot(c, float3(0.0163914, 0.0880133, 0.8955953)));
}

// Identity to the knee, then a Reinhard-extended shoulder reaching 1 at white_rel (C1 at the knee).
float tone1(float x) {
    if (x <= knee) return x;
    float uw = (white_rel - knee) / (1.0 - knee);
    float u = min((x - knee) / (1.0 - knee), uw);
    return knee + (1.0 - knee) * u * (1.0 + u / (uw * uw)) / (1.0 + u);
}

// Exact inverse of tone1 on [0, 1].
float tone_inv1(float y) {
    if (y <= knee) return y;
    float uw = (white_rel - knee) / (1.0 - knee);
    float v = min((y - knee) / (1.0 - knee), 1.0);
    float a = 1.0 - v;
    float u = 2.0 * v / (a + sqrt(a * a + 4.0 * v / (uw * uw)));
    return knee + (1.0 - knee) * u;
}

// Unclamped linear BT.709 relative to paper white. `precise` here and in
// sdr_from_rel: prep and resolve compile them apart and must get the same value.
float3 rel709_from_pq(float3 pq) {
    precise float3 r = bt2020_to_709(pq_to_nits(pq)) / paper_white;
    return r;
}

float3 sdr_from_rel(float3 rel) {
    precise float3 r = max(rel, 0.0);
    precise float m = max(r.r, max(r.g, r.b));
    // flag 16: the largest channel's curve for all three (channel ratios kept).
    precise float3 t = (flags & 16u) != 0u
        ? r * (m > knee ? tone1(m) / max(m, 1e-6) : 1.0)
        : float3(tone1(r.r), tone1(r.g), tone1(r.b));
    precise float3 s = pow(max(t, 0.0), 1.0 / SDR_GAMMA);
    return s;
}

float3 rel_from_sdr(float3 s) {
    float3 t = pow(saturate(s), SDR_GAMMA);
    if ((flags & 16u) != 0u) {
        float m = max(t.r, max(t.g, t.b));
        return t * (m > knee ? tone_inv1(m) / max(m, 1e-6) : 1.0);
    }
    return float3(tone_inv1(t.r), tone_inv1(t.g), tone_inv1(t.b));
}

// What the NR surface stores (fp16, or rgba8 with `color_format = rgba8`).
float3 as_nr_surface(float3 c) {
    if ((flags & 8u) != 0u) return round(c * 255.0) / 255.0;
    return float3(f16tof32(f32tof16(c.r)), f16tof32(f32tof16(c.g)), f16tof32(f32tof16(c.b)));
}

#if SCALED
// Reduced size (the SCALED variants). What NR is given for one picture
// texel: as is (PASS 0), or the bridge's SDR copy (PASS 2).
float3 prep_texel(int2 q) {
#if PASS == 2
    return sdr_from_rel(rel709_from_pq(sanitize_sdr(srcBare.Load(int3(q, 0)).rgb)));
#else
    return sanitize_sdr(srcBare.Load(int3(q, 0)).rgb);
#endif
}

// Bilinear over prep_texel at `pos` in picture pixels (texel centres at i + 0.5).
float3 prep_bilinear(float2 pos, int2 dim) {
    float2 f = pos - 0.5;
    float2 b = floor(f);
    float2 w = f - b;
    int2 i0 = clamp(int2(b), int2(0, 0), dim - 1);
    int2 i1 = clamp(int2(b) + 1, int2(0, 0), dim - 1);
    float3 c00 = prep_texel(int2(i0.x, i0.y));
    float3 c10 = prep_texel(int2(i1.x, i0.y));
    float3 c01 = prep_texel(int2(i0.x, i1.y));
    float3 c11 = prep_texel(int2(i1.x, i1.y));
    return lerp(lerp(c00, c10, w.x), lerp(c01, c11, w.x), w.y);
}

// NR's texel `p` from the full picture: four bilinear taps at the quarter
// points of its footprint (a box filter, close enough down to a third).
float3 prep_scaled(int2 p) {
    float2 r = float2(float(other_w), float(other_h)) / float2(float(width), float(height));
    float2 o = (float2(p) + 0.5) * r;
    float2 q = r * 0.25;
    int2 dim = int2(int(other_w), int(other_h));
    return 0.25 * (prep_bilinear(o + float2(-q.x, -q.y), dim) + prep_bilinear(o + float2(q.x, -q.y), dim)
                 + prep_bilinear(o + float2(-q.x, q.y), dim) + prep_bilinear(o + float2(q.x, q.y), dim));
}

// A texture NR's size, bilinear at the full picture's texel `p` (resolve).
float3 up_bilinear(Texture2D<float4> t, int2 p) {
    float2 pos = (float2(p) + 0.5) * float2(float(other_w), float(other_h)) / float2(float(width), float(height));
    float2 f = pos - 0.5;
    float2 b = floor(f);
    float2 w = f - b;
    int2 dim = int2(int(other_w), int(other_h));
    int2 i0 = clamp(int2(b), int2(0, 0), dim - 1);
    int2 i1 = clamp(int2(b) + 1, int2(0, 0), dim - 1);
    float3 c00 = t.Load(int3(i0.x, i0.y, 0)).rgb;
    float3 c10 = t.Load(int3(i1.x, i0.y, 0)).rgb;
    float3 c01 = t.Load(int3(i0.x, i1.y, 0)).rgb;
    float3 c11 = t.Load(int3(i1.x, i1.y, 0)).rgb;
    return lerp(lerp(c00, c10, w.x), lerp(c01, c11, w.x), w.y);
}
#endif

#if PASS == 0
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u && id.y == 0u && (flags & 4u) != 0u) {
        deltaBuf.Store2(0u, uint2(0u, 0u));
    }
    if (id.x >= width || id.y >= height) return;
    int2 p = int2(id.xy);
#if SCALED
    float3 s = prep_scaled(p);
    dst0[p] = float4(s, 1.0);
    dst2[p] = float4(s, 1.0);
#else
    float4 c = srcBare.Load(int3(p, 0));
    dst0[p] = float4(sanitize_sdr(c.rgb), 1.0);
#endif
    if ((flags & 1u) != 0u) {
        dst1[p] = float4(mask_r, mask_g, mask_b, 1.0);
    }
}
#elif PASS == 1
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    int2 p = int2(id.xy);
    float4 orig = srcBare.Load(int3(p, 0));
    float3 orig_rgb = sanitize_sdr(orig.rgb);
#if SCALED
    // NR's change at its size, filtered up, on the full-size picture.
    float3 nr_rgb = sanitize_sdr(orig_rgb + (sanitize_sdr(up_bilinear(srcNr, p)) - up_bilinear(srcPad, p)));
#else
    float3 nr_rgb = sanitize_sdr(srcNr.Load(int3(p, 0)).rgb);
#endif

    // Sparse 16x16 grid mean-absolute-difference meter (~0.002ms) proving whether
    // DLSS-NR actually modified pixels vs passthrough.
    if ((flags & 4u) != 0u && ((id.x | id.y) & 15u) == 0u) {
        float3 ad = abs(nr_rgb - orig_rgb);
        uint q = uint(round(((ad.r + ad.g + ad.b) * (1.0 / 3.0)) * 4096.0));
        uint ignored = 0u;
        deltaBuf.InterlockedAdd(0u, q, ignored);
        deltaBuf.InterlockedAdd(4u, 1u, ignored);
    }

    float3 composed = nr_rgb;
    if (blend_mode == 1u) {
        composed = lerp(orig_rgb, nr_rgb, saturate(mix_amount));
    } else if (blend_mode == 2u) {
        // Luminance-ratio composition with chroma transfer: preserves highlight roll-off.
        float lo = max(luma709(orig_rgb), 1e-4);
        float ln = max(luma709(nr_rgb), 1e-4);
        float ratio = clamp(ln / lo, 0.25, 4.0);
        float3 scaled = saturate(orig_rgb * ratio);
        float3 nr_chroma = nr_rgb - ln;
        float3 combined = saturate(scaled + nr_chroma * 0.5);
        composed = lerp(orig_rgb, combined, saturate(mix_amount));
    }

    bool left_side = (split_x > 0.5) && (float(p.x) < split_x);
    bool on_divider = (split_x > 0.5) && (abs(float(p.x) - split_x) < 1.25);

    float3 bare_final = left_side ? orig_rgb : composed;
    if (on_divider) {
        bare_final = float3(1.0, 0.25, 0.85);
    }
    dst0[p] = float4(bare_final, orig.a);

    if ((flags & 2u) != 0u) {
        float4 shown = srcHud.Load(int3(p, 0));
        float3 d = abs(shown.rgb - orig.rgb);
        float w = saturate(max(d.r, max(d.g, d.b)) * hud_delta_gain);
        float4 with_hud = float4(bare_final, shown.a);
        if (w > 0.0 && !on_divider) {
            with_hud = lerp(with_hud, shown, w);
        }
        dst1[p] = with_hud;
    }
}
#elif PASS == 2
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u && id.y == 0u && (flags & 4u) != 0u) {
        deltaBuf.Store2(0u, uint2(0u, 0u));
    }
    if (id.x >= width || id.y >= height) return;
    int2 p = int2(id.xy);
#if SCALED
    float3 s = prep_scaled(p);
    dst0[p] = float4(s, 1.0);
    dst2[p] = float4(s, 1.0);
#else
    float3 pq = sanitize_sdr(srcBare.Load(int3(p, 0)).rgb);
    dst0[p] = float4(sdr_from_rel(rel709_from_pq(pq)), 1.0);
#endif
    if ((flags & 1u) != 0u) {
        dst1[p] = float4(mask_r, mask_g, mask_b, 1.0);
    }
}
#elif PASS == 3
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    int2 p = int2(id.xy);
    float4 orig = srcBare.Load(int3(p, 0));
    float3 orig_pq = sanitize_sdr(orig.rgb);
    float3 rel = rel709_from_pq(orig_pq);
#if SCALED
    // Reduced size: what NR was given is kept (u2 of the prep), both filtered up.
    float3 in_q = up_bilinear(srcPad, p);
    float3 nr_rgb = sanitize_sdr(up_bilinear(srcNr, p));
#else
    // What NR was given, recomputed (not read back: two passes overwrite it).
    float3 in_q = as_nr_surface(sdr_from_rel(rel));
    float3 nr_rgb = sanitize_sdr(srcNr.Load(int3(p, 0)).rgb);
#endif

    if ((flags & 4u) != 0u && ((id.x | id.y) & 15u) == 0u) {
        float3 ad = abs(nr_rgb - in_q);
        uint q = uint(round(((ad.r + ad.g + ad.b) * (1.0 / 3.0)) * 4096.0));
        uint ignored = 0u;
        deltaBuf.InterlockedAdd(0u, q, ignored);
        deltaBuf.InterlockedAdd(4u, 1u, ignored);
    }

    // direct: all of NR's change; mix: times mix_amount (to 5); ratio: as mix up to 1.
    float k = blend_mode == 0u ? 1.0 : clamp(mix_amount, 0.0, blend_mode == 1u ? 5.0 : 1.0);
    // Above paper white the change fades out: highlights stay the title's.
    float fade = 1.0 - smoothstep(fade_lo, fade_hi, max(rel.r, max(rel.g, rel.b)));
    float3 d709 = (rel_from_sdr(nr_rgb) - rel_from_sdr(in_q)) * (k * fade);
    // Added to the unclamped original: colours outside BT.709 are kept.
    float3 d2020 = bt709_to_2020(d709) * paper_white;
    float3 composed = all(d2020 == 0.0) ? orig_pq : nits_to_pq(max(pq_to_nits(orig_pq) + d2020, 0.0));

    bool left_side = (split_x > 0.5) && (float(p.x) < split_x);
    bool on_divider = (split_x > 0.5) && (abs(float(p.x) - split_x) < 1.25);

    float3 bare_final = left_side ? orig_pq : composed;
    if (on_divider) {
        // The SDR divider's colour at paper white, not at 10000 nits.
        bare_final = nits_to_pq(max(bt709_to_2020(float3(1.0, 0.25, 0.85)), 0.0) * paper_white);
    }
    dst0[p] = float4(bare_final, orig.a);

    if ((flags & 2u) != 0u) {
        float4 shown = srcHud.Load(int3(p, 0));
        float3 d = abs(shown.rgb - orig.rgb);
        float w = saturate(max(d.r, max(d.g, d.b)) * hud_delta_gain);
        float4 with_hud = float4(bare_final, shown.a);
        if (w > 0.0 && !on_divider) {
            with_hud = lerp(with_hud, shown, w);
        }
        dst1[p] = with_hud;
    }
}
#endif
"#;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    width: u32,
    height: u32,
    blend_mode: u32,
    flags: u32,
    mix_amount: f32,
    split_x: f32,
    hud_delta_gain: f32,
    mask_r: f32,
    mask_g: f32,
    mask_b: f32,
    paper_white: f32,
    white_rel: f32,
    knee: f32,
    fade_lo: f32,
    fade_hi: f32,
    other_w: u32,
    other_h: u32,
    pad: f32,
}
const _: () = assert!(size_of::<Constants>() == CONSTANTS as usize * 4);

pub(crate) struct Shared {
    root: ID3D12RootSignature,
    /// `PASS_PREP`, `PASS_RESOLVE`.
    pipelines: [ID3D12PipelineState; 2],
    /// `PASS_PREP_HDR`, `PASS_RESOLVE_HDR` (`None` if they did not compile).
    hdr_pipelines: Option<[ID3D12PipelineState; 2]>,
    /// The four passes' SCALED variants, by pass (`None` if any
    /// did not compile: NR then runs at the output's size).
    scaled_pipelines: Option<[ID3D12PipelineState; 4]>,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded; descriptor ring advances atomically.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub(crate) fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED
        .get_or_init(|| Shared::new(device))
        .as_ref()
        .map_err(Clone::clone)
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Self, String> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SRVS, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, TABLE - SRVS, SRVS),
        ];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: live root-sig description and device.
        let (root, views) = unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("dlssnr root signature serialize failed ({e})"))?;
            let blob = blob.ok_or("dlssnr root signature returned no blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("dlssnr CreateRootSignature failed ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: TABLE * TABLES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("dlssnr descriptor heap failed ({e})"))?;
            (root, views)
        };

        let make_variant = |pass: usize, scaled: bool| -> Result<ID3D12PipelineState, String> {
            let code = compile_pass(pass, scaled)?;
            // SAFETY: live root signature and compiled DXBC bytecode.
            unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("dlssnr compute PSO pass {pass} failed ({e})"))
        };
        let make = |pass: usize| make_variant(pass, false);
        let pipelines = [make(PASS_PREP)?, make(PASS_RESOLVE)?];
        // The bridge's passes may fail alone: NR then runs as before, without the bridge.
        let hdr_pipelines = match (make(PASS_PREP_HDR), make(PASS_RESOLVE_HDR)) {
            (Ok(prep), Ok(resolve)) => Some([prep, resolve]),
            (Err(why), _) | (_, Err(why)) => {
                tracing::error!("dlssnr: {why}; HDR bridge unavailable");
                None
            }
        };
        let scaled_pipelines = (|| -> Result<[ID3D12PipelineState; 4], String> {
            Ok([
                make_variant(PASS_PREP, true)?,
                make_variant(PASS_RESOLVE, true)?,
                make_variant(PASS_PREP_HDR, true)?,
                make_variant(PASS_RESOLVE_HDR, true)?,
            ])
        })()
        .map_err(|why| tracing::error!("dlssnr: {why}; reduced size (scale) unavailable"))
        .ok();
        // SAFETY: live heap and device.
        unsafe {
            Ok(Self {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                root,
                pipelines,
                hdr_pipelines,
                scaled_pipelines,
                next: AtomicU32::new(0),
            })
        }
    }

    /// Whether the HDR bridge's passes compiled.
    pub(crate) fn bridge_ready(&self) -> bool {
        self.hdr_pipelines.is_some()
    }

    /// Whether the passes' reduced-size variants compiled (`scale`).
    pub(crate) fn scaled_ready(&self) -> bool {
        self.scaled_pipelines.is_some()
    }

    fn alloc_table(&self) -> (usize, u64) {
        let slot = self.next.fetch_add(1, Relaxed) % TABLES;
        let offset = u64::from(slot * TABLE * self.step);
        (self.cpu + offset as usize, self.gpu + offset)
    }

    fn write_srv(
        &self,
        device: &ID3D12Device,
        base_cpu: usize,
        slot: u32,
        res: &ID3D12Resource,
        format: DXGI_FORMAT,
    ) {
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base_cpu + (slot * self.step) as usize,
        };
        // SAFETY: live resource and valid descriptor slot.
        unsafe { device.CreateShaderResourceView(res, Some(&srv), handle) };
    }

    fn write_uav(
        &self,
        device: &ID3D12Device,
        base_cpu: usize,
        slot: u32,
        res: &ID3D12Resource,
        format: DXGI_FORMAT,
    ) {
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV::default(),
            },
        };
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base_cpu + ((SRVS + slot) * self.step) as usize,
        };
        // SAFETY: live UAV-capable resource and valid descriptor slot.
        unsafe { device.CreateUnorderedAccessView(res, None, Some(&uav), handle) };
    }

    fn write_raw_uav(
        &self,
        device: &ID3D12Device,
        base_cpu: usize,
        slot: u32,
        buf: &ID3D12Resource,
        dwords: u32,
    ) {
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: dwords,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base_cpu + ((SRVS + slot) * self.step) as usize,
        };
        // SAFETY: live raw buffer and valid descriptor slot.
        unsafe { device.CreateUnorderedAccessView(buf, None, Some(&uav), handle) };
    }

    /// Records `PASS 0`: converts `src_bare` into `dst_nr_in` (and optionally
    /// fills `dst_mask` with `mask_rgb` and zeroes `delta_buf`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_prep(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        size: [u32; 2],
        src_bare: &ID3D12Resource,
        src_format: DXGI_FORMAT,
        dst_nr_in: &ID3D12Resource,
        nr_format: DXGI_FORMAT,
        dst_mask: Option<&ID3D12Resource>,
        mask_rgb: Option<[f32; 3]>,
        delta_buf: Option<&ID3D12Resource>,
        hdr: Option<&bridge::Params>,
        scaled: Option<([u32; 2], &ID3D12Resource)>,
    ) {
        let (cpu, gpu) = self.alloc_table();
        self.write_srv(device, cpu, 0, src_bare, src_format);
        self.write_uav(device, cpu, 0, dst_nr_in, nr_format);
        // Reduced size: the grid is NR's, the picture `size`; `keep` gets what NR is given.
        let grid = scaled.map_or(size, |(nr_size, keep)| {
            self.write_uav(device, cpu, 2, keep, nr_format);
            nr_size
        });
        let (mut flags, rgb) = match (dst_mask, mask_rgb) {
            (Some(mask), Some(rgb)) => {
                self.write_uav(device, cpu, 1, mask, DXGI_FORMAT_R8G8B8A8_UNORM);
                (FLAG_WRITE_MASK, rgb)
            }
            _ => (0, [1.0; 3]),
        };
        if let Some(buf) = delta_buf {
            self.write_raw_uav(device, cpu, 3, buf, 2);
            flags |= FLAG_MEASURE_DELTA;
        }
        if scaled.is_some() {
            flags |= FLAG_SCALED;
        }
        let constants = with_bridge(
            Constants {
                width: grid[0],
                height: grid[1],
                other_w: size[0],
                other_h: size[1],
                flags,
                mask_r: rgb[0],
                mask_g: rgb[1],
                mask_b: rgb[2],
                ..Default::default()
            },
            hdr,
            nr_format,
        );
        let pass = if hdr.is_some() { PASS_PREP_HDR } else { PASS_PREP };
        self.dispatch(list, pass, gpu, &constants, grid);
    }

    /// Records `PASS 1`: composes `src_nr` against `src_bare` into
    /// `dst_bare_out`, and optionally re-composites single-plane HUD from
    /// `src_shown_hud` into `dst_hud_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_resolve(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        size: [u32; 2],
        src_bare: &ID3D12Resource,
        src_format: DXGI_FORMAT,
        src_nr: &ID3D12Resource,
        nr_format: DXGI_FORMAT,
        dst_bare_out: &ID3D12Resource,
        out_format: DXGI_FORMAT,
        hud_pair: Option<(&ID3D12Resource, &ID3D12Resource)>,
        delta_buf: Option<&ID3D12Resource>,
        blend_mode: u32,
        mix_amount: f32,
        compare_split: f32,
        hud_delta_gain: f32,
        hdr: Option<&bridge::Params>,
        scaled: Option<([u32; 2], &ID3D12Resource)>,
    ) {
        let (cpu, gpu) = self.alloc_table();
        self.write_srv(device, cpu, 0, src_bare, src_format);
        self.write_srv(device, cpu, 1, src_nr, nr_format);
        // Reduced size: `kept` is what NR was given (t3), both read at `nr_size`.
        let nr_size = scaled.map(|(nr_size, kept)| {
            self.write_srv(device, cpu, 3, kept, nr_format);
            nr_size
        });
        self.write_uav(device, cpu, 0, dst_bare_out, out_format);
        let mut flags = if let Some((src_hud, dst_hud_out)) = hud_pair {
            self.write_srv(device, cpu, 2, src_hud, src_format);
            self.write_uav(device, cpu, 1, dst_hud_out, out_format);
            FLAG_HAS_HUD_OVERLAY
        } else {
            0
        };
        if let Some(buf) = delta_buf {
            self.write_raw_uav(device, cpu, 3, buf, 2);
            flags |= FLAG_MEASURE_DELTA;
        }
        if nr_size.is_some() {
            flags |= FLAG_SCALED;
        }
        let other = nr_size.unwrap_or([0, 0]);
        let split_x = if compare_split > 0.005 {
            compare_split.clamp(0.0, 1.0) * (size[0] as f32)
        } else {
            0.0
        };
        let constants = with_bridge(
            Constants {
                width: size[0],
                height: size[1],
                blend_mode,
                flags,
                mix_amount,
                split_x,
                hud_delta_gain,
                other_w: other[0],
                other_h: other[1],
                ..Default::default()
            },
            hdr,
            nr_format,
        );
        let pass = if hdr.is_some() { PASS_RESOLVE_HDR } else { PASS_RESOLVE };
        self.dispatch(list, pass, gpu, &constants, size);
    }

    fn dispatch(
        &self,
        list: &ID3D12GraphicsCommandList,
        pass: usize,
        gpu_table: u64,
        constants: &Constants,
        size: [u32; 2],
    ) {
        let gx = size[0].div_ceil(8);
        let gy = size[1].div_ceil(8);
        // SAFETY: open command list, live heap/root/PSO, valid constants pointer.
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            // Bridge passes are only asked for when `bridge_ready`; else the SDR pass as before.
            // Reduced size: the pass's SCALED variant (only asked for when `scaled_ready`).
            let scaled = self.scaled_pipelines.as_ref().filter(|_| constants.flags & FLAG_SCALED != 0);
            let pso = if let Some(variants) = scaled {
                &variants[pass]
            } else {
                match (pass, &self.hdr_pipelines) {
                    (PASS_PREP_HDR, Some(h)) => &h[0],
                    (PASS_RESOLVE_HDR, Some(h)) => &h[1],
                    (PASS_PREP_HDR, None) => &self.pipelines[PASS_PREP],
                    (PASS_RESOLVE_HDR, None) => &self.pipelines[PASS_RESOLVE],
                    _ => &self.pipelines[pass],
                }
            };
            list.SetPipelineState(pso);
            list.SetComputeRoot32BitConstants(
                0,
                CONSTANTS,
                std::ptr::from_ref(constants).cast(),
                0,
            );
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_table });
            list.Dispatch(gx, gy, 1);
        }
    }
}

/// The bridge's root constants (none without it: the constants stay as before).
fn with_bridge(mut c: Constants, hdr: Option<&bridge::Params>, nr_format: DXGI_FORMAT) -> Constants {
    if let Some(b) = hdr {
        c.paper_white = b.paper_white;
        c.white_rel = b.white_rel;
        c.knee = b.knee;
        c.fade_lo = b.fade_lo;
        c.fade_hi = b.fade_hi;
        if nr_format == DXGI_FORMAT_R8G8B8A8_UNORM {
            c.flags |= FLAG_NR_RGBA8;
        }
        if b.max_rgb {
            c.flags |= FLAG_MAX_RGB;
        }
    }
    c
}

fn compile_pass(pass: usize, scaled: bool) -> Result<Vec<u8>, String> {
    let source = format!("#define PASS {pass}\n#define SCALED {}\n{SOURCE}", u8::from(scaled));
    crate::host::compile(
        &source,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .map_err(|e| format!("dlssnr pass {pass} did not compile ({e})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlssnr_prep_and_resolve_shaders_compile_to_cs_5_1() {
        let prep = compile_pass(PASS_PREP, false).expect("PASS 0 (prep) must compile");
        let resolve = compile_pass(PASS_RESOLVE, false).expect("PASS 1 (resolve) must compile");
        assert!(!prep.is_empty());
        assert!(!resolve.is_empty());
        let prep_hdr = compile_pass(PASS_PREP_HDR, false).expect("PASS 2 (HDR prep) must compile");
        let resolve_hdr = compile_pass(PASS_RESOLVE_HDR, false).expect("PASS 3 (HDR resolve) must compile");
        assert!(!prep_hdr.is_empty());
        assert!(!resolve_hdr.is_empty());
    }

    /// The reduced-size variants (`scale`) compile too.
    #[test]
    fn dlssnr_scaled_variants_compile_to_cs_5_1() {
        for pass in [PASS_PREP, PASS_RESOLVE, PASS_PREP_HDR, PASS_RESOLVE_HDR] {
            let code = compile_pass(pass, true).unwrap_or_else(|e| panic!("SCALED pass {pass} must compile: {e}"));
            assert!(!code.is_empty());
        }
    }

    /// The HLSL copy of the bridge uses the constants the Rust copy is tested with
    /// (read back from `SOURCE` as f32, so the printed digits do not matter).
    #[test]
    fn hlsl_has_the_same_constants() {
        let scalar = |name: &str| -> f32 {
            let at = SOURCE.find(&format!("static const float {name} = ")).unwrap_or_else(|| panic!("no {name}"));
            let rest = &SOURCE[at..];
            let value = &rest[rest.find('=').unwrap() + 1..rest.find(';').unwrap()];
            value.trim().parse().unwrap()
        };
        assert_eq!(scalar("PQ_M1"), bridge::PQ_M1);
        assert_eq!(scalar("PQ_M2"), bridge::PQ_M2);
        assert_eq!(scalar("PQ_C1"), bridge::PQ_C1);
        assert_eq!(scalar("PQ_C2"), bridge::PQ_C2);
        assert_eq!(scalar("PQ_C3"), bridge::PQ_C3);
        assert_eq!(scalar("SDR_GAMMA"), bridge::SDR_GAMMA);
        // Every `float3(a, b, c)` of three numbers in the source.
        let rows: Vec<[f32; 3]> = SOURCE
            .split("float3(")
            .skip(1)
            .filter_map(|tail| {
                let parts: Vec<f32> = tail[..tail.find(')')?].split(',').map(|v| v.trim().parse().ok()).collect::<Option<_>>()?;
                <[f32; 3]>::try_from(parts).ok()
            })
            .collect();
        for (name, m) in [("BT2020_TO_709", &bridge::BT2020_TO_709), ("BT709_TO_2020", &bridge::BT709_TO_2020)] {
            for r in m {
                assert!(rows.contains(r), "SOURCE lacks the {name} row {r:?}");
            }
        }
    }

    /// Bridge off: passes 0 and 1 with the constants as before (the new fields zero, no new flag).
    #[test]
    fn hdr_bridge_off_leaves_the_constants_as_before() {
        let base = Constants { width: 8, height: 8, flags: FLAG_MEASURE_DELTA, mix_amount: 1.0, ..Default::default() };
        let off = with_bridge(base, None, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(off.flags, FLAG_MEASURE_DELTA);
        assert_eq!(
            [off.paper_white, off.white_rel, off.knee, off.fade_lo, off.fade_hi, off.pad],
            [0.0; 6]
        );
        let p = bridge::Params::new(203.0, 1000.0);
        let on = with_bridge(base, Some(&p), DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(on.flags, FLAG_MEASURE_DELTA | FLAG_NR_RGBA8);
        assert_eq!(on.paper_white, 203.0);
        let fp16 = with_bridge(base, Some(&p), DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(fp16.flags, FLAG_MEASURE_DELTA);
        let max_rgb = with_bridge(base, Some(&bridge::Params { max_rgb: true, ..p }), DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(max_rgb.flags, FLAG_MEASURE_DELTA | FLAG_MAX_RGB);
        // The HLSL tests the same bit.
        assert!(SOURCE.contains(&format!("(flags & {FLAG_MAX_RGB}u)")));
    }
}
