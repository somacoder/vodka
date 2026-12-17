// 76cf21306691cd0c, pixel: Display output encode (1 fullscreen triangle). Calibrates the game + UI
// image (linear AP1 nits) and encodes it for the swap chain: gamma, sRGB, scRGB or HDR10 PQ.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (12 dwords): ud[2].x = slot 0 table (A)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - s0, space0: immediate static sampler
// - ISG1: SV_Position0 (reg 0, xyzw, noperspective, xy used), COLOR0 (reg 1, xyzw, linear, unused),
//         TEXCOORD0 (reg 2, xy, linear, xy used)
// - OSG1: SV_Target0 (reg 0, xyzw)
//
// Table A: +0 display constants (raw view, t253 shift), +32 blue noise (Texture2DArray), +64 source
// (Texture2D), +96 calibration constants, +128 dither constants. A word with bit 31 set addresses
// the shared constant view at HEAP_VIEW_SLOT, byte word << 4.
//
// The arithmetic follows the translation operation for operation (fused multiply-adds, the console's
// zero-guarded multiplies), so with the built-in HDR tone mapper off every output matches it.
//
// Built-in HDR tone mapping (#2182): with the tone mapper on (hdr_tonemap_params.hlsli) and an HDR
// signal (transfer 2 = scRGB, 3 = PQ), the composite has already mapped the scene to the display's
// peak (hdr_tonemap.hlsli). This pass then skips the game's highlight shoulder, which would compress
// the highlights a second time, and keeps the signed AP1 that PsychoV35 fits to BT.2020 instead of
// clamping it at zero. The calibration (black point, contrast, gain) still applies, as the UI drawn
// into the source expects it. For HDR10, roll off only the extra headroom that calibration needs.

#include "view_heap_layout.hlsli"
#include "hdr_tonemap_params.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);

static const uint SHIFT_MAX_SLOT = 2097151u;

struct PSInput
{
    noperspective float4 svPos : SV_Position; // reg 0: xyzw (xy used)
    linear        float4 col   : COLOR0;      // reg 1: xyzw (unused)
    linear        float2 uv    : TEXCOORD0;   // reg 2: xy
};

ByteAddressBuffer open_raw(uint word, uint shift, out uint base_off)
{
    bool hi = (word >> 31u) != 0u;
    base_off = hi ? (word << 4u) : shift;
    ByteAddressBuffer buf = ResourceDescriptorHeap[hi ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
    return buf;
}

// pow(x, e) as the console computes it: exp2(log2(x) * e), with a zero product when either factor
// is zero, so pow(1, e) and pow(x, 0) stay 1 even for infinite operands.
float guarded_pow(float x, float e)
{
    float l = log2(x);
    return exp2((l == 0.0f || e == 0.0f) ? 0.0f : l * e);
}

// Transfer 0: x^(1/g), from the console's general form with a zero black offset.
float gamma_encode(float x, float g)
{
    float invG = rcp(g);
    float black = guarded_pow(0.0f, invG);
    float range = 1.0f - black;
    float norm = rcp(exp2((g == 0.0f) ? 0.0f : g * log2(range)));
    float v = max(0.0f, (x == 0.0f) ? 0.0f : x * norm);
    return mad(-black, rcp(range), guarded_pow(v, invG));
}

// Transfer 1: (1 + off) * x^(1/g) - off, with the matching linear segment below the threshold.
float srgb_encode(float x, float g, float off)
{
    float gm1 = g - 1.0f;
    float op1 = off + 1.0f;
    float og = off * g;
    float ratio = (og == 0.0f) ? 0.0f : og * rcp(op1 * gm1);
    float threshold = exp2((g == 0.0f) ? 0.0f : g * log2(ratio));
    if (x < threshold)
    {
        float k1 = exp2((gm1 == 0.0f) ? 0.0f : log2(gm1 * rcp(off)) * gm1);
        float k2Base = (op1 == 0.0f) ? 0.0f : op1 * rcp(g);
        float k2 = exp2((g == 0.0f) ? 0.0f : g * log2(k2Base));
        float xk1 = (x == 0.0f) ? 0.0f : k1 * x;
        return (xk1 == 0.0f) ? 0.0f : xk1 * k2;
    }
    return mad(guarded_pow(x, rcp(g)), op1, -off);
}

float3 fit_calibrated_peak(float3 rgb, float gain, float contrast, float blackPt)
{
    const float peak = asfloat(hdr_tonemap_load4(16u).x);
    const float calibratedPeak = mad(contrast, mad(gain, peak, -blackPt), blackPt);
    const float width = min(peak, calibratedPeak - peak);
    const float top = max(rgb.r, max(rgb.g, rgb.b));
    if (width > 0.0f && top > peak - width)
    {
        // Join the identity at peak - width to a flat peak at peak + width,
        // matching both slopes. Scale the channels together to preserve hue.
        const float remaining = max(0.0f, peak + width - top);
        const float fitted = peak - remaining * remaining / (4.0f * width);
        rgb *= fitted / top;
    }
    return rgb;
}

float4 main(PSInput inp) : SV_Target0
{
    const uint row = (ud[2].x >> 5u) << 2u;
    const uint4 words = t_tables.Load4(row); // table A + 0, + 32, + 64, + 96

    Texture2D<float4> srcTex = ResourceDescriptorHeap[min(words.z, NULL_SLOT)];
    const float4 src = srcTex.SampleLevel(s0, inp.uv, 0.0f);

    // Calibration (table A + 96).
    uint calBase;
    ByteAddressBuffer cal = open_raw(words.w, 0u, calBase);
    const float maxNits  = asfloat(cal.Load(calBase + 84u));
    const float kneeFrac = asfloat(cal.Load(calBase + 92u));
    const float slope    = asfloat(cal.Load(calBase + 96u));
    const float blackPt  = asfloat(cal.Load(calBase + 120u));
    const float gain     = asfloat(cal.Load(calBase + 140u));
    const float contrast = asfloat(cal.Load(calBase + 148u));

    // Display (table A + 0): .x = transfer (0 gamma, 1 sRGB, 2 scRGB, 3 PQ), .y = D60 to D65.
    uint outBase;
    ByteAddressBuffer disp = open_raw(words.x, t_shifts.Load(min(words.x, SHIFT_MAX_SLOT) << 2u), outBase);
    const uint2 mode = disp.Load2(outBase + 88u);

    const bool mapped = mode.x >= 2u && hdr_tonemap_active();

    // The mapped signal is signed, so instead of the zero clamp below, NaN reads as zero and the
    // input stays within the half-float range the source can hold.
    float3 s = src.rgb;
    [branch]
    if (mapped)
    {
        s = clamp(select(isnan(s), 0.0f, s), -65504.0f, 65504.0f);
    }
    float3 c = mad(contrast, mad(gain, s, -blackPt), blackPt);
    [branch]
    if (!mapped)
    {
        // Highlight shoulder on AP1 luminance above maxNits * kneeFrac.
        c = max(0.0f, c);
        float y = mad(0.05368952081f, c.b, mad(0.2722287178f, c.r, 0.6740816832f * c.g));
        float over = max(0.0f, mad(kneeFrac, -maxNits, y));
        float headroom = max(9.999999975e-07f, mad(kneeFrac, -maxNits, maxNits));
        float yOut = mad(over, rcp(mad(over * rcp(headroom), slope, 1.0f)), min(y, maxNits * kneeFrac));
        c *= yOut * rcp(max(9.999999975e-07f, y));
    }

    // AP1 to CIE XYZ (D60), then optionally Bradford D60 to D65.
    float3 xyz = float3(
        mad(0.1561876833f, c.b, mad(0.1340042055f, c.g, 0.6624541283f * c.r)),
        mad(0.05368952081f, c.b, mad(0.6740816832f, c.g, 0.2722287178f * c.r)),
        mad(1.010339022f, c.b, mad(0.004060729872f, c.g, -0.00557465991f * c.r)));
    [branch]
    if (mode.y != 0u)
    {
        xyz = float3(
            mad(0.01595330052f, xyz.z, mad(-0.006113269832f, xyz.y, 0.9872239828f * xyz.x)),
            mad(0.005330020096f, xyz.z, mad(1.001860023f, xyz.y, -0.007598360069f * xyz.x)),
            mad(1.081680059f, xyz.z, mad(-0.005095949862f, xyz.y, 0.003072570078f * xyz.x)));
    }

    // Output primaries (display constants + 0, row-major 3x3).
    const float4 m0 = asfloat(disp.Load4(outBase));
    const float4 m1 = asfloat(disp.Load4(outBase + 16u));
    const float  m8 = asfloat(disp.Load(outBase + 32u));
    const float3 rgb = float3(
        mad(m0.z, xyz.z, mad(m0.y, xyz.y, m0.x * xyz.x)),
        mad(m1.y, xyz.z, mad(m1.x, xyz.y, m0.w * xyz.x)),
        mad(m8,   xyz.z, mad(m1.w, xyz.y, m1.z * xyz.x)));

    float3 enc = rgb;
    [branch]
    if (mode.x > 1u)
    {
        [branch]
        if (mode.x == 2u)
        {
            // scRGB: display range [lo, hi] nits, back to XYZ, to BT.709 with 80 nits = 1.
            const float3 tail = asfloat(disp.Load3(outBase + 68u)); // .x = s22, .y = lo, .z = hi
            const float4 sa   = asfloat(disp.Load4(outBase + 36u)); // s00 s01 s02 s10
            const float4 sb   = asfloat(disp.Load4(outBase + 52u)); // s11 s12 s20 s21
            float3 sc = mad(rgb, tail.z - tail.y, tail.y);
            if (!mapped)
            {
                sc = max(0.0f, sc);
            }
            const float3 sx = float3(
                mad(sa.z,   sc.b, mad(sa.y, sc.g, sa.x * sc.r)),
                mad(sb.y,   sc.b, mad(sb.x, sc.g, sa.w * sc.r)),
                mad(tail.x, sc.b, mad(sb.w, sc.g, sb.z * sc.r)));
            const float3 bt709 = float3(
                mad(-0.4986107647f, sx.z, mad(-1.53738296f, sx.y, 3.240969419f * sx.x)),
                mad(0.04155509919f, sx.z, mad(1.87596786f, sx.y, -0.9692438841f * sx.x)),
                mad(1.056971312f, sx.z, mad(-0.2039768398f, sx.y, 0.0556300208f * sx.x)));
            const float inv80 = rcp(min(80.0f, tail.z));
            enc = select(bt709 == 0.0f, 0.0f, bt709 * inv80);
        }
        else if (mode.x == 3u)
        {
            // HDR10: SMPTE ST 2084 (PQ), 10000 nits = 1.
            float3 nits = rgb;
            [branch]
            if (mapped)
            {
                nits = fit_calibrated_peak(rgb, gain, contrast, blackPt);
            }
            float3 p = pow(9.999999747e-05f * max(0.0f, nits), 0.1593017578f);
            enc = pow(mad(18.8515625f, p, 0.8359375f) * rcp(mad(18.6875f, p, 1.0f)), 78.84375f);
        }
    }
    else
    {
        const float g = asfloat(disp.Load(outBase + 80u));
        const float3 s = saturate(rgb);
        [branch]
        if (mode.x != 0u)
        {
            const float off = asfloat(disp.Load(outBase + 84u));
            enc = float3(srgb_encode(s.r, g, off), srgb_encode(s.g, g, off), srgb_encode(s.b, g, off));
        }
        else
        {
            enc = float3(gamma_encode(s.r, g), gamma_encode(s.g, g), gamma_encode(s.b, g));
        }
    }

    // Blue-noise dither (table A + 128 constants, table A + 32 noise).
    uint ditherBase;
    ByteAddressBuffer ditherCb = open_raw(t_tables.Load(row + 16u), 0u, ditherBase);
    const uint4 dither = ditherCb.Load4(ditherBase + 32u); // .x on, .y animated, .z triangular, .w amplitude
    [branch]
    if (dither.x != 0u)
    {
        const uint frame = ditherCb.Load(ditherBase + 92u);
        const uint2 px = uint2(inp.svPos.xy) & 63u;
        const uint slice = (dither.y != 0u) ? (frame & 31u) : 31u;
        Texture2DArray<float4> noiseTex = ResourceDescriptorHeap[min(words.y, NULL_SLOT)];
        float n = mad(noiseTex.Load(int4(px, slice, 0)).x, 2.0f, -1.0f);
        if (dither.z != 0u)
        {
            n = (1.0f - sqrt(1.0f - abs(n))) * sign(n);
        }
        enc = mad(asfloat(dither.w), n, enc);
    }

    return float4(enc, src.a);
}
