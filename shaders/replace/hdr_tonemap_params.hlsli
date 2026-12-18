#ifndef VODKA_HDR_TONEMAP_PARAMS_HLSLI
#define VODKA_HDR_TONEMAP_PARAMS_HLSLI

// The host's settings for the built-in HDR tone mapper (hdr_tonemap.hlsli):
// a raw view of HDR_TONEMAP_BYTES bytes at view-heap slot HDR_TONEMAP_SLOT.
// The includer defines HEAP_VIEW_SLOT first. A heap that shows nothing there
// reads zeros, and a slot that holds anything else fails the magic word, so
// either way the tone mapper stays off and the game's own path runs.
//
// Byte  Field
//    0  HDR_TONEMAP_MAGIC
//    4  HDR_TONEMAP_VERSION
//    8  flags: HDR_TONEMAP_ACTIVE
//   16  peak nits, paper white nits, exposure, highlights
//   32  shadows, contrast, saturation, flare
//   48  grade strength, cone response exponent, adaptive anchor, background anchor
//   64  gamut compression, target gamut (uint), compression, human gamut conditioning (uint)
//   80  gamut fill (uint), fit mode (uint), fit power, (reserved)
//   96  black level lift (nits, or a fraction when negative), black level rate (1/nits, base 2), (reserved), (reserved)

#ifndef HDR_TONEMAP_SLOT
#define HDR_TONEMAP_SLOT (HEAP_VIEW_SLOT + 2u)
#endif

static const uint HDR_TONEMAP_MAGIC = 0x4D544856u; // "VHTM"
static const uint HDR_TONEMAP_VERSION = 2u;
static const uint HDR_TONEMAP_BYTES = 112u;
static const uint HDR_TONEMAP_ACTIVE = 1u;

uint4 hdr_tonemap_load4(uint byte_offset)
{
#ifdef HDR_TONEMAP_TEST_WORDS
    return HDR_TONEMAP_TEST_WORDS(byte_offset);
#else
    ByteAddressBuffer settings = ResourceDescriptorHeap[HDR_TONEMAP_SLOT];
    return settings.Load4(byte_offset);
#endif
}

bool hdr_tonemap_active()
{
    uint4 head = hdr_tonemap_load4(0u);
    return head.x == HDR_TONEMAP_MAGIC && head.y == HDR_TONEMAP_VERSION && (head.z & HDR_TONEMAP_ACTIVE) != 0u;
}

struct HdrTonemap
{
    float peak_nits;
    float paper_white_nits;
    float exposure;
    float highlights;
    float shadows;
    float contrast;
    float saturation;
    float flare;
    float grade_strength;
    float cone_response_exponent;
    float adaptive_anchor;
    float background_anchor;
    float gamut_compression;
    uint target_gamut;
    float compression;
    bool human_gamut_conditioning;
    bool gamut_fill;
    uint fit_mode;
    float fit_power;
    float black_lift;
    float black_rate;
};

HdrTonemap hdr_tonemap_load()
{
    float4 a = asfloat(hdr_tonemap_load4(16u));
    float4 b = asfloat(hdr_tonemap_load4(32u));
    float4 c = asfloat(hdr_tonemap_load4(48u));
    uint4 d = hdr_tonemap_load4(64u);
    uint4 e = hdr_tonemap_load4(80u);
    float4 f = asfloat(hdr_tonemap_load4(96u));
    HdrTonemap t;
    t.peak_nits = a.x;
    t.paper_white_nits = a.y;
    t.exposure = a.z;
    t.highlights = a.w;
    t.shadows = b.x;
    t.contrast = b.y;
    t.saturation = b.z;
    t.flare = b.w;
    t.grade_strength = c.x;
    t.cone_response_exponent = c.y;
    t.adaptive_anchor = c.z;
    t.background_anchor = c.w;
    t.gamut_compression = asfloat(d.x);
    t.target_gamut = d.y;
    t.compression = asfloat(d.z);
    t.human_gamut_conditioning = d.w != 0u;
    t.gamut_fill = e.x != 0u;
    t.fit_mode = e.y;
    t.fit_power = asfloat(e.z);
    t.black_lift = f.x;
    t.black_rate = f.y;
    return t;
}

#endif
