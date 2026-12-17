#ifndef VODKA_HDR_TONEMAP_HLSLI
#define VODKA_HDR_TONEMAP_HLSLI

// Built-in HDR tone mapping (issue #2182): RenoDX's PsychoV35 curve
// (psychotm_test35) in place of the game's final HDR 3D LUT, ported from
// sov87's hdr-larp (GPL-3.0-or-later) with beefsugar's shadow toe fix.
// RenoDX's shaders (renodx/, MIT) are by Carlos Lopez Jr.; see renodx/README.md.
//
// The composite feeds the decoded scene, after the game's colour grading
// LUTs, to hdr_tonemap_apply and writes the result where the final LUT's
// output went: signed AP1 in nits. The PQ pass (76cf21306691cd0c) then skips
// the game's highlight shoulder, which would compress the curve a second time.

#include "hdr_tonemap_params.hlsli"
#include "renodx/tonemap/psychov/test35.hlsli"

// Linear scene in the composite's working primaries (BT.709), 1.0 = paper
// white, to signed AP1 in nits.
float3 hdr_tonemap_apply(HdrTonemap t, float3 scene_bt709)
{
    float peak = max(t.peak_nits, 100.0f);
    float paper_white = clamp(t.paper_white_nits, 50.0f, peak);
    float3 anchor = t.adaptive_anchor.xxx;
    float3 background = t.background_anchor.xxx;
    float3 mapped = renodx::tonemap::psychov::psychotm_test35(
        scene_bt709, max(peak / paper_white, 1.0f),
        t.exposure, t.highlights, t.shadows, t.contrast, t.saturation, 1.0f, 100.0f,
        1.0f, 1.0f, 0, t.cone_response_exponent, anchor, background,
        t.gamut_compression, (int)t.target_gamut, 1.0f, t.compression,
        renodx::tonemap::psychov::PSYCHO35_SOURCE_BOUNDARY_BT709,
        t.human_gamut_conditioning, t.gamut_fill, (int)t.fit_mode, t.fit_power);
    [branch]
    if (t.flare > 0.001f)
    {
        float y = dot(mapped, float3(0.2126f, 0.7152f, 0.0722f));
        if (y > 1e-6f)
        {
            mapped *= y / (y + t.flare * 0.005f);
        }
    }
    return mul(renodx::color::BT709_TO_AP1_MAT, mapped) * paper_white;
}

#endif
