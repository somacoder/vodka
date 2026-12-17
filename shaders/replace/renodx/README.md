# RenoDX shader library (vendored)

These files come from [RenoDX](https://github.com/clshortfuse/renodx) by Carlos Lopez Jr.
(clshortfuse), MIT licensed. See `LICENSE` in this folder. The composite replacements use them
for the PsychoV35 HDR tone mapper (`../hdr_tonemap.hlsli`), following sov87's
[hdr-larp](https://github.com/sov87/hdr-larp).

Source: `src/shaders/` at RenoDX commit `bfdb52d3c75a943690ab8eb9e6716bc2ed509492`
(2026-11-11). Only the files the tone mapper needs are copied:

| Here | RenoDX |
| --- | --- |
| `math.hlsli` | `math.hlsl` |
| `math/constants.hlsli`, `cross.hlsli`, `select.hlsli`, `sign.hlsli` | `math/*.hlsl` |
| `color/rgb.hlsli`, `gamut.hlsli`, `macleod_boynton.hlsli` | `color/*.hlsl` |
| `tonemap/psychov/test35.hlsli` | `tonemap/psychov/test35.hlsl` |

## Changes from upstream

- Files end in `.hlsli`, and their `#include` lines say so. `apps/larp/build.rs` rebuilds a
  replacement when any `*.hlsli` or `*.h` under `shaders/` is newer than its output, so an edit
  here only reaches the composite programs under that name.
- `math/select.hlsli` and `math/sign.hlsli`: the `half` overloads are inside
  `#if __HLSL_ENABLE_16_BIT`. VODKA compiles replacements without `-enable-16bit-types`, and DXC
  rejects those overloads then (the `half` `CopySign` uses `uint16_t`, for one).
- `tonemap/psychov/test35.hlsli`: beefsugar's shadow toe fix from hdr-larp commit `07f0f77`
  (GPL-3.0-or-later), marked with a `VODKA:` comment. Apart from the include path, the file now
  matches hdr-larp's `src/hdr_shaders/test35.hlsl`.

To update, copy the same files from a newer RenoDX, rename them to `.hlsli`, fix the includes, and
apply the two changes above again. With the setting off, the 12 composites and the PQ pass
(`76cf21306691cd0c`) should still match the game's translated programs, so replay them
against those before shipping the update.

## Credits

- Carlos Lopez Jr. (clshortfuse) and RenoDX contributors: the library and PsychoV tone mapping.
- sov87 (hdr-larp), with beefsugar, wallbangz and lightsrout: the PsychoV35 setup for this game,
  the shadow toe fix and the preset values VODKA's settings start from.
