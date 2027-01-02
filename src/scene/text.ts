// `<Sg.Text font={…} text="…" align="center" aa="none" Color={…}>`
//
// Text rendering follows Aardvark.Rendering.Text's conventions:
//
//   - Coordinate frame: `y = 0` is the baseline of the first row,
//     `+x` right, `+y` up. Font-size is 1 unit per em (so a single em
//     spans 1 world unit; scale via `Trafo` for other sizes).
//
//   - Geometry is always centred on `x = 0` regardless of `align`.
//     Alignment is a translation absorbed into `ModelTrafo`:
//       left   → +totalAdvance/2 (x = 0 ends up at the left edge)
//       center → 0                (x = 0 in the middle of the run)
//       right  → -totalAdvance/2 (x = 0 ends up at the right edge)
//     This keeps the flip-pivot at `x = 0` unconditionally.
//
//   - Glyphs are tessellated once per code-point per Font (via the
//     shared `GlyphCache`). Each unique glyph in a run becomes ONE
//     draw call; each occurrence becomes one INSTANCE of that draw.
//     The instance buffer carries `(centerX, baseY)` — where this
//     occurrence's glyph-centre sits in text-frame.
//
//   - The vertex shader detects a back-facing view by projecting two
//     text-local probes (`±x` on the baseline) and comparing their
//     screen-x. When the text is viewed from behind, both per-instance
//     `offsetX` and per-vertex `localX` are negated. Because both
//     frames are centred around 0, the double mirror is symmetric and
//     the text reads correctly from either side without any CPU
//     bookkeeping.
//
// `aa` controls the anti-aliasing pipeline:
//   "none"             — current behaviour, hard pixel edges.
//   "alpha-blending"   — outline-ribbon expansion + analytic alpha (TODO).
//   "sample-shading"   — per-sample fragment frequency on a 4×-MSAA
//                        target (requires the parent `RenderControl`
//                        to opt into MSAA, TODO).

import { AVal, HashMap, type aval } from "@aardworx/wombat.adaptive";
import { V2d, V2f, V3d, V4f, Trafo3d } from "@aardworx/wombat.base";
import {
  Font, GlyphCache, GLYPH_FLOATS_PER_VERTEX, layoutText,
} from "@aardworx/wombat.base/font";
import {
  IBuffer, type BufferView, type DrawCall, type BlendState,
  ElementType,
} from "@aardworx/wombat.rendering/core";
import type { Effect } from "@aardworx/wombat.shader";
import { effect, vertex, fragment } from "@aardworx/wombat.shader";
// (`effect` is shadowed by a local inside `textNode`.)
const effectOf = effect;
import { uniform } from "@aardworx/wombat.shader/uniforms";
import { abs, clamp, dFdx, dFdy, discard, max, sqrt, step } from "@aardworx/wombat.shader/types";

// Custom uniforms used by the path-text effects. The viewport's size in
// pixels (the AA ramp's width) is the standard `ViewportSize`: derived
// from the traversal state the text or path is drawn in, so an offscreen
// scene gets its own, not a render control's. Augmenting
// `UniformScope` so `uniform.PathColor` etc. type-check inside the
// inline-marker bodies; the inline plugin lowers each access to a
// `ReadInput("Uniform", ...)` and the runtime matches by name.
declare module "@aardworx/wombat.shader/uniforms" {
  interface UniformScope {
    readonly PathColor: V4f;
    readonly AaWidthPx: number;
    /** `Sg.Text`'s background plate. */
    readonly PlateColor: V4f;
    /** `Sg.Text` facing the camera: one em in framebuffer pixels, or
     *  0 for a size in world units (`billboard` without `pixelSize`). */
    readonly TextPixelSize: number;
  }
}

import type { VNode } from "../vnode.js";
import { Sg, depthByProjection } from "./constructors.js";
import type { SgNode } from "./sg.js";
import type { SgScopeProps, SgNamespace } from "./constructors.js";
import { buildSdfTextScene, perGlyphs } from "./text-sdf.js";
import type { f32 } from "@aardworx/wombat.shader/types";
void (null as unknown as f32);

// Module augmentation so callers can write `<Sg.Text .../>` and the
// TypeScript types know about it. The runtime attachment lives in
// `scene/index.ts` to avoid the constructors.ts ↔ text.ts cycle.
declare module "./constructors.js" {
  interface SgNamespace {
    Text: (props: SgTextProps & SgScopeProps) => VNode;
  }
}

// ─────────────────────────────────────────────────────────────────
// Per-Font cache memo
// ─────────────────────────────────────────────────────────────────

const cacheByFont = new WeakMap<Font, GlyphCache>();
function cacheFor(font: Font): GlyphCache {
  let c = cacheByFont.get(font);
  if (!c) { c = new GlyphCache(font); cacheByFont.set(font, c); }
  return c;
}

// ─────────────────────────────────────────────────────────────────
// Loop-Blinn surface effect, with auto-flip + per-instance offset
// ─────────────────────────────────────────────────────────────────

let pathTextEffectAaNone: Effect | undefined;
let pathTextEffectAaAlphaBlending: Effect | undefined;
let pathTextEffectWireframe: Effect | undefined;

// Vertex shader: project the per-vertex local position + per-instance
// offset through MVP, with auto-flip when the text is viewed from
// behind. Returns the bare (no ribbon expansion) variant.
const vsBare = vertex((input: {
  a_localPos:   V2f;
  a_klmKind:    V4f;
  a_instOffset: V2f;
}) => {
  // Flip detection: project ±x baseline probes through MVP and
  // compare their screen-x. If +x lands LEFT of -x in screen space,
  // the text is viewed from behind → mirror around x=0.
  // NB: positions go through the DERIVED `ModelViewTrafo` (composed CPU-side
  // through the df32 chain), never `ViewTrafo.mul(ModelTrafo.mul(x))` — the
  // separate f32 multiply cancels two planet-scale translations per vertex
  // and the residual quantization makes labels visibly wobble as the camera
  // moves. ProjTrafo stays separate (small view-space numbers are safe).
  const pPlus  = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f( 1.0, 0.0, 0.0, 1.0)));
  const pMinus = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f(-1.0, 0.0, 0.0, 1.0)));
  const sx = (pPlus.x / pPlus.w) < (pMinus.x / pMinus.w) ? -1.0 : 1.0;
  const ofsX = input.a_instOffset.x * sx;
  const locX = input.a_localPos.x * sx;
  const text = new V4f(ofsX + locX, input.a_instOffset.y + input.a_localPos.y, 0.0, 1.0);
  const clip = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(text));
  return { gl_Position: clip, v_klmKind: input.a_klmKind };
});

// Same as `vsBare` but applies clip-space ribbon expansion for
// kind=3 verts. Inner verts (isOuter=0) push INWARD by AaWidthPx/2,
// outer verts push OUTWARD by AaWidthPx/2 — so the linear m=isOuter
// ramp (1→0 in the FS) makes α=0.5 land exactly on the polygon edge.
const vsRibbon = vertex((input: {
  a_localPos:   V2f;
  a_klmKind:    V4f;
  a_instOffset: V2f;
}) => {
  const pPlus  = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f( 1.0, 0.0, 0.0, 1.0)));
  const pMinus = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f(-1.0, 0.0, 0.0, 1.0)));
  const sx = (pPlus.x / pPlus.w) < (pMinus.x / pMinus.w) ? -1.0 : 1.0;
  const ofsX = input.a_instOffset.x * sx;
  const locX = input.a_localPos.x * sx;
  const text = new V4f(ofsX + locX, input.a_instOffset.y + input.a_localPos.y, 0.0, 1.0);
  let clip = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(text));
  if (input.a_klmKind.w > 2.5) {
    const outX  = input.a_klmKind.x * sx;
    const outY  = input.a_klmKind.y;
    const isOut = input.a_klmKind.z;
    const outClip = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f(outX, outY, 0.0, 0.0)));
    const outNdc = new V2f(outClip.x, outClip.y).div(max(clip.w, 1e-8));
    const outPx  = new V2f(outNdc.x * uniform.ViewportSize.x, outNdc.y * uniform.ViewportSize.y);
    const len    = max(outPx.length(), 1e-8);
    const stepPx = new V2f(outPx.x / len, outPx.y / len);
    const signedHalf = isOut - 0.5;
    const stepNdc = new V2f(
      stepPx.x / uniform.ViewportSize.x * 2.0 * uniform.AaWidthPx,
      stepPx.y / uniform.ViewportSize.y * 2.0 * uniform.AaWidthPx,
    );
    clip = new V4f(
      clip.x + stepNdc.x * clip.w * signedHalf,
      clip.y + stepNdc.y * clip.w * signedHalf,
      clip.z, clip.w,
    );
  }
  return { gl_Position: clip, v_klmKind: input.a_klmKind };
});


// What one text unit (one em) is in view space, along the screen's x and
// y, for text that faces the camera. `TextPixelSize > 0`: that many
// framebuffer pixels at the node's origin (project the origin and the
// point one view unit above it, as `Sg.Lines` does). Otherwise world
// units: the lengths of the model-view trafo's x and y axes.
// `c0` / `c1`: the origin and the point one view unit above it, projected.
// A pure function of its arguments (a helper that reads uniforms itself
// breaks the heap path's vertex stage), and one copy per module (the shader
// plugin lifts helper functions per module).
function textFacingScale(ax: V4f, ay: V4f, c0: V4f, c1: V4f, viewportY: f32, pixelSize: f32): V2f {
  const perUnit = abs(c1.y / max(c1.w, 1.0e-5) - c0.y / max(c0.w, 1.0e-5)) * viewportY * 0.5;
  const px: f32 = pixelSize / max(perUnit, 1.0e-20);
  const usePx = pixelSize > 0.0;
  const sx: f32 = usePx ? px : sqrt(ax.x * ax.x + ax.y * ax.y + ax.z * ax.z);
  const sy: f32 = usePx ? px : sqrt(ay.x * ay.x + ay.y * ay.y + ay.z * ay.z);
  return new V2f(sx, sy);
}

// ── Facing the camera (`billboard` / `pixelSize`) ────────────────────
// The text plane is the plane through the node's origin parallel to the
// view plane: a text-frame point (x, y) stands at
//   viewOrigin + (x * s.x, y * s.y, 0),   s = textFacingScale()
// in view space, with the origin from `ModelViewTrafo`. All of it is
// computed per vertex from the auto uniforms, so nothing is recomputed in
// JS when the camera moves. The text is never seen from behind, so there
// is no flip; alignment is in the instance offsets, not in the model trafo
// (which only gives the anchor).
const vsBareFacing = vertex((input: {
  a_localPos:   V2f;
  a_klmKind:    V4f;
  a_instOffset: V2f;
}) => {
  const o = uniform.ModelViewTrafo.mul(new V4f(0.0, 0.0, 0.0, 1.0));
  const s = textFacingScale(
    uniform.ModelViewTrafo.mul(new V4f(1.0, 0.0, 0.0, 0.0)),
    uniform.ModelViewTrafo.mul(new V4f(0.0, 1.0, 0.0, 0.0)),
    uniform.ProjTrafo.mul(o),
    uniform.ProjTrafo.mul(new V4f(o.x, o.y + 1.0, o.z, 1.0)),
    uniform.ViewportSize.y, uniform.TextPixelSize);
  const tx = (input.a_instOffset.x + input.a_localPos.x) * s.x;
  const ty = (input.a_instOffset.y + input.a_localPos.y) * s.y;
  const clip = uniform.ProjTrafo.mul(new V4f(o.x + tx, o.y + ty, o.z, 1.0));
  return { gl_Position: clip, v_klmKind: input.a_klmKind };
});

const vsRibbonFacing = vertex((input: {
  a_localPos:   V2f;
  a_klmKind:    V4f;
  a_instOffset: V2f;
}) => {
  const o = uniform.ModelViewTrafo.mul(new V4f(0.0, 0.0, 0.0, 1.0));
  const s = textFacingScale(
    uniform.ModelViewTrafo.mul(new V4f(1.0, 0.0, 0.0, 0.0)),
    uniform.ModelViewTrafo.mul(new V4f(0.0, 1.0, 0.0, 0.0)),
    uniform.ProjTrafo.mul(o),
    uniform.ProjTrafo.mul(new V4f(o.x, o.y + 1.0, o.z, 1.0)),
    uniform.ViewportSize.y, uniform.TextPixelSize);
  const tx = (input.a_instOffset.x + input.a_localPos.x) * s.x;
  const ty = (input.a_instOffset.y + input.a_localPos.y) * s.y;
  let clip = uniform.ProjTrafo.mul(new V4f(o.x + tx, o.y + ty, o.z, 1.0));
  if (input.a_klmKind.w > 2.5) {
    const isOut = input.a_klmKind.z;
    const outClip = uniform.ProjTrafo.mul(new V4f(input.a_klmKind.x * s.x, input.a_klmKind.y * s.y, 0.0, 0.0));
    const outNdc = new V2f(outClip.x, outClip.y).div(max(clip.w, 1e-8));
    const outPx  = new V2f(outNdc.x * uniform.ViewportSize.x, outNdc.y * uniform.ViewportSize.y);
    const len    = max(outPx.length(), 1e-8);
    const stepPx = new V2f(outPx.x / len, outPx.y / len);
    const signedHalf = isOut - 0.5;
    const stepNdc = new V2f(
      stepPx.x / uniform.ViewportSize.x * 2.0 * uniform.AaWidthPx,
      stepPx.y / uniform.ViewportSize.y * 2.0 * uniform.AaWidthPx,
    );
    clip = new V4f(
      clip.x + stepNdc.x * clip.w * signedHalf,
      clip.y + stepNdc.y * clip.w * signedHalf,
      clip.z, clip.w,
    );
  }
  return { gl_Position: clip, v_klmKind: input.a_klmKind };
});

// Loop-Blinn fill fragment shaders, shared with `Sg.Path` (path.ts): the
// implicit test (k² − l)·m / (k² + l² − 1)·m discards outside the curve.
export const pathFsAaNone = fragment((input: { v_klmKind: V4f }) => {
  if (input.v_klmKind.w > 1.7 && input.v_klmKind.w < 2.5) {
    if ((input.v_klmKind.x * input.v_klmKind.x + input.v_klmKind.y * input.v_klmKind.y - 1.0) * input.v_klmKind.z > 0.0) discard();
  } else if (input.v_klmKind.w > 0.7 && input.v_klmKind.w < 1.5) {
    if ((input.v_klmKind.x * input.v_klmKind.x - input.v_klmKind.y) * input.v_klmKind.z > 0.0) discard();
  }
  return { Colors: uniform.PathColor };
});

function buildPathTextEffectAaNone(): Effect {
  if (pathTextEffectAaNone) return pathTextEffectAaNone;
  // Loop-Blinn implicit test, m carries the inside/outside sign for
  // inward-bulging curves. kind=3 (line ribbons) collapse to zero-
  // area triangles when expansion is off — the FS won't run for them.
  pathTextEffectAaNone = effect(vsBare, pathFsAaNone);
  return pathTextEffectAaNone;
}

export const pathFsAaAlpha = fragment((input: { v_klmKind: V4f }) => {
  const k = input.v_klmKind.x;
  const l = input.v_klmKind.y;
  const m = input.v_klmKind.z;
  const kind = input.v_klmKind.w;
  const dkx = dFdx(k); const dky = dFdy(k);
  const dlx = dFdx(l); const dly = dFdy(l);
  const dmx = dFdx(m); const dmy = dFdy(m);
  const fBez = (k * k - l) * m;
  const fArc = (k * k + l * l - 1.0) * m;
  const dfBezX = (2.0 * k * dkx - dlx) * m + (k * k - l) * dmx;
  const dfBezY = (2.0 * k * dky - dly) * m + (k * k - l) * dmy;
  const dfArcX = (2.0 * k * dkx + 2.0 * l * dlx) * m + (k * k + l * l - 1.0) * dmx;
  const dfArcY = (2.0 * k * dky + 2.0 * l * dly) * m + (k * k + l * l - 1.0) * dmy;
  const mBez    = step(0.7, kind) - step(1.5, kind);
  const mArc    = step(1.7, kind) - step(2.5, kind);
  const mRibbon = step(2.5, kind) - step(3.5, kind);
  const mDist   = step(3.5, kind);   // kind=4: signed-distance halo
  // For kind=4 the linear distance field is klm.x directly, and
  // its screen-space gradient is fwidth(klm.x). Mixing that into
  // the bezier f so the same 0.5-f/w AA recipe gives the right
  // ramp without a separate code path.
  const f   = fBez * mBez + fArc * mArc + k * mDist + (-1.0) * (1.0 - mBez - mArc - mRibbon - mDist);
  const dfX = dfBezX * mBez + dfArcX * mArc + dkx * mDist;
  const dfY = dfBezY * mBez + dfArcY * mArc + dky * mDist;
  const w   = sqrt(dfX * dfX + dfY * dfY) + 1e-6;
  // 1-pixel ramp scaled by AaWidthPx, centred on the curve
  // (α=0.5 exactly on f=0).
  const curveAlpha = clamp(0.5 - f / (w * uniform.AaWidthPx), 0.0, 1.0);
  const ribbonAlpha = clamp(1.0 - m, 0.0, 1.0);
  const alpha = curveAlpha * (1.0 - mRibbon) + ribbonAlpha * mRibbon;
  if (alpha <= 0.0) discard();
  // Premultiplied-alpha output. iOS Safari WebGPU dropped curve
  // fragments with the non-premultiplied form; referencing alpha
  // in every channel keeps WebKit's optimiser honest and matches
  // the premultiplied blend factors (src=ONE, dst=ONE_MINUS_SRC_ALPHA).
  const aa_ = alpha * uniform.PathColor.w;
  return { Colors: new V4f(uniform.PathColor.x * aa_, uniform.PathColor.y * aa_, uniform.PathColor.z * aa_, aa_) };
});

/**
 * Analytic anti-aliasing via the screen-space gradient of the
 * Loop-Blinn implicit. For each fragment in a curve triangle:
 *
 *   f(k,l,m) = (k² − l) · m       (bezier2)
 *   f(k,l,m) = (k² + l² − 1) · m  (arc)
 *
 * The screen-space gradient `fwidth(f)` ≈ how much `f` changes
 * across one pixel. Signed distance in pixels ≈ `f / fwidth(f)`.
 * Alpha = `clamp(0.5 − sd, 0, 1)` gives a smooth 1px ramp at the
 * curve boundary (alpha=0.5 exactly on the curve, fully filled
 * one pixel inside, fully transparent one pixel outside).
 */
function buildPathTextEffectAaAlphaBlending(): Effect {
  if (pathTextEffectAaAlphaBlending) return pathTextEffectAaAlphaBlending;
  // Take screen-space derivatives of the BARE interpolated attributes
  // (k, l, m) using `dFdx`/`dFdy`. The explicit `Fine` variant
  // (`dpdxFine`) wasn't accepted by WebKit's WGSL→MSL backend (curves
  // came back alpha=0 on iOS Safari) — plain `dpdx` works there.
  //   bez2: f = (k²-l)·m
  //         ∂f = (2k·∂k - ∂l)·m + (k²-l)·∂m
  //   arc:  f = (k²+l²-1)·m
  //         ∂f = (2k·∂k + 2l·∂l)·m + (k²+l²-1)·∂m
  pathTextEffectAaAlphaBlending = effect(vsRibbon, pathFsAaAlpha);
  return pathTextEffectAaAlphaBlending;
}

/**
 * Wireframe debug effect: no discard, no blend, no AA math. Each
 * fragment is coloured by its triangle's `kind`:
 *   kind = 0 (interior)        → green
 *   kind = 1 (bezier2 / halo)  → red
 *   kind = 2 (arc)             → blue
 *   kind = 3 (line ribbon)     → yellow
 */
function buildPathTextEffectWireframe(facing = false): Effect {
  if (!facing && pathTextEffectWireframe) return pathTextEffectWireframe;
  const fs = fragment((input: { v_klmKind: V4f }) => {
    const k    = input.v_klmKind.w;
    const m0   = step(-0.5, k) - step(0.5, k);
    const m1   = step(0.5,  k) - step(1.5, k);
    const m2   = step(1.5,  k) - step(2.5, k);
    const m3   = step(2.5,  k);
    const r = 0.20 * m0 + 0.95 * m1 + 0.20 * m2 + 0.95 * m3;
    const g = 0.85 * m0 + 0.30 * m1 + 0.40 * m2 + 0.85 * m3;
    const b = 0.30 * m0 + 0.30 * m1 + 0.95 * m2 + 0.20 * m3;
    return { Colors: new V4f(r, g, b, 1.0) };
  });
  if (facing) return effect(vsRibbonFacing, fs);
  pathTextEffectWireframe = effect(vsRibbon, fs);
  return pathTextEffectWireframe;
}

// Standard alpha-over blending state for the analytic-AA mode.
// Cached at module level — every `<Sg.Text aa="alpha-blending"/>`
// reuses the same BlendState instance.
let alphaOverBlend: BlendState | undefined;
function alphaOverBlendState(): BlendState {
  if (alphaOverBlend) return alphaOverBlend;
  alphaOverBlend = {
    color: {
      operation: AVal.constant<GPUBlendOperation>("add"),
      // PREMULTIPLIED-alpha source: shader outputs RGB * alpha
      // already, so source factor is ONE (don't multiply by alpha
      // again).
      srcFactor: AVal.constant<GPUBlendFactor>("one"),
      dstFactor: AVal.constant<GPUBlendFactor>("one-minus-src-alpha"),
    },
    alpha: {
      operation: AVal.constant<GPUBlendOperation>("add"),
      srcFactor: AVal.constant<GPUBlendFactor>("one"),
      dstFactor: AVal.constant<GPUBlendFactor>("one-minus-src-alpha"),
    },
    writeMask: AVal.constant(0xf),
  };
  return alphaOverBlend;
}

// ─────────────────────────────────────────────────────────────────
// SgText component
// ─────────────────────────────────────────────────────────────────

export type TextAlign = "left" | "center" | "right";
export type TextAa = "none" | "alpha-blending" | "sample-shading";

export interface SgTextProps {
  /** Parsed font (e.g. via `Font.load(url)`). */
  font: Font;
  /** The text to render. Codepoint-based shaping (no GSUB). */
  text: string;
  /** Horizontal alignment relative to the local origin. Default:
   *  `"left"` (origin at the left edge of the first glyph). */
  align?: TextAlign;
  /** Anti-aliasing mode. Default: `"none"`. */
  aa?: TextAa;
  /** Apply opentype.js KERN-table pairs between consecutive glyphs.
   *  Default: `true`. */
  kerning?: boolean;
  /** Fill colour, vec4 (rgba). Default: opaque white. */
  Color?: V4f | aval<V4f>;
  /** Width of the AA ramp in framebuffer pixels (only consulted when
   *  `aa === "alpha-blending"`). Drives BOTH the curve-AA ramp width
   *  and the line-ribbon geometric expansion — the polygon edge sits
   *  at the centre, ramp 1→0 over `aaWidthPx` pixels. Default: 1.
   *  Bump to 5–10 to debug AA gradient direction / shape. */
  aaWidthPx?: number | aval<number>;
  /** Render every triangle as a wireframe outline (three lines per
   *  triangle). Debug aid only. Default: `false`. */
  wireframe?: boolean;
  /** `aa === "alpha-blending"` only: the SDF shader's debug colouring
   *  (the `DebugMode` uniform). Debug aid only. Default: `false`. */
  debugSdf?: boolean | aval<boolean>;
  /** A plate behind the text, of this colour: the run's advance wide and
   *  from the font's descender to its ascender high, plus `padding`.
   *  Drawn by the text itself, before its glyphs and in their frame, so
   *  a label is one node. Default: none. */
  background?: V4f | aval<V4f>;
  /** The plate's margin around the text in em, `[x, y]`. Default `[0.3, 0.1]`. */
  padding?: readonly [number, number];
  /** The text plane turns to face the camera around the node's origin
   *  (it stays parallel to the view plane, upright on screen); its size
   *  stays in world units, the model trafo's scale included. Computed in
   *  the vertex stage, so a moving camera costs nothing in JS. The model
   *  trafo gives the anchor: its rotation is ignored. An `aval` swaps the
   *  subtree when it changes. Default: `false`. */
  billboard?: boolean | aval<boolean>;
  /** One em is this many framebuffer pixels, wherever the node's origin
   *  stands (perspective or orthographic); implies facing the camera.
   *  The model trafo's scale is ignored. */
  pixelSize?: number | aval<number>;
}

const plateVs = vertex((input: { a_platePos: V2f }) => {
  const clip = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f(input.a_platePos.x, input.a_platePos.y, 0.0, 1.0)));
  return { gl_Position: clip };
});
const plateFs = fragment((_input: {}) => {
  return { Colors: uniform.PlateColor };
});
const plateVsFacing = vertex((input: { a_platePos: V2f }) => {
  const o = uniform.ModelViewTrafo.mul(new V4f(0.0, 0.0, 0.0, 1.0));
  const s = textFacingScale(
    uniform.ModelViewTrafo.mul(new V4f(1.0, 0.0, 0.0, 0.0)),
    uniform.ModelViewTrafo.mul(new V4f(0.0, 1.0, 0.0, 0.0)),
    uniform.ProjTrafo.mul(o),
    uniform.ProjTrafo.mul(new V4f(o.x, o.y + 1.0, o.z, 1.0)),
    uniform.ViewportSize.y, uniform.TextPixelSize);
  const clip = uniform.ProjTrafo.mul(new V4f(o.x + input.a_platePos.x * s.x, o.y + input.a_platePos.y * s.y, o.z, 1.0));
  return { gl_Position: clip };
});
let plateEffect: Effect | undefined;
let plateEffectFacing: Effect | undefined;
let pathTextEffectAaNoneFacing: Effect | undefined;
let pathTextEffectWireframeFacing: Effect | undefined;

const isBool = (v: unknown): v is boolean => typeof v === "boolean";
/** `pixelSize` as the `TextPixelSize` uniform: 0 is "world units". */
const pixelSizeAVal = (pixelSize: number | aval<number> | undefined): aval<number> =>
  pixelSize === undefined ? AVal.constant(0) : typeof pixelSize === "number" ? AVal.constant(pixelSize) : pixelSize;

/** Build a self-contained `<Sg.Text/>` JSX element. */
export function SgText(
  props: SgTextProps & SgScopeProps,
): SgNode {
  if (props.billboard !== undefined && !isBool(props.billboard)) {
    // The effect differs: an adaptive `billboard` swaps the subtree.
    const { billboard, ...fixed } = props;
    return Sg.adaptive(billboard.map((b) => SgText({ ...fixed, billboard: b })));
  }
  const { background, padding, ...rest } = props;
  if (background === undefined) return textNode(rest as SgTextProps & SgScopeProps);
  // The plate and the glyphs share the depth state (the text sets its own
  // inside its tree) and stand in one ordered group under the caller's
  // scope: the plate first.
  const { font, text, align = "left", aa, kerning = true, Color, aaWidthPx, wireframe, debugSdf, billboard, pixelSize, ...scope } = rest;
  const facing = billboard === true || pixelSize !== undefined;
  const { DepthTest, DepthMask, ...outer } = scope as SgScopeProps;
  // Facing the camera, the plate and the glyphs are at exactly one depth:
  // the glyphs, drawn second, need a test that lets equal pass (the SDF
  // path has it already; the plain path would lose every fragment).
  const glyphTest = DepthTest ?? (facing && aa !== "alpha-blending" ? depthByProjection("less-equal") : undefined);
  const depth = {
    ...(glyphTest !== undefined ? { DepthTest: glyphTest } : {}),
    ...(DepthMask !== undefined ? { DepthMask } : {}),
  };
  const glyphs = textNode({
    font, text, align, kerning,
    ...(aa !== undefined ? { aa } : {}), ...(Color !== undefined ? { Color } : {}),
    ...(aaWidthPx !== undefined ? { aaWidthPx } : {}), ...(wireframe !== undefined ? { wireframe } : {}),
    ...(debugSdf !== undefined ? { debugSdf } : {}),
    ...(billboard !== undefined ? { billboard } : {}), ...(pixelSize !== undefined ? { pixelSize } : {}),
    ...depth,
  } as SgTextProps & SgScopeProps);
  const em = 1 / (font.unitsPerEm || 1);
  const advance = layoutText(font, text, { kerning }).advance * em;
  const [padX, padY] = padding ?? [0.3, 0.1];
  // The glyphs are centred on x = 0 and moved by half the advance for
  // `left` and `right`; the plate goes with them.
  const cx = align === "left" ? advance * 0.5 : align === "right" ? -advance * 0.5 : 0;
  const x0 = cx - advance * 0.5 - padX, x1 = cx + advance * 0.5 + padX;
  const y0 = font.descender * em - padY, y1 = font.ascender * em + padY;
  const positions = new Float32Array([x0, y0, x1, y0, x1, y1, x0, y0, x1, y1, x0, y1]);
  const leaf = Sg.leaf({
    vertexAttributes: HashMap.empty<string, BufferView>()
      .add("a_platePos", { buffer: AVal.constant(IBuffer.fromHost(positions)), elementType: ElementType.V2f }),
    drawCall: AVal.constant<DrawCall>({ kind: "non-indexed", vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }),
  });
  const plateColor = background instanceof V4f ? AVal.constant(background) : background;
  const plate = Sg({
    Shader: facing ? (plateEffectFacing ??= effect(plateVsFacing, plateFs)) : (plateEffect ??= effect(plateVs, plateFs)),
    Uniform: facing ? { PlateColor: plateColor, TextPixelSize: pixelSizeAVal(pixelSize) } : { PlateColor: plateColor },
    CullMode: "none",
    BlendMode: alphaOverBlendState(),
    DepthTest: DepthTest ?? depthByProjection("less-equal"),
    DepthMask: DepthMask ?? true,
    children: [leaf],
  } as never);
  return Sg({ ...(outer as object), children: [plate, glyphs] } as never);
}

/** The atlas all leaves of all texts share: the glyphs' vertices, and their
 *  indices or, for wireframe, the edges of their triangles. */
const tablesWith = (indicesOf: (cache: GlyphCache) => Uint32Array) => perGlyphs((cache) => {
  const interleaved = cache.vertexBuffer();
  const totalVerts = interleaved.length / GLYPH_FLOATS_PER_VERTEX;
  const positions = new Float32Array(totalVerts * 2);
  const klmKinds  = new Float32Array(totalVerts * 4);
  const STRIDE = GLYPH_FLOATS_PER_VERTEX;
  for (let i = 0; i < totalVerts; i++) {
    positions[i * 2 + 0] = interleaved[i * STRIDE + 0]!;
    positions[i * 2 + 1] = interleaved[i * STRIDE + 1]!;
    klmKinds[i * 4 + 0]  = interleaved[i * STRIDE + 2]!;
    klmKinds[i * 4 + 1]  = interleaved[i * STRIDE + 3]!;
    klmKinds[i * 4 + 2]  = interleaved[i * STRIDE + 4]!;
    klmKinds[i * 4 + 3]  = interleaved[i * STRIDE + 5]!;
  }
  const indices: BufferView = { buffer: AVal.constant(IBuffer.fromHost(indicesOf(cache))), elementType: ElementType.U32 };
  return {
    vertexAttributes: HashMap.empty<string, BufferView>()
      .add("a_localPos", { buffer: AVal.constant(IBuffer.fromHost(positions)), elementType: ElementType.V2f })
      .add("a_klmKind",  { buffer: AVal.constant(IBuffer.fromHost(klmKinds)), elementType: ElementType.V4f }),
    indices,
  };
});
const pathTables = tablesWith((cache) => cache.indexBuffer());
// For wireframe, expand each triangle (3 indices) into 3 line
// segments (6 indices: a,b, b,c, c,a). Per-glyph drawcall ranges
// map firstIndex/indexCount × 2 to address the line-list buffer.
const wireTables = tablesWith((cache) => {
  const indices = cache.indexBuffer();
  const wireIndices = new Uint32Array(indices.length * 2);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]!, b = indices[t + 1]!, c = indices[t + 2]!;
    const w = t * 2;
    wireIndices[w + 0] = a; wireIndices[w + 1] = b;
    wireIndices[w + 2] = b; wireIndices[w + 3] = c;
    wireIndices[w + 4] = c; wireIndices[w + 5] = a;
  }
  return wireIndices;
});

function textNode(
  props: SgTextProps & SgScopeProps,
): SgNode {
  const {
    font, text, align = "left", aa = "none", kerning = true, Color,
    aaWidthPx, wireframe = false, debugSdf = false, billboard, pixelSize,
    ...scope
  } = props;
  const facing = billboard === true || pixelSize !== undefined;
  const facingSize = facing ? pixelSizeAVal(pixelSize) : undefined;

  const cache = cacheFor(font);
  // Triangle-SDF alpha-blending path: per-pixel barycentric inside-
  // test against the cached triangulation, evaluating klm + kind
  // directly. Reuses the existing curve implicit; no segment Newton.
  if (aa === "alpha-blending" && !wireframe) {
    const colorAvalSdf: aval<V4f> = Color === undefined
      ? AVal.constant(new V4f(1, 1, 1, 1))
      : (Color instanceof V4f ? AVal.constant(Color) : Color);
    const aaWidthAvalSdf: aval<number> = aaWidthPx === undefined
      ? AVal.constant(1)
      : (typeof aaWidthPx === "number"
          ? AVal.constant(aaWidthPx)
          : aaWidthPx);
    return buildSdfTextScene({
      font, text, align, kerning,
      cache, color: colorAvalSdf, aaWidth: aaWidthAvalSdf,
      debug: typeof debugSdf === "boolean" ? AVal.constant(debugSdf ? 1 : 0) : debugSdf.map((b) => (b ? 1 : 0)),
      ...(facingSize !== undefined ? { facingSize } : {}),
      scope: scope as SgScopeProps,
    });
  }
  const layout = layoutText(font, text, { kerning });
  // GlyphCache stores em-scaled geometry (1 em = 1 world unit), so
  // layout positions (font units) need the same conversion before
  // they're used as per-instance offsets.
  const emScale = 1 / (font.unitsPerEm || 1);

  // Build, per unique glyph, an instance buffer of (centerX, baseY)
  // for every occurrence in the run. Geometry stays centred around
  // x = 0; alignment is a ModelTrafo translation applied below.
  const totalAdvance = layout.advance * emScale;
  // Alignment: shift the centred-around-0 geometry by half-advance
  // so the local origin (x = 0) lands at the requested anchor.
  const alignDx
    = align === "left"  ? +totalAdvance * 0.5
    : align === "right" ? -totalAdvance * 0.5
    : 0;
  // Facing the camera, the shift is in the offsets: as a model trafo it
  // would move the anchor along the node's own x axis, not the screen's.
  const offsetDx = facing ? alignDx : 0;
  const groups = new Map<number, { record: ReturnType<GlyphCache["get"]>; offsets: number[] }>();
  for (const g of layout.glyphs) {
    const record = cache.get(g.codepoint);
    if (record.empty) continue; // whitespace contributes nothing visible
    const centerX = g.x * emScale + record.advance * 0.5 - totalAdvance * 0.5 + offsetDx;
    let entry = groups.get(g.codepoint);
    if (!entry) { entry = { record, offsets: [] }; groups.set(g.codepoint, entry); }
    entry.offsets.push(centerX);
    entry.offsets.push(g.y * emScale);
  }

  const tables = (wireframe ? wireTables : pathTables)(cache);

  // One `<Sg.Leaf>` per unique glyph in the run; all share the
  // atlas vbo / ibo and differ only in the per-instance offsets and
  // the draw range.
  const colorAval: aval<V4f> = Color === undefined
    ? AVal.constant(new V4f(1, 1, 1, 1))
    : (Color instanceof V4f ? AVal.constant(Color) : Color);

  const leafChildren: SgNode[] = [];
  for (const [, { record, offsets }] of groups) {
    if (record.empty) continue;
    const instCount = offsets.length / 2;
    const instArr = new Float32Array(offsets);
    const instBuf = IBuffer.fromHost(instArr);
    const instAttrs = HashMap.empty<string, BufferView>()
      .add("a_instOffset", { buffer: AVal.constant(instBuf), elementType: ElementType.V2f });
    const draw: DrawCall = {
      kind: "indexed",
      indexCount:    wireframe ? record.indexCount * 2 : record.indexCount,
      instanceCount: instCount,
      firstIndex:    wireframe ? record.firstIndex * 2 : record.firstIndex,
      baseVertex:    record.baseVertex,
      firstInstance: 0,
    };
    leafChildren.push(
      (Sg.leaf({
        vertexAttributes: tables.vertexAttributes,
        instanceAttributes: instAttrs,
        indices: tables.indices,
        drawCall: AVal.constant<DrawCall>(draw),
      })),
    );
  }

  const alignTrafo = alignDx === 0 || facing
    ? undefined
    : Trafo3d.translation(new V3d(alignDx, 0, 0));

  // (`aa === "alpha-blending"` without wireframe took the SDF path above.)
  const effect
    = facing
      ? (wireframe ? (pathTextEffectWireframeFacing ??= buildPathTextEffectWireframe(true))
                   : (pathTextEffectAaNoneFacing ??= effectOf(vsBareFacing, pathFsAaNone)))
    : wireframe                 ? buildPathTextEffectWireframe()
    : aa === "alpha-blending"   ? buildPathTextEffectAaAlphaBlending()
    : /* sample-shading uses the same shader as none; the AA work
         happens via per-sample frequency at pipeline-state level. */
      buildPathTextEffectAaNone();

  // Compose under one Sg scope: shader, color uniform, default
  // CullMode none (path triangles are math-CCW = framebuffer-CW),
  // alpha-blend BlendMode for the alpha-blending AA mode, user
  // scope props on top.
  const aaWidthAval: aval<number> = aaWidthPx === undefined
    ? AVal.constant(1)
    : (typeof aaWidthPx === "number"
        ? AVal.constant(aaWidthPx)
        : aaWidthPx);

  const tree = Sg({
    Shader: effect,
    Uniform: {
      PathColor:     colorAval,
      AaWidthPx: aaWidthAval,
      ...(facingSize !== undefined ? { TextPixelSize: facingSize } : {}),
    },
    CullMode: "none",
    // alpha-blending: depth-test=less-equal so curve triangles drawn
    // after flat triangles at the same z don't get rejected; depth
    // write stays on so opaque paths still occlude geometry behind.
    // alpha-blending: depth-test=less-equal lets curve and flat
    // triangles inside a single glyph (and adjacent glyphs at the
    // same z) compose without z-fighting; depth-write stays ON so
    // text properly occludes geometry behind it. Fully-transparent
    // fragments (α=0) are discarded in the FS so they don't write
    // depth either — that prevents a curve triangle's wedge-outside-
    // curve area (α=0 by construction) from "hole-punching" through
    // an overlapping neighbour glyph.
    ...(wireframe ? {
      Mode: "line-list" as const,
    } : aa === "alpha-blending" ? {
      BlendMode: alphaOverBlendState(),
      // reversed-Z aware (see text-sdf.ts): hardcoded less-equal inverts
      // the test under a reversed projection and text disappears.
      DepthTest: depthByProjection("less-equal"),
    } : {}),
    ...(alignTrafo !== undefined ? { Trafo: alignTrafo } : {}),
    children: leafChildren,
  } as never);

  // Wrap the whole thing in the user-supplied scope (Trafo, OnDoubleTap,
  // PixelSnapRadius, …) so the alignment Trafo composes inside it.
  return scope === undefined
    ? tree
    : Sg({ ...(scope as object), children: [tree] } as never);
}
