// Per-pixel SDF text rendering for `aa = "alpha-blending"`.
//
// Geometry comes from `GlyphCache` and consists of two layers:
//
//   1. BODY (kind = 0 flat / kind = 1,2 Loop-Blinn curves) — fills
//      the glyph interior. Body triangles draw with α = 1 (kind = 0)
//      or with the standard k²-l / k²+l²-1 implicit-curve discard
//      (kinds 1, 2). No SDF work; no overdraw beyond the contour.
//
//   2. BAND (kind = 4) — a triangulated annulus around every contour
//      at ±halo_em, built CPU-side via Clipper2 polygon offsetting
//      (see `band-builder.ts`). Band fragments compute pixel-space
//      distance to the nearest curve in the glyph's full SSBO range,
//      ramp α from 1 down to 0 across `AaWidthPx` pixels of distance,
//      and discard when α reaches 0.
//
// Distance computation per band fragment:
//   - Iterate the glyph's SSBO range [triFirst, triFirst+triCount)
//     once. Each entry stores three control points (a, b, c) plus
//     a kind flag in the 4th vec4's .w slot:
//       * kind = 5 (line sentinel: p1 == p0): closed-form
//         point-segment distance from the projected line p0..p2.
//       * kind = 1, 2 (real bezier2 / arc): rational Newton on the
//         pixel-space projected quadratic — 5 seeds × 8 iterations
//         + endpoint check.
//       * kind = 0 (body flat tri): iteration is currently NOT
//         skipped, but the FS guards against NaNs from these
//         degenerate-quadratic Newton paths via clamps.
//   - The min over all SSBO entries is the fragment-to-contour
//     distance. Cost per band fragment is O(triCount × 5 seeds × 8
//     iters) for curves; lines are constant time. Mobile-GPU heavy
//     on glyphs with many curves; per-tri SSBO range clipping is on
//     the followup list (see `~/claude/wombat-todo.md`).
//
// Per-glyph indexed instanced draw: the SDF index buffer slice
// covers band + body tris; instance attribute supplies (cx, by) per
// glyph occurrence in the laid-out string.
//
// Fragment dispatch by interpolated kind:
//   kind = 0     → α = 1, body interior
//   kind = 1, 2  → Loop-Blinn klm discard, then α = 1
//   kind = 3     → ribbon (NOT included in the SDF index buffer)
//   kind = 4     → band: SDF distance + AA ramp
//   kind = 5     → not rendered as geometry (line-sentinel SSBO
//                  entry only; vertex tri is degenerate / zero area)

import { AVal, HashMap, type aval } from "@aardworx/wombat.adaptive";
import { V2f, V3d, V3f, V4f, Trafo3d } from "@aardworx/wombat.base";
import {
  type Font, GlyphCache, layoutText, GLYPH_FLOATS_PER_VERTEX,
} from "@aardworx/wombat.base/font";
import {
  IBuffer, type BufferView, type DrawCall, type BlendState,
  ElementType,
} from "@aardworx/wombat.rendering/core";
import type { Effect } from "@aardworx/wombat.shader";
import { effect, vertex, fragment } from "@aardworx/wombat.shader";
import { uniform } from "@aardworx/wombat.shader/uniforms";
import { abs, clamp, discard, fract, max, min, sqrt } from "@aardworx/wombat.shader/types";
import type { f32, u32, Storage } from "@aardworx/wombat.shader/types";

import type { VNode } from "../vnode.js";
import { Sg, depthByProjection } from "./constructors.js";
import type { SgNode } from "./sg.js";
import type { SgScopeProps } from "./constructors.js";

// `DebugMode` lives only in this file; PathColor/Viewport/AaWidthPx
// are augmented in text.ts and shared.
declare module "@aardworx/wombat.shader/uniforms" {
  interface UniformScope {
    readonly DebugMode: number;
  }
}

// Storage buffer of (a.xy, klm0.xy), (b.xy, klm1.xy)…—one quad-of-V4f
// per candidate curve, indexed by the candidate's tri-id from v_cands.
declare const tris: Storage<V4f[], "read">;

// Per-band-triangle candidate CSR. `bandCandOffsets[triId]` ..
// `bandCandOffsets[triId+1]` is the slice of `bandCandIndices` holding
// this band triangle's candidate curve-triangle SSBO indices. Replaces
// the old per-vertex cand slots; the band FS loops the actual range.
declare const bandCandOffsets: Storage<u32[], "read">;
declare const bandCandIndices: Storage<u32[], "read">;

// SSBO entry layout per candidate:
//   tris[base + 0] = (a.xy, klm0.xy)
//   tris[base + 1] = (b.xy, klm1.xy)   ← b == a marks line sentinel
//   tris[base + 2] = (c.xy, klm2.xy)
//   tris[base + 3] = (klm0.z, klm1.z, klm2.z, kind)
//
// Returns the squared pixel distance from `(fragPxX, fragPxY)` to
// the closest point on this candidate's curve (or 1e20 if `candF`
// is sentinel `-1`). Linear segments are handled by point-on-segment
// projection; quadratic Béziers by 5-seed Newton iteration on the
// projected curve.
function processCand(
  candF: f32,
  sx: f32, fragPxX: f32, fragPxY: f32,
  vInstX: f32, vInstY: f32,
): f32 {
  if (candF < 0.0) return 1.0e20;
  const idx = (candF + 0.5) as u32;
  const ZERO_U: u32 = 0 as u32;
  const ONE_U:  u32 = 1 as u32;
  const TWO_U:  u32 = 2 as u32;
  const FOUR_U: u32 = 4 as u32;
  const SEEDS_U: u32 = 5 as u32;
  const ITER_U:  u32 = 8 as u32;
  const base = idx * FOUR_U;
  const a: V4f = tris[base] as V4f;
  const b: V4f = tris[base + ONE_U] as V4f;
  const c: V4f = tris[base + TWO_U] as V4f;
  const cT0 = new V4f((vInstX + a.x) * sx, vInstY + a.y, 0.0, 1.0);
  const cT2 = new V4f((vInstX + c.x) * sx, vInstY + c.y, 0.0, 1.0);
  // NB: positions go through the DERIVED `ModelViewTrafo` (composed CPU-side
  // through the df32 chain), never `ViewTrafo.mul(ModelTrafo.mul(x))` — the
  // separate f32 multiply cancels two planet-scale translations per vertex
  // and the residual quantization makes labels visibly wobble as the camera
  // moves. ProjTrafo stays separate (small view-space numbers are safe).
  const cC0 = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(cT0));
  const cC2 = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(cT2));
  const e0px = (cC0.x / cC0.w + 1.0) * 0.5 * uniform.ViewportSize.x;
  const e0py = (cC0.y / cC0.w + 1.0) * 0.5 * uniform.ViewportSize.y;
  const e2px = (cC2.x / cC2.w + 1.0) * 0.5 * uniform.ViewportSize.x;
  const e2py = (cC2.y / cC2.w + 1.0) * 0.5 * uniform.ViewportSize.y;
  let bestPx2: f32 = 1.0e20;
  const isLine = (a.x == b.x) && (a.y == b.y);
  if (isLine) {
    const sxL = e2px - e0px;
    const syL = e2py - e0py;
    const ll = sxL * sxL + syL * syL;
    const dx0 = fragPxX - e0px;
    const dy0 = fragPxY - e0py;
    const tL = clamp((dx0 * sxL + dy0 * syL) / max(ll, 1.0e-9), 0.0, 1.0);
    const cx = e0px + tL * sxL - fragPxX;
    const cy = e0py + tL * syL - fragPxY;
    bestPx2 = cx * cx + cy * cy;
  } else {
    const cT1 = new V4f((vInstX + b.x) * sx, vInstY + b.y, 0.0, 1.0);
    const cC1 = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(cT1));
    for (let s: u32 = ZERO_U; s < SEEDS_U; s = s + ONE_U) {
      // u32 → f32 cast for the seed multiplier.
      const sNum: number = s as number;
      const sf: f32 = sNum as f32;
      let t: f32 = sf * 0.25;
      for (let n: u32 = ZERO_U; n < ITER_U; n = n + ONE_U) {
        const oneT = 1.0 - t;
        const aw = oneT * oneT;
        const bw = 2.0 * oneT * t;
        const cw = t * t;
        const daw = -2.0 * oneT;
        const dbw = 2.0 - 4.0 * t;
        const dcw = 2.0 * t;
        const Nx = aw * cC0.x + bw * cC1.x + cw * cC2.x;
        const Ny = aw * cC0.y + bw * cC1.y + cw * cC2.y;
        const Wv = aw * cC0.w + bw * cC1.w + cw * cC2.w;
        const dNx = daw * cC0.x + dbw * cC1.x + dcw * cC2.x;
        const dNy = daw * cC0.y + dbw * cC1.y + dcw * cC2.y;
        const dWv = daw * cC0.w + dbw * cC1.w + dcw * cC2.w;
        const invW = 1.0 / max(Wv, 1.0e-9);
        const Px = (Nx * invW + 1.0) * 0.5 * uniform.ViewportSize.x;
        const Py = (Ny * invW + 1.0) * 0.5 * uniform.ViewportSize.y;
        const dBx = (dNx * Wv - Nx * dWv) * invW * invW;
        const dBy = (dNy * Wv - Ny * dWv) * invW * invW;
        const dPx = dBx * 0.5 * uniform.ViewportSize.x;
        const dPy = dBy * 0.5 * uniform.ViewportSize.y;
        const rdx = Px - fragPxX;
        const rdy = Py - fragPxY;
        const Fv = rdx * dPx + rdy * dPy;
        const Fp = dPx * dPx + dPy * dPy;
        const dt = Fv / max(Fp, 1.0e-9);
        t = clamp(t - dt, 0.0, 1.0);
      }
      const oneTf = 1.0 - t;
      const awf = oneTf * oneTf;
      const bwf = 2.0 * oneTf * t;
      const cwf = t * t;
      const Nxf = awf * cC0.x + bwf * cC1.x + cwf * cC2.x;
      const Nyf = awf * cC0.y + bwf * cC1.y + cwf * cC2.y;
      const Wvf = awf * cC0.w + bwf * cC1.w + cwf * cC2.w;
      const invWf = 1.0 / max(Wvf, 1.0e-9);
      const Pxf = (Nxf * invWf + 1.0) * 0.5 * uniform.ViewportSize.x;
      const Pyf = (Nyf * invWf + 1.0) * 0.5 * uniform.ViewportSize.y;
      const rdxf = Pxf - fragPxX;
      const rdyf = Pyf - fragPxY;
      bestPx2 = min(bestPx2, rdxf * rdxf + rdyf * rdyf);
    }
    const e0dx = e0px - fragPxX;
    const e0dy = e0py - fragPxY;
    const e2dx = e2px - fragPxX;
    const e2dy = e2py - fragPxY;
    bestPx2 = min(bestPx2, e0dx * e0dx + e0dy * e0dy);
    bestPx2 = min(bestPx2, e2dx * e2dx + e2dy * e2dy);
  }
  return bestPx2;
}

// Original string-template fragment kept here for reference; the
// inline-marker effect below replaces it. Unused but readable.

let sdfTextEffectMemo: Effect | undefined;
function buildSdfTextEffect(): Effect {
  if (sdfTextEffectMemo) return sdfTextEffectMemo;

  const vsMain = vertex((input: {
    a_pos:        V2f;
    a_klmKind:    V4f;
    a_lensCands:  V3f;
    a_instOffset: V2f;
  }) => {
    const pPlus  = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f( 1.0, 0.0, 0.0, 1.0)));
    const pMinus = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(new V4f(-1.0, 0.0, 0.0, 1.0)));
    const sx = (pPlus.x / pPlus.w) < (pMinus.x / pMinus.w) ? -1.0 : 1.0;
    const wx = (input.a_instOffset.x + input.a_pos.x) * sx;
    const wy = input.a_instOffset.y + input.a_pos.y;
    const text = new V4f(wx, wy, 0.0, 1.0);
    const clip = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(text));
    return {
      gl_Position: clip,
      v_kind:      input.a_klmKind.w,
      v_klm:       new V3f(input.a_klmKind.x, input.a_klmKind.y, input.a_klmKind.z),
      v_lensCands: input.a_lensCands,
      v_inst:      input.a_instOffset,
      v_sx:        sx,
      v_pos:       input.a_pos,
    };
  });

  const fsMain = fragment((input: {
    v_kind:      f32;
    v_klm:       V3f;
    v_lensCands: V3f;
    v_inst:      V2f;
    v_sx:        f32;
    v_pos:       V2f;
  }) => {
    // Dispatch by kind:
    //   0      → body flat fill (alpha = 1).
    //   1      → bezier2 lens. Loop-Blinn implicit (k*k - l) * m
    //            decides solid (<= 0) vs discard (> 0) in the lens.
    //   2      → arc lens, same recipe with (k*k + l*l - 1) * m.
    //   3      → ribbon (NOT in the SDF index buffer).
    //   4      → band quad (run Newton on up to 6 candidate curves,
    //            take min pixel distance, ramp 1 → 0 across AaWidthPx).
    const sx = input.v_sx;
    const useDebug = uniform.DebugMode > 0.5;
    let alpha: f32 = 1.0;
    let lensOutside: f32 = 0.0;
    if (input.v_kind > 0.5 && input.v_kind < 2.5) {
      const k = input.v_klm.x;
      const l = input.v_klm.y;
      const m = input.v_klm.z;
      const isArc = input.v_kind > 1.5;
      const f = isArc ? (k * k + l * l - 1.0) * m : (k * k - l) * m;
      if (f > 0.0) lensOutside = 1.0;
    }
    const isLens = input.v_kind > 0.5 && input.v_kind < 2.5;
    const isBand = input.v_kind > 3.5 && input.v_kind < 4.5;
    const isFill = input.v_kind > 4.5;
    if (isBand || isFill || isLens) {
      // Symmetric AA ramp centred on the outline:
      //   α = clamp(0.5 + sign·distPx/aaW, 0, 1)
      // sign = +1 INSIDE the outline, −1 OUTSIDE. The band is always
      // outside; the interior shell (fill ramp) is always inside; a lens
      // fragment is inside the curve when the Loop-Blinn implicit f ≤ 0
      // (lensOutside == 0), outside when f > 0. At distPx = 0 (on the
      // outline) every kind gives α = 0.5, so the perceived edge sits on
      // the true boundary instead of ½·aaW outside it — no fattening.
      let sign: f32 = 1.0;
      if (isBand) { sign = -1.0; }
      else if (isLens && lensOutside > 0.5) { sign = -1.0; }
      const aaW = max(uniform.AaWidthPx, 1.0e-3);
      const fragText = new V4f(
        (input.v_inst.x + input.v_pos.x) * sx,
        input.v_inst.y + input.v_pos.y,
        0.0, 1.0,
      );
      const fragClip = uniform.ProjTrafo.mul(uniform.ModelViewTrafo.mul(fragText));
      const fragPxX = (fragClip.x / fragClip.w + 1.0) * 0.5 * uniform.ViewportSize.x;
      const fragPxY = (fragClip.y / fragClip.w + 1.0) * 0.5 * uniform.ViewportSize.y;

      let minDistPx2: f32 = 1.0e20;
      if (isBand || isFill) {
        // Band + interior shell: loop this triangle's candidate CSR
        // range. triId lives in klm.x (slot 2); curve indices are global
        // SSBO indices.
        const ONE_U: u32 = 1 as u32;
        const triId = (input.v_klm.x + 0.5) as u32;
        const lo = bandCandOffsets[triId] as u32;
        const hi = bandCandOffsets[triId + ONE_U] as u32;
        for (let i: u32 = lo; i < hi; i = i + ONE_U) {
          const ciU = bandCandIndices[i] as u32;
          const ci: f32 = (ciU as number) as f32;
          minDistPx2 = min(minDistPx2, processCand(ci, sx, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y));
        }
      } else {
        // Lens fragment (inside OR outside the curve): the 3 inline
        // candidates (this curve + its prev/next neighbours) in slots 6..8.
        minDistPx2 = min(minDistPx2, processCand(input.v_lensCands.x, sx, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y));
        minDistPx2 = min(minDistPx2, processCand(input.v_lensCands.y, sx, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y));
        minDistPx2 = min(minDistPx2, processCand(input.v_lensCands.z, sx, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y));
      }
      const minDistPx = sqrt(minDistPx2);
      alpha = clamp(0.5 + sign * minDistPx / aaW, 0.0, 1.0);
      if (alpha <= 0.0 && !useDebug) discard();
    }
    // Real-mode color: PathColor with computed alpha.
    const aa_ = alpha * uniform.PathColor.w;
    const realR = uniform.PathColor.x * aa_;
    const realG = uniform.PathColor.y * aa_;
    const realB = uniform.PathColor.z * aa_;
    const realA = aa_;

    // Debug-mode color: hash the band-tri id (parked in v_klm.x —
    // band tris don't use klm at all, so we reuse the slot) into a
    // deterministic colour. Acts as a primitive id since WGSL has
    // no fragment-stage primitive_index.
    const tid = input.v_klm.x + 1.0;
    const bandR = 0.25 + 0.75 * fract(tid * 0.6180339887);
    const bandG = 0.25 + 0.75 * fract(tid * 0.3819660113);
    const bandB = 0.25 + 0.75 * fract(tid * 0.7548776662);

    const isRampDbg = isBand || isFill;
    const debugR = isRampDbg ? bandR : realR;
    const debugG = isRampDbg ? bandG : realG;
    const debugB = isRampDbg ? bandB : realB;
    const debugA = isRampDbg ? 1.0   : realA;

    const outR = useDebug ? debugR : realR;
    const outG = useDebug ? debugG : realG;
    const outB = useDebug ? debugB : realB;
    const outA = useDebug ? debugA : realA;
    return { Colors: new V4f(outR, outG, outB, outA) };
  });

  sdfTextEffectMemo = effect(vsMain, fsMain);
  return sdfTextEffectMemo;
}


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

// ── Facing the camera (`billboard` / `pixelSize`, see text.ts) ───────
// The text plane is parallel to the view plane, so text frame → pixels
// is one AFFINE map for the whole node: px = origin + (x, y) * pxPerEm.
// The vertex stage computes it once (`v_px` = origin.xy, pxPerEm.xy) and
// the fragment's distances are plain (not rational) quadratics in pixels.

// Squared pixel distance to candidate `candF` (see `processCand`), under
// the affine map (ox, oy) + (x, y) * (kx, ky).
function processCandFacing(
  candF: f32,
  fragPxX: f32, fragPxY: f32,
  vInstX: f32, vInstY: f32,
  ox: f32, oy: f32, kx: f32, ky: f32,
): f32 {
  if (candF < 0.0) return 1.0e20;
  const idx = (candF + 0.5) as u32;
  const ZERO_U: u32 = 0 as u32;
  const ONE_U:  u32 = 1 as u32;
  const TWO_U:  u32 = 2 as u32;
  const FOUR_U: u32 = 4 as u32;
  const SEEDS_U: u32 = 5 as u32;
  const ITER_U:  u32 = 8 as u32;
  const base = idx * FOUR_U;
  const a: V4f = tris[base] as V4f;
  const b: V4f = tris[base + ONE_U] as V4f;
  const c: V4f = tris[base + TWO_U] as V4f;
  const e0px = ox + (vInstX + a.x) * kx;
  const e0py = oy + (vInstY + a.y) * ky;
  const e2px = ox + (vInstX + c.x) * kx;
  const e2py = oy + (vInstY + c.y) * ky;
  let bestPx2: f32 = 1.0e20;
  const isLine = (a.x == b.x) && (a.y == b.y);
  if (isLine) {
    const sxL = e2px - e0px;
    const syL = e2py - e0py;
    const ll = sxL * sxL + syL * syL;
    const dx0 = fragPxX - e0px;
    const dy0 = fragPxY - e0py;
    const tL = clamp((dx0 * sxL + dy0 * syL) / max(ll, 1.0e-9), 0.0, 1.0);
    const cx = e0px + tL * sxL - fragPxX;
    const cy = e0py + tL * syL - fragPxY;
    bestPx2 = cx * cx + cy * cy;
  } else {
    const e1px = ox + (vInstX + b.x) * kx;
    const e1py = oy + (vInstY + b.y) * ky;
    for (let s: u32 = ZERO_U; s < SEEDS_U; s = s + ONE_U) {
      const sNum: number = s as number;
      const sf: f32 = sNum as f32;
      let t: f32 = sf * 0.25;
      for (let n: u32 = ZERO_U; n < ITER_U; n = n + ONE_U) {
        const oneT = 1.0 - t;
        const Px = oneT * oneT * e0px + 2.0 * oneT * t * e1px + t * t * e2px;
        const Py = oneT * oneT * e0py + 2.0 * oneT * t * e1py + t * t * e2py;
        const dPx = -2.0 * oneT * e0px + (2.0 - 4.0 * t) * e1px + 2.0 * t * e2px;
        const dPy = -2.0 * oneT * e0py + (2.0 - 4.0 * t) * e1py + 2.0 * t * e2py;
        const Fv = (Px - fragPxX) * dPx + (Py - fragPxY) * dPy;
        const Fp = dPx * dPx + dPy * dPy;
        t = clamp(t - Fv / max(Fp, 1.0e-9), 0.0, 1.0);
      }
      const oneTf = 1.0 - t;
      const rdxf = oneTf * oneTf * e0px + 2.0 * oneTf * t * e1px + t * t * e2px - fragPxX;
      const rdyf = oneTf * oneTf * e0py + 2.0 * oneTf * t * e1py + t * t * e2py - fragPxY;
      bestPx2 = min(bestPx2, rdxf * rdxf + rdyf * rdyf);
    }
    const e0dx = e0px - fragPxX;
    const e0dy = e0py - fragPxY;
    const e2dx = e2px - fragPxX;
    const e2dy = e2py - fragPxY;
    bestPx2 = min(bestPx2, e0dx * e0dx + e0dy * e0dy);
    bestPx2 = min(bestPx2, e2dx * e2dx + e2dy * e2dy);
  }
  return bestPx2;
}

let sdfTextFacingEffectMemo: Effect | undefined;
function buildSdfTextFacingEffect(): Effect {
  if (sdfTextFacingEffectMemo) return sdfTextFacingEffectMemo;

  const vsMain = vertex((input: {
    a_pos:        V2f;
    a_klmKind:    V4f;
    a_lensCands:  V3f;
    a_instOffset: V2f;
  }) => {
    const o = uniform.ModelViewTrafo.mul(new V4f(0.0, 0.0, 0.0, 1.0));
    const s = textFacingScale(
    uniform.ModelViewTrafo.mul(new V4f(1.0, 0.0, 0.0, 0.0)),
    uniform.ModelViewTrafo.mul(new V4f(0.0, 1.0, 0.0, 0.0)),
    uniform.ProjTrafo.mul(o),
    uniform.ProjTrafo.mul(new V4f(o.x, o.y + 1.0, o.z, 1.0)),
    uniform.ViewportSize.y, uniform.TextPixelSize);
    const wx = input.a_instOffset.x + input.a_pos.x;
    const wy = input.a_instOffset.y + input.a_pos.y;
    const clip = uniform.ProjTrafo.mul(new V4f(o.x + wx * s.x, o.y + wy * s.y, o.z, 1.0));
    // The affine map text frame → pixels: the origin and the two unit
    // steps, projected (they share one w: the plane is at one view depth).
    const c0 = uniform.ProjTrafo.mul(o);
    const cx = uniform.ProjTrafo.mul(new V4f(o.x + s.x, o.y, o.z, 1.0));
    const cy = uniform.ProjTrafo.mul(new V4f(o.x, o.y + s.y, o.z, 1.0));
    const w0 = max(c0.w, 1.0e-9);
    const opx = (c0.x / w0 + 1.0) * 0.5 * uniform.ViewportSize.x;
    const opy = (c0.y / w0 + 1.0) * 0.5 * uniform.ViewportSize.y;
    const kx = (cx.x / max(cx.w, 1.0e-9) - c0.x / w0) * 0.5 * uniform.ViewportSize.x;
    const ky = (cy.y / max(cy.w, 1.0e-9) - c0.y / w0) * 0.5 * uniform.ViewportSize.y;
    return {
      gl_Position: clip,
      v_kind:      input.a_klmKind.w,
      v_klm:       new V3f(input.a_klmKind.x, input.a_klmKind.y, input.a_klmKind.z),
      v_lensCands: input.a_lensCands,
      v_inst:      input.a_instOffset,
      v_px:        new V4f(opx, opy, kx, ky),
      v_pos:       input.a_pos,
    };
  });

  // As `buildSdfTextEffect`'s fragment (same dispatch by kind, same
  // symmetric ramp), without the debug colouring.
  const fsMain = fragment((input: {
    v_kind:      f32;
    v_klm:       V3f;
    v_lensCands: V3f;
    v_inst:      V2f;
    v_px:        V4f;
    v_pos:       V2f;
  }) => {
    let alpha: f32 = 1.0;
    let lensOutside: f32 = 0.0;
    if (input.v_kind > 0.5 && input.v_kind < 2.5) {
      const k = input.v_klm.x;
      const l = input.v_klm.y;
      const m = input.v_klm.z;
      const isArc = input.v_kind > 1.5;
      const f = isArc ? (k * k + l * l - 1.0) * m : (k * k - l) * m;
      if (f > 0.0) lensOutside = 1.0;
    }
    const isLens = input.v_kind > 0.5 && input.v_kind < 2.5;
    const isBand = input.v_kind > 3.5 && input.v_kind < 4.5;
    const isFill = input.v_kind > 4.5;
    if (isBand || isFill || isLens) {
      let sign: f32 = 1.0;
      if (isBand) { sign = -1.0; }
      else if (isLens && lensOutside > 0.5) { sign = -1.0; }
      const aaW = max(uniform.AaWidthPx, 1.0e-3);
      const ox = input.v_px.x;
      const oy = input.v_px.y;
      const kx = input.v_px.z;
      const ky = input.v_px.w;
      const fragPxX = ox + (input.v_inst.x + input.v_pos.x) * kx;
      const fragPxY = oy + (input.v_inst.y + input.v_pos.y) * ky;
      let minDistPx2: f32 = 1.0e20;
      if (isBand || isFill) {
        const ONE_U: u32 = 1 as u32;
        const triId = (input.v_klm.x + 0.5) as u32;
        const lo = bandCandOffsets[triId] as u32;
        const hi = bandCandOffsets[triId + ONE_U] as u32;
        for (let i: u32 = lo; i < hi; i = i + ONE_U) {
          const ciU = bandCandIndices[i] as u32;
          const ci: f32 = (ciU as number) as f32;
          minDistPx2 = min(minDistPx2, processCandFacing(ci, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y, ox, oy, kx, ky));
        }
      } else {
        minDistPx2 = min(minDistPx2, processCandFacing(input.v_lensCands.x, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y, ox, oy, kx, ky));
        minDistPx2 = min(minDistPx2, processCandFacing(input.v_lensCands.y, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y, ox, oy, kx, ky));
        minDistPx2 = min(minDistPx2, processCandFacing(input.v_lensCands.z, fragPxX, fragPxY, input.v_inst.x, input.v_inst.y, ox, oy, kx, ky));
      }
      alpha = clamp(0.5 + sign * sqrt(minDistPx2) / aaW, 0.0, 1.0);
      if (alpha <= 0.0) discard();
    }
    const aa_ = alpha * uniform.PathColor.w;
    return { Colors: new V4f(uniform.PathColor.x * aa_, uniform.PathColor.y * aa_, uniform.PathColor.z * aa_, aa_) };
  });

  sdfTextFacingEffectMemo = effect(vsMain, fsMain);
  return sdfTextFacingEffectMemo;
}

let alphaOverBlend: BlendState | undefined;
function alphaOverBlendState(): BlendState {
  if (alphaOverBlend) return alphaOverBlend;
  // Standard premultiplied alpha-over. The band geometry now tiles
  // exactly (perpendicular trapezoids per chunk + corner-fan tris at
  // joins) so band tris don't overlap and a normal blend composes
  // correctly with any background.
  alphaOverBlend = {
    color: {
      operation: AVal.constant<GPUBlendOperation>("add"),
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

export interface SdfTextArgs {
  font: Font;
  text: string;
  align: "left" | "center" | "right";
  kerning: boolean;
  cache: GlyphCache;
  color: aval<V4f>;
  aaWidth: aval<number>;
  /** The shader's debug colouring (1) or the text (0). */
  debug?: aval<number>;
  /** Face the camera (text.ts `billboard` / `pixelSize`): the
   *  `TextPixelSize` uniform, 0 for a size in world units. The debug
   *  colouring is not available in this mode. */
  facingSize?: aval<number>;
  scope?: SgScopeProps;
}

/**
 * The SDF text's depth state and the scope left to wrap it in. The text sets
 * its depth state inside its tree, where it wins over a wrapping scope's, so
 * a caller's DepthTest / DepthMask are taken out of the scope and used there
 * instead (e.g. labels over everything: "always", no depth writes). Default:
 * the projection's test (reversed-Z aware), depth writes on.
 */
export function sdfTextDepth(scope: SgScopeProps | undefined): {
  depthTest: NonNullable<SgScopeProps["DepthTest"]>;
  depthMask: NonNullable<SgScopeProps["DepthMask"]>;
  scope: SgScopeProps | undefined;
} {
  const { DepthTest, DepthMask, ...rest } = (scope ?? {}) as SgScopeProps;
  return {
    // reversed-Z (M22 >= 0, e.g. the infinite-far reversed perspective)
    // needs greater-equal — a hardcoded less-equal silently inverts the
    // test there and text only shows THROUGH nearer geometry.
    // The projection is the one the text is drawn under (the traversal
    // state's), not the ambient render control's: an offscreen scene has
    // its own.
    depthTest: DepthTest ?? depthByProjection("less-equal"),
    depthMask: DepthMask ?? true,
    scope: scope === undefined ? undefined : (rest as SgScopeProps),
  };
}

/**
 * What `make` takes from a glyph cache, made once for the glyphs it holds:
 * the texts of a font draw from the same avals, by which the heap shares
 * their memory. A new glyph makes the next text's anew; the texts before it
 * keep theirs, whose glyph ranges stay valid.
 */
export function perGlyphs<T>(make: (cache: GlyphCache) => T): (cache: GlyphCache) => T {
  const made = new WeakMap<GlyphCache, { vertices: number; tables: T }>();
  return (cache) => {
    let last = made.get(cache);
    if (last?.vertices !== cache.totalVertexCount) {
      last = { vertices: cache.totalVertexCount, tables: make(cache) };
      made.set(cache, last);
    }
    return last.tables;
  };
}

/** The atlases all leaves of all texts share; a leaf differs in its instance
 *  offsets and its draw range (firstIndex, indexCount, baseVertex). */
const sdfTables = perGlyphs((cache) => {
  const STRIDE_BYTES = GLYPH_FLOATS_PER_VERTEX * 4;
  // Per-glyph vertex attribute views — same buffer, different offsets.
  const buffer = AVal.constant(IBuffer.fromHost(cache.vertexBuffer()));
  const indices: BufferView = { buffer: AVal.constant(IBuffer.fromHost(cache.sdfIndexBuffer())), elementType: ElementType.U32 };
  return {
    vertexAttributes: HashMap.empty<string, BufferView>()
      .add("a_pos",     { buffer, elementType: ElementType.V2f, offset: 0,  stride: STRIDE_BYTES })
      .add("a_klmKind", { buffer, elementType: ElementType.V4f, offset: 8,  stride: STRIDE_BYTES })
      .add("a_lensCands", { buffer, elementType: ElementType.V3f, offset: 24, stride: STRIDE_BYTES }),
    indices,
    storageBuffers: HashMap.empty<string, aval<IBuffer>>()
      .add("tris", AVal.constant<IBuffer>(IBuffer.fromHost(cache.trianglePackedBuffer())))
      .add("bandCandOffsets", AVal.constant<IBuffer>(IBuffer.fromHost(cache.bandCandOffsetBuffer())))
      .add("bandCandIndices", AVal.constant<IBuffer>(IBuffer.fromHost(cache.bandCandIndexBuffer()))),
  };
});

export function buildSdfTextScene(args: SdfTextArgs): SgNode {
  const { font, text, align, kerning, cache, color, aaWidth } = args;
  const debug = args.debug ?? AVal.constant(0);
  const { depthTest, depthMask, scope } = sdfTextDepth(args.scope);
  const layout = layoutText(font, text, { kerning });
  const emScale = 1 / (font.unitsPerEm || 1);
  const totalAdvance = layout.advance * emScale;
  const facing = args.facingSize !== undefined;
  const alignDx
    = align === "left"  ? +totalAdvance * 0.5
    : align === "right" ? -totalAdvance * 0.5
    : 0;
  // Facing the camera, alignment is in the offsets (the model trafo only
  // gives the anchor).
  const offsetDx = facing ? alignDx : 0;

  // Group instances by codepoint — one indexed-instanced draw per
  // unique glyph; instance attribute carries (cx, by) per occurrence.
  type Group = { rec: ReturnType<GlyphCache["get"]>; insts: number[] };
  const groups = new Map<number, Group>();
  for (const g of layout.glyphs) {
    const rec = cache.get(g.codepoint);
    if (rec.empty || rec.sdfIndexCount === 0) continue;
    const cx = g.x * emScale + rec.advance * 0.5 - totalAdvance * 0.5 + offsetDx;
    const by = g.y * emScale;
    let group = groups.get(g.codepoint);
    if (!group) { group = { rec, insts: [] }; groups.set(g.codepoint, group); }
    group.insts.push(cx, by);
  }

  const tables = sdfTables(cache);

  const effect = facing ? buildSdfTextFacingEffect() : buildSdfTextEffect();

  const colorAval: aval<V4f> = color;

  const leafChildren: SgNode[] = [];
  for (const [, { rec, insts }] of groups) {
    const instCount = insts.length / 2;
    const instArr = new Float32Array(insts);
    const instBuf = IBuffer.fromHost(instArr);
    const instanceAttrs = HashMap.empty<string, BufferView>()
      .add("a_instOffset", { buffer: AVal.constant(instBuf), elementType: ElementType.V2f });
    const drawCall: DrawCall = {
      kind: "indexed",
      indexCount:    rec.sdfIndexCount,
      instanceCount: instCount,
      firstIndex:    rec.sdfFirstIndex,
      baseVertex:    rec.baseVertex,
      firstInstance: 0,
    };
    leafChildren.push((Sg.leaf({
      vertexAttributes: tables.vertexAttributes,
      instanceAttributes: instanceAttrs,
      indices: tables.indices,
      drawCall: AVal.constant<DrawCall>(drawCall),
      storageBuffers: tables.storageBuffers,
    })));
  }

  const alignTrafo = alignDx === 0 || facing
    ? undefined
    : Trafo3d.translation(new V3d(alignDx, 0, 0));

  const tree = Sg({
    Shader: effect,
    Uniform: facing ? {
      PathColor: colorAval,
      AaWidthPx: aaWidth,
      TextPixelSize: args.facingSize,
    } : {
      PathColor: colorAval,
      AaWidthPx: aaWidth,
      // the shader reads it: provided here (off by default), not left
      // to an outer scope that has none (the "no provider" warning)
      DebugMode: debug,
    },
    CullMode: "none",
    BlendMode: alphaOverBlendState(),
    // Body fill and band geometry now meet at the body's interior
    // approximation polyline at exact em-space coords (band-builder
    // feeds the inner polyline straight into libtess; only the
    // Clipper-inflated outer side is quantized). Body+band share
    // their boundary bit-for-bit, so depth writes can stay on with
    // an EQUAL-inclusive compare — no z-fight on the seam. The
    // remaining overlap is the Loop-Blinn lens triangles for
    // outward-bulging beziers (band overlaps lens; lens already
    // paints α=1 so the band's SDF result there is harmlessly
    // covered by the lens fragment).
    // Direction follows the projection: reversed-Z (M22 >= 0,
    // e.g. the infinite-far reversed perspective) needs greater-equal —
    // a hardcoded less-equal silently inverts the test there and text
    // only shows THROUGH nearer geometry.
    DepthTest: depthTest,
    DepthMask: depthMask,
    ...(alignTrafo !== undefined ? { Trafo: alignTrafo } : {}),
    children: leafChildren,
  } as never);

  return scope === undefined
    ? tree
    : Sg({ ...(scope as object), children: [tree] } as never);
}
