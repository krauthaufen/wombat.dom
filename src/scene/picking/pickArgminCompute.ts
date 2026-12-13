// Multi-workgroup GPU argmin pick kernel.
//
// Finds THE single best pixel under the cursor — nearest (screen-dist²),
// among pixels valid per their own scope — and writes one ~40 B result
// the host maps back. Replaces the old 33×33 region readback + CPU spiral
// walk: the readback is constant (40 B) at any radius.
//
// Two compute passes, no atomics (so the same kernel runs on WebGL2,
// where wombat.rendering draws a compute pass):
//   findMin — one invocation per ROW of the disc's bounding square. It
//     walks the row and writes the row's best key to `rowBest[row]`. A
//     key is two words compared in order:
//         x = (prioritySlot << 14) | dist²,  y = discLocalIndex
//     so priority dominates, then dist², then the disc-local index as the
//     tie-break. Within the disc, ascending disc-local index == ascending
//     (py·W+px), so this matches the JS reference's tie-break exactly.
//   decode — one invocation: takes the least key of the rows, decodes the
//     pixel, reads its 4 slots + the centre pixel (hover), writes the
//     result struct.
//
// Validity, per candidate pixel:
//   - slot0 != 0                    (0 = "no hit" clear value)
//   - dist² ≤ effectiveRadius²      (per-id snap radius; effR<0 ⇒ the
//                                     scope is inactive/noEvents/unknown)
//   - pixel sign == registered mode (+id Mode-A / −id Mode-B)
//
// There is NO 3×3 neighbour (MSAA) check: MSAA pickIds are resolved
// upstream by `pickResolveCompute`'s majority vote (averaging ids is
// nonsense), and the non-MSAA path is single-sample, so averaged-id
// pixels never reach here. (It does make 1px slivers pickable, which the
// old 3×3 guard rejected — an intentional behaviour change.)
//
// RADIUS is a runtime uniform (the search window), capped at RMAX = 127:
// dist² ≤ 127² = 16129 fits the 14 bits it has in a key. One pipeline
// serves any radius ≤ 127 with no recompile. Per-scope radius stays fully
// flexible via the metadata buffer; this is just the window ceiling.

/** Largest radius the packed-key budget supports at runtime. */
import type { aval } from "@aardworx/wombat.adaptive";
import type { Trafo3d } from "@aardworx/wombat.base";
import { isGL, storageWidthLog2Of } from "@aardworx/wombat.rendering";

export const PICK_ARGMIN_MAX_RADIUS = 127;

/**
 * Default pick snap window / per-scope radius ceiling for the live path.
 * The multi-workgroup argmin makes this ~free up to {@link PICK_ARGMIN_MAX_RADIUS}
 * (measured flat to R=96 on an RTX 5060), so we search a generous disc and
 * let each scope's own `pixelSnapRadius` (default 1) decide how far it
 * actually snaps. Distinct from the legacy spiral's `SNAP_RADIUS_MAX`
 * (kept at 16 so its precomputed `SNAP_OFFSETS` disc stays small).
 */
export const PICK_SNAP_RADIUS = 96;

/** Bytes of the result struct mapped back to the host. See `RESULT_*` offsets. */
export const PICK_ARGMIN_RESULT_BYTES = 40;

// Result struct field offsets (in f32/u32/i32 units within the buffer).
const R_FOUND = 0; // u32: 1 ⇒ a valid winner was written
const R_PX = 1; // i32: winner device-pixel x
const R_PY = 2; // i32: winner device-pixel y
const R_DIST2 = 3; // f32: screen-dist² to the cursor
const R_SLOT0 = 4; // f32×4: raw winning pixel slots 0..3
const R_CENTER_SLOT0 = 8; // f32: raw slot0 exactly under the cursor (hover, even if invalid)
// index 9 is padding

// A key's first word: (prioritySlot << D2_BITS) | dist² (dist² ≤ 127² < 2^14).
const D2_BITS = 14;
/** Invocations a workgroup of the rows pass. */
const ROWS_WORKGROUP = 64;

/** Decoded host-side view of the kernel's result buffer. */
/**
 * The camera a pick render was drawn with, as values and as the avals
 * they came from (a scope under its own `Sg.View`/`Sg.Proj` has other
 * avals, and keeps resolving with its current camera).
 */
export interface PickCamera {
  readonly view: Trafo3d;
  readonly proj: Trafo3d;
  readonly viewAval: aval<Trafo3d>;
  readonly projAval: aval<Trafo3d>;
}

export interface PickArgminResult {
  /**
   * The camera of the frame whose pick buffer this was read from (set by
   * the pick producer). A pixel hit's position is relative to THIS camera:
   * taken through a later one it is a different, wrong world point.
   */
  readonly camera?: PickCamera;
  readonly found: boolean;
  readonly px: number;
  readonly py: number;
  readonly dist2: number;
  readonly slot0: number;
  readonly slot1: number;
  readonly slot2: number;
  readonly slot3: number;
  /** Raw slot0 exactly under the cursor — for hover latching even when no valid winner. */
  readonly centerSlot0: number;
}

/** Decode the result buffer the kernel wrote. */
export function decodeArgminResult(buf: ArrayBuffer): PickArgminResult {
  const n = PICK_ARGMIN_RESULT_BYTES / 4;
  const f = new Float32Array(buf, 0, n);
  const i = new Int32Array(buf, 0, n);
  const u = new Uint32Array(buf, 0, n);
  return {
    found: u[R_FOUND] !== 0,
    px: i[R_PX]!,
    py: i[R_PY]!,
    dist2: f[R_DIST2]!,
    slot0: f[R_SLOT0]!,
    slot1: f[R_SLOT0 + 1]!,
    slot2: f[R_SLOT0 + 2]!,
    slot3: f[R_SLOT0 + 3]!,
    centerSlot0: f[R_CENTER_SLOT0]!,
  };
}

export function buildPickArgminWgsl(): string {
  return `// Pick argmin, a row of the disc an invocation. RMAX=${PICK_ARGMIN_MAX_RADIUS}.
@group(0) @binding(0) var pickTex: texture_2d<f32>;

struct Params {
  cx: i32,        // cursor device-pixel x
  cy: i32,        // cursor device-pixel y
  width: i32,     // pick texture width
  height: i32,    // pick texture height
  radius: i32,    // search-window radius (≤ RMAX)
};
@group(0) @binding(1) var<uniform> params: Params;

// metadata[absId] = vec4(effectiveRadius, modeSign, priority, pad).
// radius<0 ⇒ invalid; priority clamped to [-8, 7], default 0.
@group(0) @binding(2) var<storage, read> metadata: array<vec4<f32>>;

// The best key of every row of the disc, written by findMin and read by
// decode. A key is two words compared in order: x = (prioritySlot << 14)
// | dist², y = discLocalIndex. Priority slot 0 is the highest priority
// (+7), 15 the lowest (-8), so the least key is the highest priority,
// then the nearest, then the least disc-local index. No atomics: every
// invocation writes its own element (this also runs on WebGL2, where
// wombat.rendering draws a compute pass with a vertex shader).
@group(0) @binding(3) var<storage, read_write> rowBest: array<vec2<u32>, ${2 * PICK_ARGMIN_MAX_RADIUS + 1}>;

struct Result {
  found: u32,
  px: i32,
  py: i32,
  dist2: f32,
  slot0: f32,
  slot1: f32,
  slot2: f32,
  slot3: f32,
  centerSlot0: f32,
  _pad: f32,
};
@group(0) @binding(4) var<storage, read_write> result: Result;

const D2_BITS: u32 = ${D2_BITS}u;
const NO_WINNER: u32 = 0xffffffffu;

// load slot0 at (x,y); out-of-bounds reads as 0 (= no hit).
fn loadSlot0(x: i32, y: i32) -> f32 {
  if (x < 0 || y < 0 || x >= params.width || y >= params.height) { return 0.0; }
  return textureLoad(pickTex, vec2<i32>(x, y), 0).x;
}

@compute @workgroup_size(${ROWS_WORKGROUP})
fn findMin(@builtin(global_invocation_id) gid: vec3<u32>) {
  let R: i32 = params.radius;
  let SIDE: i32 = 2 * R + 1;
  let row: i32 = i32(gid.x);
  if (row >= SIDE) { return; }
  let dy: i32 = row - R;
  var bestHi: u32 = NO_WINNER;
  var bestLo: u32 = NO_WINNER;
  for (var c: i32 = 0; c < SIDE; c = c + 1) {
    let dx: i32 = c - R;
    let d2i: i32 = dx * dx + dy * dy;
    if (d2i > R * R) { continue; }                 // reject the bounding square's corners
    let s0: f32 = loadSlot0(params.cx + dx, params.cy + dy);
    if (s0 == 0.0) { continue; }
    let absId: u32 = u32(abs(s0));
    let md: vec4<f32> = metadata[absId];
    let effR: f32 = md.x;
    if (effR < 0.0 || f32(d2i) > effR * effR) { continue; }   // snap radius (folds active/noEvents)
    let pixSign: f32 = select(1.0, -1.0, s0 < 0.0);
    if (pixSign != md.y) { continue; }                         // mode-sign gate
    let slot: u32 = u32(7 - clamp(i32(md.z), -8, 7));          // priority → key slot
    let hi: u32 = (slot << D2_BITS) | u32(d2i);
    // disc-local index is monotonic in (dy, dx) ⇒ matches a (py·W+px) tie-break.
    let lo: u32 = u32(row * SIDE + c);
    if (hi < bestHi || (hi == bestHi && lo < bestLo)) { bestHi = hi; bestLo = lo; }
  }
  rowBest[row] = vec2<u32>(bestHi, bestLo);
}

@compute @workgroup_size(1)
fn decode() {
  let R: i32 = params.radius;
  let SIDE: i32 = 2 * R + 1;
  var bestHi: u32 = NO_WINNER;
  var bestLo: u32 = NO_WINNER;
  for (var r: i32 = 0; r < SIDE; r = r + 1) {
    let k: vec2<u32> = rowBest[r];
    if (k.x < bestHi || (k.x == bestHi && k.y < bestLo)) { bestHi = k.x; bestLo = k.y; }
  }
  var res: Result;
  res.centerSlot0 = loadSlot0(params.cx, params.cy);
  if (bestHi != NO_WINNER) {
    let discIdx: i32 = i32(bestLo);
    let px: i32 = params.cx + (discIdx % SIDE) - R;
    let py: i32 = params.cy + (discIdx / SIDE) - R;
    let s: vec4<f32> = textureLoad(pickTex, vec2<i32>(clamp(px, 0, params.width - 1), clamp(py, 0, params.height - 1)), 0);
    res.found = 1u;
    res.px = px; res.py = py; res.dist2 = f32(bestHi & ((1u << D2_BITS) - 1u));
    res.slot0 = s.x; res.slot1 = s.y; res.slot2 = s.z; res.slot3 = s.w;
  }
  result = res;
}
`;
}

interface CacheEntry {
  module: GPUShaderModule;
  findMin: GPUComputePipeline;
  decode: GPUComputePipeline;
  layout: GPUBindGroupLayout;
}

const pipelineCache: WeakMap<GPUDevice, CacheEntry> = new WeakMap();

function getOrBuildEntry(device: GPUDevice): CacheEntry {
  const cached = pipelineCache.get(device);
  if (cached !== undefined) return cached;
  const code = buildPickArgminWgsl();
  const module = device.createShaderModule({ code, label: "pick.argmin" });
  const layout = device.createBindGroupLayout({
    label: "pick.argmin.bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float", viewDimension: "2d", multisampled: false } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const findMin = device.createComputePipeline({ label: "pick.argmin.findMin", layout: pipelineLayout, compute: { module, entryPoint: "findMin" } });
  const decode = device.createComputePipeline({ label: "pick.argmin.decode", layout: pipelineLayout, compute: { module, entryPoint: "decode" } });
  const entry: CacheEntry = { module, findMin, decode, layout };
  pipelineCache.set(device, entry);
  return entry;
}

export interface PickArgminCompute {
  /**
   * Encode one argmin (findMin + decode) into `encoder`. `metadataBuffer`
   * is a read-only storage buffer of `vec4<f32>(effectiveRadius, modeSign,
   * priority, pad)` indexed by absolute pickId; ≥ `(maxPickId+1)*16` bytes.
   * Priority: highest wins within its own snap radius, ties by distance.
   * `radius` is the search-window radius (clamped to `PICK_ARGMIN_MAX_RADIUS`;
   * defaults to `SNAP_RADIUS_MAX`). Call `read()` after the submit.
   */
  compute(
    encoder: GPUCommandEncoder,
    pickView: GPUTextureView,
    metadataBuffer: GPUBuffer,
    cx: number,
    cy: number,
    width: number,
    height: number,
    radius?: number,
  ): void;
  /** Copy the result into the mappable buffer (encode before submit). */
  copyResult(encoder: GPUCommandEncoder): void;
  /** Map the readback buffer and decode. Call after the submit resolves. */
  read(): Promise<PickArgminResult | undefined>;
  dispose(): void;
}

// ─── WebGL2 ──────────────────────────────────────────────────────────────
//
// No compute stage and no atomics there. The same argmin as two fragment
// passes (GLSL for wombat.rendering's WebGL2 device, bindings in `//#wgl`
// lines):
//   rows   — a 1 × SIDE strip: fragment `row` takes the best key of the
//     disc's row `row`. A key is two words compared in order:
//     hi = (prioritySlot << 14) | dist², lo = discLocalIndex, so the least
//     key is the highest priority, then the nearest, then the same
//     tie-break as the compute kernel.
//   decode — ten fragments, the words of the result struct, drawn into
//     the result buffer (a storage buffer is a texture of words on that
//     device): each takes the least key of the strip and decodes it.

const GL_VS = `#version 300 es
precision highp float;
void main() {
    gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0);
}
//#wgl stage vertex
`;

const GL_HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
layout(std140) uniform Params { int cx; int cy; int width; int height; int radius; };
uniform sampler2D pickTex;
const uint NO_WINNER = 0xffffffffu;
float loadSlot0(int x, int y) {
    if (x < 0 || y < 0 || x >= width || y >= height) return 0.0;
    return texelFetch(pickTex, ivec2(x, y), 0).x;
}
`;

function glRowsFs(shift: number): string {
  const mask = ((1 << shift) - 1) >>> 0;
  return `${GL_HEAD}
uniform usampler2D metadata;
float meta(uint w) { return uintBitsToFloat(texelFetch(metadata, ivec2(int(w & ${mask}u), int(w >> ${shift}u)), 0).r); }
layout(location = 0) out uvec4 o;
void main() {
    int R = radius;
    int SIDE = 2 * R + 1;
    int dy = int(gl_FragCoord.y) - R;
    uint bestHi = NO_WINNER, bestLo = NO_WINNER;
    for (int c = 0; c < SIDE; c++) {
        int dx = c - R;
        int d2i = dx * dx + dy * dy;
        if (d2i > R * R) continue;
        float s0 = loadSlot0(cx + dx, cy + dy);
        if (s0 == 0.0) continue;
        uint absId = uint(abs(s0));
        float effR = meta(absId * 4u);
        if (effR < 0.0 || float(d2i) > effR * effR) continue;
        if ((s0 < 0.0 ? -1.0 : 1.0) != meta(absId * 4u + 1u)) continue;
        uint slot = uint(7 - clamp(int(meta(absId * 4u + 2u)), -8, 7));
        uint hi = (slot << 14u) | uint(d2i);
        uint lo = uint((dy + R) * SIDE + (dx + R));
        if (hi < bestHi || (hi == bestHi && lo < bestLo)) { bestHi = hi; bestLo = lo; }
    }
    o = uvec4(bestHi, bestLo, 0u, 0u);
}
//#wgl stage fragment
//#wgl tex 0 0 pickTex
//#wgl ubo 0 1 Params
//#wgl storage 0 2 metadata
`;
}

const GL_DECODE_FS = `${GL_HEAD}
uniform usampler2D rows;
layout(location = 0) out uvec4 o;
void main() {
    int R = radius;
    int SIDE = 2 * R + 1;
    uint bestHi = NO_WINNER, bestLo = NO_WINNER;
    for (int r = 0; r < SIDE; r++) {
        uvec2 k = texelFetch(rows, ivec2(0, r), 0).xy;
        if (k.x < bestHi || (k.x == bestHi && k.y < bestLo)) { bestHi = k.x; bestLo = k.y; }
    }
    int word = int(gl_FragCoord.x);
    uint v = 0u;
    if (word == ${R_CENTER_SLOT0}) v = floatBitsToUint(loadSlot0(cx, cy));
    else if (bestHi != NO_WINNER) {
        int discIdx = int(bestLo);
        int px = cx + (discIdx % SIDE) - R;
        int py = cy + (discIdx / SIDE) - R;
        vec4 s = texelFetch(pickTex, ivec2(clamp(px, 0, width - 1), clamp(py, 0, height - 1)), 0);
        if (word == ${R_FOUND}) v = 1u;
        else if (word == ${R_PX}) v = uint(px);
        else if (word == ${R_PY}) v = uint(py);
        else if (word == ${R_DIST2}) v = floatBitsToUint(float(bestHi & 0x3fffu));
        else if (word >= ${R_SLOT0} && word < ${R_SLOT0} + 4) v = floatBitsToUint(s[word - ${R_SLOT0}]);
    }
    o = uvec4(v);
}
//#wgl stage fragment
//#wgl tex 0 0 pickTex
//#wgl ubo 0 1 Params
//#wgl tex 0 3 rows
`;

interface GLCacheEntry {
  rows: GPURenderPipeline; decode: GPURenderPipeline;
  rowsLayout: GPUBindGroupLayout; decodeLayout: GPUBindGroupLayout;
}
const glPipelineCache: WeakMap<GPUDevice, GLCacheEntry> = new WeakMap();

function getOrBuildGLEntry(device: GPUDevice): GLCacheEntry {
  const cached = glPipelineCache.get(device);
  if (cached !== undefined) return cached;
  const F = GPUShaderStage.FRAGMENT;
  const tex = (binding: number, sampleType: GPUTextureSampleType): GPUBindGroupLayoutEntry =>
    ({ binding, visibility: F, texture: { sampleType, viewDimension: "2d", multisampled: false } });
  const rowsLayout = device.createBindGroupLayout({
    label: "pick.argmin.gl.rows.bgl",
    entries: [
      tex(0, "unfilterable-float"),
      { binding: 1, visibility: F, buffer: { type: "uniform" } },
      { binding: 2, visibility: F, buffer: { type: "read-only-storage" } },
    ],
  });
  const decodeLayout = device.createBindGroupLayout({
    label: "pick.argmin.gl.decode.bgl",
    entries: [tex(0, "unfilterable-float"), { binding: 1, visibility: F, buffer: { type: "uniform" } }, tex(3, "uint")],
  });
  const vs = device.createShaderModule({ code: GL_VS, label: "pick.argmin.gl.vs" });
  const pipeline = (label: string, layout: GPUBindGroupLayout, code: string, format: GPUTextureFormat): GPURenderPipeline =>
    device.createRenderPipeline({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: vs, entryPoint: "main", buffers: [] },
      fragment: { module: device.createShaderModule({ code, label: `${label}.fs` }), entryPoint: "main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
  const entry: GLCacheEntry = {
    rows: pipeline("pick.argmin.gl.rows", rowsLayout, glRowsFs(storageWidthLog2Of(device)), "rgba32uint"),
    decode: pipeline("pick.argmin.gl.decode", decodeLayout, GL_DECODE_FS, "r32uint"),
    rowsLayout, decodeLayout,
  };
  glPipelineCache.set(device, entry);
  return entry;
}

function createPickArgminGL(device: GPUDevice): PickArgminCompute {
  const { rows, decode, rowsLayout, decodeLayout } = getOrBuildGLEntry(device);
  const SIDE_MAX = 2 * PICK_ARGMIN_MAX_RADIUS + 1;
  const params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "pick.argmin.params" });
  const strip = device.createTexture({
    size: [1, SIDE_MAX, 1], format: "rgba32uint", label: "pick.argmin.rows",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const stripView = strip.createView();
  const result = device.createBuffer({
    size: PICK_ARGMIN_RESULT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "pick.argmin.result",
  });
  const readback = device.createBuffer({
    size: PICK_ARGMIN_RESULT_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: "pick.argmin.readback",
  });
  const resultTexture = (device as unknown as { storageTexture(b: GPUBuffer): GPUTexture }).storageTexture(result);
  return {
    compute(encoder, pickView, metadataBuffer, cx, cy, width, height, radius): void {
      const r = Math.max(0, Math.min(PICK_ARGMIN_MAX_RADIUS, Math.floor(radius ?? PICK_SNAP_RADIUS)));
      device.queue.writeBuffer(params, 0, new Int32Array([cx | 0, cy | 0, width | 0, height | 0, r]));
      const side = 2 * r + 1;
      const a = encoder.beginRenderPass({ label: "pick.argmin.gl.rows", colorAttachments: [{ view: stripView, loadOp: "load", storeOp: "store" }] });
      a.setPipeline(rows);
      a.setBindGroup(0, device.createBindGroup({ layout: rowsLayout, entries: [
        { binding: 0, resource: pickView }, { binding: 1, resource: { buffer: params } }, { binding: 2, resource: { buffer: metadataBuffer } },
      ] }));
      a.setScissorRect(0, 0, 1, side);
      a.draw(3);
      a.end();
      const b = encoder.beginRenderPass({ label: "pick.argmin.gl.decode", colorAttachments: [{ view: resultTexture.createView(), loadOp: "load", storeOp: "store" }] });
      b.setPipeline(decode);
      b.setBindGroup(0, device.createBindGroup({ layout: decodeLayout, entries: [
        { binding: 0, resource: pickView }, { binding: 1, resource: { buffer: params } }, { binding: 3, resource: stripView },
      ] }));
      b.setScissorRect(0, 0, PICK_ARGMIN_RESULT_BYTES / 4, 1);
      b.draw(3);
      b.end();
    },
    copyResult(encoder): void {
      encoder.copyBufferToBuffer(result, 0, readback, 0, PICK_ARGMIN_RESULT_BYTES);
    },
    async read(): Promise<PickArgminResult | undefined> {
      try {
        await readback.mapAsync(GPUMapMode.READ);
        const out = decodeArgminResult(readback.getMappedRange().slice(0));
        readback.unmap();
        return out;
      } catch {
        return undefined;
      }
    },
    dispose(): void {
      try { params.destroy(); } catch { /* gone */ }
      try { strip.destroy(); } catch { /* gone */ }
      try { result.destroy(); } catch { /* gone */ }
      try { readback.destroy(); } catch { /* gone */ }
    },
  };
}

export function createPickArgminCompute(device: GPUDevice): PickArgminCompute {
  if (isGL(device)) return createPickArgminGL(device);
  const { findMin, decode, layout } = getOrBuildEntry(device);
  const params = device.createBuffer({
    size: 32, // 5×i32, padded to a 16-byte multiple
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: "pick.argmin.params",
  });
  const bestKey = device.createBuffer({
    size: (2 * PICK_ARGMIN_MAX_RADIUS + 1) * 8, // a key (two words) a row of the largest disc
    usage: GPUBufferUsage.STORAGE,
    label: "pick.argmin.rowBest",
  });
  const result = device.createBuffer({
    size: PICK_ARGMIN_RESULT_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    label: "pick.argmin.result",
  });
  const readback = device.createBuffer({
    size: PICK_ARGMIN_RESULT_BYTES,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    label: "pick.argmin.readback",
  });

  return {
    compute(encoder, pickView, metadataBuffer, cx, cy, width, height, radius): void {
      const r = Math.max(0, Math.min(PICK_ARGMIN_MAX_RADIUS, Math.floor(radius ?? PICK_SNAP_RADIUS)));
      device.queue.writeBuffer(params, 0, new Int32Array([cx | 0, cy | 0, width | 0, height | 0, r]));
      const bg = device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: pickView },
          { binding: 1, resource: { buffer: params } },
          { binding: 2, resource: { buffer: metadataBuffer } },
          { binding: 3, resource: { buffer: bestKey } },
          { binding: 4, resource: { buffer: result } },
        ],
      });
      const side = 2 * r + 1;
      const groups = Math.ceil(side / ROWS_WORKGROUP);
      const find = encoder.beginComputePass({ label: "pick.argmin.findMin" });
      find.setPipeline(findMin);
      find.setBindGroup(0, bg);
      find.dispatchWorkgroups(groups, 1, 1);
      find.end();
      const dec = encoder.beginComputePass({ label: "pick.argmin.decode" });
      dec.setPipeline(decode);
      dec.setBindGroup(0, bg);
      dec.dispatchWorkgroups(1, 1, 1);
      dec.end();
    },
    copyResult(encoder): void {
      encoder.copyBufferToBuffer(result, 0, readback, 0, PICK_ARGMIN_RESULT_BYTES);
    },
    async read(): Promise<PickArgminResult | undefined> {
      try {
        await readback.mapAsync(GPUMapMode.READ);
        const out = decodeArgminResult(readback.getMappedRange().slice(0));
        readback.unmap();
        return out;
      } catch {
        return undefined;
      }
    },
    dispose(): void {
      try { params.destroy(); } catch { /* gone */ }
      try { bestKey.destroy(); } catch { /* gone */ }
      try { result.destroy(); } catch { /* gone */ }
      try { readback.destroy(); } catch { /* gone */ }
    },
  };
}

/**
 * Host-side reference of the kernel's argmin — used by unit tests and as
 * the spec the WGSL mirrors. `pixelAt(x,y)` returns the 4 slot floats at
 * a device pixel (0,0,0,0 when out of bounds). `metadata[absId] =
 * [effectiveRadius, modeSign]`. `radius` is the search window (defaults
 * to `SNAP_RADIUS_MAX`, matching `compute`'s default).
 */
export function argminPickReference(
  cx: number,
  cy: number,
  width: number,
  height: number,
  pixelAt: (x: number, y: number) => readonly [number, number, number, number],
  metadata: ReadonlyArray<readonly [number, number] | readonly [number, number, number]>,
  radius: number = PICK_SNAP_RADIUS,
): PickArgminResult {
  const R = Math.max(0, Math.min(PICK_ARGMIN_MAX_RADIUS, Math.floor(radius)));
  let bestP = -Infinity; // priority first: higher wins
  let bestD = Infinity;
  let bestI = Infinity;
  const slot0At = (x: number, y: number): number => {
    if (x < 0 || y < 0 || x >= width || y >= height) return 0;
    return pixelAt(x, y)[0];
  };
  const centerSlot0 = slot0At(cx, cy);
  let best: PickArgminResult = {
    found: false, px: 0, py: 0, dist2: 0, slot0: 0, slot1: 0, slot2: 0, slot3: 0, centerSlot0,
  };
  for (let dy = -R; dy <= R; dy++) {
    for (let dx = -R; dx <= R; dx++) {
      const d2 = dx * dx + dy * dy;
      if (d2 > R * R) continue;
      const px = cx + dx;
      const py = cy + dy;
      if (px < 0 || py < 0 || px >= width || py >= height) continue;
      const s = pixelAt(px, py);
      const s0 = s[0];
      if (s0 === 0) continue;
      const absId = Math.abs(s0) | 0;
      const meta = metadata[absId];
      if (meta === undefined) continue;
      const effR = meta[0];
      if (effR < 0 || d2 > effR * effR) continue;
      const pixSign = s0 < 0 ? -1 : 1;
      if (pixSign !== meta[1]) continue;
      const prio = Math.max(-8, Math.min(7, Math.floor(meta[2] ?? 0)));
      // disc-local index tie-break (== ascending py·W+px within the disc).
      const li = (dy + R) * (2 * R + 1) + (dx + R);
      if (prio > bestP || (prio === bestP && (d2 < bestD || (d2 === bestD && li < bestI)))) {
        bestP = prio;
        bestD = d2;
        bestI = li;
        best = { found: true, px, py, dist2: d2, slot0: s[0], slot1: s[1], slot2: s[2], slot3: s[3], centerSlot0 };
      }
    }
  }
  return best;
}
