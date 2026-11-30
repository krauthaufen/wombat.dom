// Imperative leaf builders for the bundled primitives. The actual
// geometry lives in `./primitives/shared.ts` (one allocation per
// primitive type, shared across instances). Per-instance colour is
// fed via `colorAval(...)` (a stride-0 single-value V4f buffer).
//
// `box()` / `quad()` here remain for backwards compatibility with
// callers that imported them off the scene barrel; they delegate to
// the shared-geometry path.

import {
  AVal, HashMap, type aval,
} from "@aardworx/wombat.adaptive";
import { V3d, V4f } from "@aardworx/wombat.base";
import {
  IBuffer,
  BufferView,
  type DrawCall,
  ElementType,
} from "@aardworx/wombat.rendering/core";
import type { SgLeaf } from "./sg.js";
import { getBoxGeometry } from "./primitives/shared.js";
import { colorAval } from "./primitives/colorBuffer.js";

const WHITE = new V4f(1, 1, 1, 1);

// ---------------------------------------------------------------------------
// Box (single-colour via stride-0 Colors)
// ---------------------------------------------------------------------------

export interface BoxOptions {
  /** Full edge lengths; the box is then centred on the origin. Without it: the unit cube `[0,1]³`. */
  readonly size?: V3d;
  /** Single colour for the whole box. Default white. */
  readonly color?: V4f | aval<V4f>;
}

/**
 * Single-colour cube. 36 verts × 6 faces with face-normals; colour
 * is fed via a stride-0 vertex buffer that all 36 vertices read.
 *
 * Vertex attributes:
 *   - `Positions : V3f` (shared with all other Box instances)
 *   - `Normals   : V3f`
 *   - `Colors    : V4f` (stride-0 broadcast)
 *
 * Without `size` this is the shared unit cube `[0,1]³`. With `size` it
 * is a box of those edge lengths centred on the origin, in a positions
 * buffer of its own (`<Sg.Box size>` uses a trafo and keeps sharing).
 */
export function box(opts: BoxOptions = {}): SgLeaf {
  const s = opts.size;
  const handle = getBoxGeometry();

  let vertexAttrs = handle.vertexAttrs;
  if (s !== undefined) {
    const sharedPos = handle.vertexAttrs.tryFind("Positions")!;
    const baseHost = AVal.force(sharedPos.buffer);
    if (baseHost.kind !== "host") throw new Error("box: shared positions buffer is not host-backed");
    const baseFloat = new Float32Array(baseHost.data instanceof ArrayBuffer
      ? baseHost.data
      : (baseHost.data.buffer as ArrayBuffer),
      baseHost.data instanceof ArrayBuffer ? 0 : baseHost.data.byteOffset,
      baseHost.data instanceof ArrayBuffer ? baseHost.data.byteLength / 4 : baseHost.data.byteLength / 4,
    );
    const scaled = new Float32Array(baseFloat.length);
    for (let i = 0; i < baseFloat.length; i += 3) {
      scaled[i]     = (baseFloat[i]!     - 0.5) * s.x;
      scaled[i + 1] = (baseFloat[i + 1]! - 0.5) * s.y;
      scaled[i + 2] = (baseFloat[i + 2]! - 0.5) * s.z;
    }
    const posView: BufferView = {
      buffer: AVal.constant(IBuffer.fromHost(scaled.buffer)),
      elementType: ElementType.V3f,
    };
    vertexAttrs = handle.vertexAttrs.add("Positions", posView);
  }

  const colorView = colorAval(opts.color ?? WHITE);
  vertexAttrs = vertexAttrs.add("Colors", colorView);

  return {
    kind: "Leaf",
    vertexAttributes: vertexAttrs,
    indices: handle.indices,
    drawCall: handle.drawCall,
  };
}

// ---------------------------------------------------------------------------
// Quad (XY plane, z=0) — single-colour via stride-0 Colors
// ---------------------------------------------------------------------------

export interface QuadOptions {
  /** Half-extents along x and y. Default `(1, 1)`. */
  readonly width?: number;
  readonly height?: number;
  /** Single colour. Default white. */
  readonly color?: V4f | aval<V4f>;
}

/** Single-colour quad in the XY plane, z=0. 4 verts, 6 indices. */
export function quad(opts: QuadOptions = {}): SgLeaf {
  const w = opts.width ?? 1;
  const h = opts.height ?? 1;
  const positions = new Float32Array([
    -w, -h, 0,
     w, -h, 0,
     w,  h, 0,
    -w,  h, 0,
  ]);
  const normals = new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]);
  const indices = new Uint32Array([0, 1, 2, 0, 2, 3]);
  const colorView = colorAval(opts.color ?? WHITE);
  return {
    kind: "Leaf",
    vertexAttributes: HashMap.empty<string, BufferView>()
      .add("Positions", {
        buffer: AVal.constant(IBuffer.fromHost(positions.buffer)),
        elementType: ElementType.V3f,
      })
      .add("Normals", {
        buffer: AVal.constant(IBuffer.fromHost(normals.buffer)),
        elementType: ElementType.V3f,
      })
      .add("Colors", colorView),
    indices: {
      buffer: AVal.constant(IBuffer.fromHost(indices.buffer)),
      elementType: ElementType.U32,
    },
    drawCall: AVal.constant({
      kind: "indexed",
      indexCount: 6, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0,
    } satisfies DrawCall),
  };
}
