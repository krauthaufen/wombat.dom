// Primitives — JSX components, shared geometry, stride-0 colour
// buffer. No GPU; we just inspect the SgNode tree shape.

import { describe, expect, it } from "vitest";
import { AVal, cval, transact } from "@aardworx/wombat.adaptive";
import { V3d, V4f, Box3d } from "@aardworx/wombat.base";
import { Sg, collectSgChildren } from "../src/scene/index.js";
import {
  getBoxGeometry, getSphereGeometry, getCylinderGeometry,
} from "../src/scene/primitives/shared.js";
import { colorAval } from "../src/scene/primitives/colorBuffer.js";

function unwrapToLeaf(node: import("../src/scene/index.js").SgNode): import("../src/scene/index.js").SgLeaf {
  let n = node;
  while (n.kind !== "Leaf") {
    if ("child" in n && n.child !== undefined) n = n.child as never;
    else throw new Error(`unwrapToLeaf: hit ${n.kind} without a child`);
  }
  return n as import("../src/scene/index.js").SgLeaf;
}

describe("Sg primitive components", () => {
  it("<Sg.Box/> compiles to a leaf with Positions + Colors and a Trafo-ish wrap", () => {
    const node = collectSgChildren(<Sg.Box Color={new V4f(1, 0.5, 0.2, 1)}/>);
    const leaf = unwrapToLeaf(node);
    expect(leaf.kind).toBe("Leaf");
    expect(leaf.vertexAttributes.tryFind("Positions")).toBeDefined();
    expect(leaf.vertexAttributes.tryFind("Colors")).toBeDefined();
  });

  it("<Sg.Tetrahedron/> emits a leaf with positions+normals+color", () => {
    const node = collectSgChildren(<Sg.Tetrahedron Color={new V4f(0.5, 0.5, 0.5, 1)}/>);
    const leaf = unwrapToLeaf(node);
    expect(leaf.vertexAttributes.tryFind("Positions")).toBeDefined();
    expect(leaf.vertexAttributes.tryFind("Normals")).toBeDefined();
    expect(leaf.vertexAttributes.tryFind("Colors")).toBeDefined();
  });

  it("<Sg.Octahedron/> + wire variants emit leaves", () => {
    const tri = unwrapToLeaf(collectSgChildren(<Sg.Octahedron/>));
    const wire = unwrapToLeaf(collectSgChildren(<Sg.WireOctahedron/>));
    expect(tri.kind).toBe("Leaf");
    expect(wire.kind).toBe("Leaf");
  });

  it("<Sg.WireBox/> emits a leaf wrapped in Trafo+Intersectable", () => {
    const node = collectSgChildren(<Sg.WireBox/>);
    expect(["Trafo", "Intersectable"]).toContain(node.kind);
    const leaf = unwrapToLeaf(node);
    expect(leaf.kind).toBe("Leaf");
  });

  it("<Sg.Sphere/> emits a leaf and wires Intersectable.sphere", () => {
    const node = collectSgChildren(<Sg.Sphere radius={2}/>);
    // Trafo wraps the leaf; Intersectable wraps the Trafo.
    expect(["Trafo", "Intersectable"]).toContain(node.kind);
    const leaf = unwrapToLeaf(node);
    expect(leaf.vertexAttributes.tryFind("Colors")).toBeDefined();
  });

  it("<Sg.Cylinder/> + <Sg.Cone/> compile to leaves", () => {
    const cyl = unwrapToLeaf(collectSgChildren(<Sg.Cylinder/>));
    const cone = unwrapToLeaf(collectSgChildren(<Sg.Cone/>));
    expect(cyl.kind).toBe("Leaf");
    expect(cone.kind).toBe("Leaf");
  });

  it("<Sg.FullscreenQuad/> + <Sg.ScreenQuad/> compile to leaves", () => {
    const fs = unwrapToLeaf(collectSgChildren(<Sg.FullscreenQuad/>));
    const sq = unwrapToLeaf(collectSgChildren(<Sg.ScreenQuad z={0.5}/>));
    expect(fs.kind).toBe("Leaf");
    expect(sq.kind).toBe("Leaf");
  });
});

describe("shared geometry caches", () => {
  it("getBoxGeometry returns the same vertex buffers across calls (object identity)", () => {
    const a = getBoxGeometry();
    const b = getBoxGeometry();
    // BufferView is plain (not aval) — compare by identity directly.
    expect(a.vertexAttrs.tryFind("Positions")).toBe(b.vertexAttrs.tryFind("Positions"));
    expect(a.indices).toBe(b.indices);
  });

  it("two Sg.Sphere with the same tessellation share buffers", () => {
    const a = getSphereGeometry(32);
    const b = getSphereGeometry(32);
    expect(a.vertexAttrs.tryFind("Positions")).toBe(b.vertexAttrs.tryFind("Positions"));
  });

  it("different tessellations produce different cached geometries", () => {
    const a = getSphereGeometry(16);
    const b = getSphereGeometry(32);
    expect(a.vertexAttrs.tryFind("Positions")).not.toBe(b.vertexAttrs.tryFind("Positions"));
  });

  it("cylinder cache keyed by tessellation", () => {
    expect(getCylinderGeometry(8).vertexAttrs.tryFind("Positions"))
      .not.toBe(getCylinderGeometry(16).vertexAttrs.tryFind("Positions"));
  });
});

// Where a primitive ends up: the bounds of the shared `[0,1]³` cube
// under the trafos between the node and its leaf.
function placedBounds(node: import("../src/scene/index.js").SgNode): { min: V3d; max: V3d } {
  const trafos: import("@aardworx/wombat.base").Trafo3d[] = [];
  let n = node;
  while (n.kind !== "Leaf") {
    if (n.kind === "Trafo") {
      const vs = Array.isArray(n.value) ? n.value : [n.value];
      for (const v of vs) trafos.push(AVal.force(v as never));
    }
    n = (n as unknown as { child: never }).child;
  }
  let mn = new V3d(Infinity, Infinity, Infinity), mx = new V3d(-Infinity, -Infinity, -Infinity);
  for (const c of [[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
    let p = new V3d(c[0]!, c[1]!, c[2]!);
    for (let i = trafos.length - 1; i >= 0; i--) p = trafos[i]!.forward.transformPos(p);
    mn = new V3d(Math.min(mn.x, p.x), Math.min(mn.y, p.y), Math.min(mn.z, p.z));
    mx = new V3d(Math.max(mx.x, p.x), Math.max(mx.y, p.y), Math.max(mx.z, p.z));
  }
  return { min: mn, max: mx };
}
function expectBounds(b: { min: V3d; max: V3d }, min: number[], max: number[]): void {
  expect([b.min.x, b.min.y, b.min.z]).toEqual(min);
  expect([b.max.x, b.max.y, b.max.z]).toEqual(max);
}
function intersectableOf(node: import("../src/scene/index.js").SgNode): unknown {
  let n = node;
  while (n.kind !== "Intersectable") n = (n as unknown as { child: never }).child;
  return n;
}

describe("box placement", () => {
  for (const [name, C] of [["Box", Sg.Box], ["WireBox", Sg.WireBox]] as const) {
    it(`Sg.${name} with size only is centred with those edge lengths`, () => {
      const node = collectSgChildren(<C size={new V3d(2, 4, 6)}/>);
      expectBounds(placedBounds(node), [-1, -2, -3], [1, 2, 3]);
      expect(JSON.stringify(intersectableOf(node))).toBe(JSON.stringify(intersectableOf(
        collectSgChildren(<C box={Box3d.fromMinMax(new V3d(-1, -2, -3), new V3d(1, 2, 3))}/>))));
    });
    it(`Sg.${name} with a Box3d fills that box`, () => {
      const node = collectSgChildren(<C box={Box3d.fromMinMax(new V3d(1, 2, 3), new V3d(4, 8, 5))}/>);
      expectBounds(placedBounds(node), [1, 2, 3], [4, 8, 5]);
    });
    it(`Sg.${name} without arguments is the unit cube`, () => {
      expectBounds(placedBounds(collectSgChildren(<C/>)), [0, 0, 0], [1, 1, 1]);
    });
  }
  it("sized boxes share the positions buffer", () => {
    const a = unwrapToLeaf(collectSgChildren(<Sg.Box size={new V3d(2, 4, 6)}/>));
    expect(a.vertexAttributes.tryFind("Positions")).toBe(getBoxGeometry().vertexAttrs.tryFind("Positions"));
  });
});

describe("auto-Intersectable", () => {
  it("Sg.Box default size wires Box3d intersectable", () => {
    const node = collectSgChildren(<Sg.Box/>);
    expect(node.kind).toBe("Intersectable");
  });

  it("Sg.Box with explicit `box` wires the supplied Box3d", () => {
    const b = Box3d.fromMinMax(new V3d(0, 0, 0), new V3d(2, 2, 2));
    const node = collectSgChildren(<Sg.Box box={b}/>);
    // Wraps Trafo(scale+translate) + Intersectable around the leaf.
    let foundIntersectable = false;
    let n: import("../src/scene/index.js").SgNode | undefined = node;
    while (n !== undefined) {
      if (n.kind === "Intersectable") foundIntersectable = true;
      if ("child" in n && n.child !== undefined) n = n.child as never;
      else break;
    }
    expect(foundIntersectable).toBe(true);
  });

  it("Sg.Sphere wires Intersectable.sphere", () => {
    const node = collectSgChildren(<Sg.Sphere radius={1.5}/>);
    let foundIntersectable = false;
    let n: import("../src/scene/index.js").SgNode | undefined = node;
    while (n !== undefined) {
      if (n.kind === "Intersectable") foundIntersectable = true;
      if ("child" in n && n.child !== undefined) n = n.child as never;
      else break;
    }
    expect(foundIntersectable).toBe(true);
  });
});

describe("colorAval", () => {
  it("returns a stride-0 BufferView with the colour bytes", () => {
    const view = colorAval(new V4f(0.25, 0.5, 0.75, 1.0));
    // BufferView is plain. Tight 16-byte buffer; broadcast carried by
    // singleValue. Stride defaults from elementType (16 bytes for v4f).
    expect(view.elementType.name).toBe("v4f");
    expect(view.singleValue).toBeDefined();
    const ib = AVal.force(view.buffer);
    if (ib.kind !== "host") throw new Error("expected host buffer");
    const ab = ib.data instanceof ArrayBuffer
      ? ib.data : (ib.data.buffer as ArrayBuffer);
    const f = new Float32Array(ab,
      ib.data instanceof ArrayBuffer ? 0 : ib.data.byteOffset, 4);
    expect(f[0]).toBeCloseTo(0.25, 6);
    expect(f[1]).toBeCloseTo(0.5, 6);
    expect(f[2]).toBeCloseTo(0.75, 6);
    expect(f[3]).toBeCloseTo(1.0, 6);
  });

  it("ticks when the source cval ticks — buffer bytes change", () => {
    const cv = cval(new V4f(0, 0, 0, 1));
    const view = colorAval(cv);
    const ib1 = AVal.force(view.buffer);
    if (ib1.kind !== "host") throw new Error("expected host");
    const ab1 = ib1.data instanceof ArrayBuffer
      ? ib1.data : (ib1.data.buffer as ArrayBuffer);
    const f1 = new Float32Array(ab1,
      ib1.data instanceof ArrayBuffer ? 0 : ib1.data.byteOffset, 4);
    expect(f1[0]).toBeCloseTo(0, 6);
    transact(() => { cv.value = new V4f(1, 0, 0, 1); });
    const ib2 = AVal.force(view.buffer);
    if (ib2.kind !== "host") throw new Error("expected host");
    const ab2 = ib2.data instanceof ArrayBuffer
      ? ib2.data : (ib2.data.buffer as ArrayBuffer);
    const f2 = new Float32Array(ab2,
      ib2.data instanceof ArrayBuffer ? 0 : ib2.data.byteOffset, 4);
    expect(f2[0]).toBeCloseTo(1, 6);
  });
});
