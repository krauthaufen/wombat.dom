// `Sg.Text` with `billboard` / `pixelSize`: another effect that places the
// text in the vertex stage, a `TextPixelSize` uniform, and the alignment in
// the instance offsets instead of the model trafo. Without them the node is
// what it was.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
// @ts-expect-error no type declarations in this package
import * as opentype from "opentype.js";
import { AVal, AdaptiveToken, cval, transact } from "@aardworx/wombat.adaptive";
import { V3d, V4f, Trafo3d } from "@aardworx/wombat.base";
import { Font } from "@aardworx/wombat.base/font";
import type { RenderObject } from "@aardworx/wombat.rendering/core";
import { isHeapEligible } from "@aardworx/wombat.rendering/runtime";

import { Sg } from "../src/scene/index.js";
import { leavesOf } from "./leavesTestUtil.js";

// opentype.js is CommonJS: under node its functions are on the default
// export, where wombat.base's `import * as opentype` (`Font.parse`) does not
// look. So parse here and hand the result to the wrapper.
const bytes = readFileSync(resolve(process.cwd(), "examples/path-rendering/src/lato.ttf"));
const parse: (b: ArrayBuffer) => unknown = (opentype.default ?? opentype).parse;
const font = new (Font as unknown as new (raw: unknown) => Font)(
  parse(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer));

const uniform = (ro: RenderObject, name: string): unknown => {
  const u = ro.uniforms.tryGet(name);
  return u === undefined ? undefined : u.getValue(AdaptiveToken.top);
};
const model = (ro: RenderObject): Trafo3d => uniform(ro, "ModelTrafo") as Trafo3d;
const originOf = (ro: RenderObject): V3d => model(ro).forward.transformPos(new V3d(0, 0, 0));
const offsets = (ro: RenderObject): Float32Array => {
  const d = (ro.instanceAttributes!.tryGet("a_instOffset")!.buffer.getValue(AdaptiveToken.top) as unknown as { data: ArrayBuffer | ArrayBufferView }).data;
  return d instanceof Float32Array ? d : new Float32Array(d as ArrayBuffer);
};
const at = Trafo3d.translation(new V3d(5, 6, 7));

for (const aa of ["none", "alpha-blending"] as const) {
  describe(`Sg.Text facing the camera (aa ${aa})`, () => {
    it("plain text: no TextPixelSize, alignment in the model trafo", () => {
      const [ro] = leavesOf(Sg.Text({ font, text: "I", aa, Trafo: at }));
      expect(uniform(ro!, "TextPixelSize")).toBeUndefined();
      expect(originOf(ro!).x).toBeGreaterThan(5.01);
    });

    it("billboard: another effect, size in world units, the anchor is the node's origin", () => {
      const [plain] = leavesOf(Sg.Text({ font, text: "I", aa, Trafo: at }));
      const [ro] = leavesOf(Sg.Text({ font, text: "I", aa, Trafo: at, billboard: true }));
      expect(ro!.effect.id).not.toBe(plain!.effect.id);
      expect(uniform(ro!, "TextPixelSize")).toBe(0);
      const o = originOf(ro!);
      expect([o.x, o.y, o.z]).toEqual([5, 6, 7]);
      // left-aligned: the glyph's centre is right of the anchor, in the offsets
      expect(offsets(ro!)[0]).toBeGreaterThan(0.01);
      expect(offsets(plain!)[0]).toBeCloseTo(0, 6);
      expect(AVal.force(isHeapEligible(plain!))).toBe(true);
      expect(AVal.force(isHeapEligible(ro!))).toBe(true);
    });

    it("pixelSize implies facing and is a uniform that follows its aval", () => {
      const size = cval(16);
      const [ro] = leavesOf(Sg.Text({ font, text: "I", aa, Trafo: at, pixelSize: size, align: "center" }));
      const [bill] = leavesOf(Sg.Text({ font, text: "I", aa, billboard: true }));
      expect(ro!.effect.id).toBe(bill!.effect.id);
      expect(uniform(ro!, "TextPixelSize")).toBe(16);
      transact(() => { size.value = 24; });
      expect(uniform(ro!, "TextPixelSize")).toBe(24);
      expect(offsets(ro!)[0]).toBeCloseTo(0, 6);
    });

    it("the background plate faces the camera with the text", () => {
      const plain = leavesOf(Sg.Text({ font, text: "I", aa, background: new V4f(0, 0, 0, 1) }));
      const facing = leavesOf(Sg.Text({ font, text: "I", aa, background: new V4f(0, 0, 0, 1), pixelSize: 16 }));
      expect(facing.length).toBe(2);
      expect(facing[0]!.effect.id).not.toBe(plain[0]!.effect.id);
      expect(uniform(facing[0]!, "TextPixelSize")).toBe(16);
      expect(uniform(facing[1]!, "TextPixelSize")).toBe(16);
      expect(uniform(plain[0]!, "TextPixelSize")).toBeUndefined();
    });

    it("an adaptive billboard swaps the subtree", () => {
      const on = cval(false);
      const scene = Sg.Text({ font, text: "I", aa, billboard: on });
      const before = leavesOf(scene)[0]!;
      transact(() => { on.value = true; });
      const after = leavesOf(scene)[0]!;
      expect(uniform(before, "TextPixelSize")).toBeUndefined();
      expect(uniform(after, "TextPixelSize")).toBe(0);
    });
  });
}
