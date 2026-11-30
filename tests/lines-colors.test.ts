// `Sg.Lines` / `Sg.Points` with `colors`: one more instance attribute on
// the same single draw. Without `colors` the node is what it was.
import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, cval, transact } from "@aardworx/wombat.adaptive";
import { V3d, V4f } from "@aardworx/wombat.base";
import type { RenderObject } from "@aardworx/wombat.rendering/core";
import { isHeapEligible } from "@aardworx/wombat.rendering/runtime";

import { Sg } from "../src/scene/index.js";
import { leavesOf } from "./leavesTestUtil.js";
import { instanceColors } from "../src/scene/lines.js";

const red = new V4f(1, 0, 0, 1), green = new V4f(0, 1, 0, 1);
const pts = [new V3d(0, 0, 0), new V3d(1, 0, 0), new V3d(0, 1, 0), new V3d(1, 1, 0)];
const floats = (ro: RenderObject, name: string): Float32Array => {
  const view = ro.instanceAttributes!.tryGet(name)!;
  const buf = view.buffer.getValue(AdaptiveToken.top) as unknown as { data: ArrayBuffer | ArrayBufferView };
  const d = buf.data;
  return d instanceof Float32Array ? d : new Float32Array(d as ArrayBuffer);
};

describe("instanceColors", () => {
  it("is one rgba quadruple per instance, white past the list's end, cut at the count", () => {
    expect([...instanceColors([red], 2)]).toEqual([1, 0, 0, 1, 1, 1, 1, 1]);
    expect([...instanceColors([red, green, red], 2)]).toEqual([1, 0, 0, 1, 0, 1, 0, 1]);
    expect(instanceColors([], 0).length).toBe(0);
  });
});

describe("Sg.Lines colors", () => {
  it("adds a per-segment instance attribute to the one draw and drops the colour uniform", () => {
    const [ro, ...rest] = leavesOf(Sg.Lines({ lines: pts, colors: [red, green] }));
    expect(rest.length).toBe(0);
    expect(ro!.instanceAttributes!.tryGet("a_color")).toBeDefined();
    expect([...floats(ro!, "a_color")]).toEqual([1, 0, 0, 1, 0, 1, 0, 1]);
    expect(ro!.uniforms.tryGet("ScreenColor")).toBeUndefined();
    const draw = AVal.force(ro!.drawCall as never) as { instanceCount: number };
    expect(draw.instanceCount).toBe(2);
    expect(AVal.force(isHeapEligible(ro!))).toBe(true);
  });

  it("without colors: no such attribute, the colour uniform, another effect", () => {
    const [plain] = leavesOf(Sg.Lines({ lines: pts, Color: red }));
    const [colored] = leavesOf(Sg.Lines({ lines: pts, colors: [red, green] }));
    expect(plain!.instanceAttributes!.tryGet("a_color")).toBeUndefined();
    expect(plain!.uniforms.tryGet("ScreenColor")).toBeDefined();
    expect(plain!.effect.id).not.toBe(colored!.effect.id);
    expect(AVal.force(isHeapEligible(plain!))).toBe(true);
  });

  it("follows adaptive colours and an adaptive segment count", () => {
    const lines = cval<ReadonlyArray<V3d>>(pts.slice(0, 2));
    const colors = cval<ReadonlyArray<V4f>>([red]);
    const [ro] = leavesOf(Sg.Lines({ lines, colors }));
    expect([...floats(ro!, "a_color")]).toEqual([1, 0, 0, 1]);
    transact(() => { colors.value = [green]; });
    expect([...floats(ro!, "a_color")]).toEqual([0, 1, 0, 1]);
    transact(() => { lines.value = pts; });
    expect([...floats(ro!, "a_color")]).toEqual([0, 1, 0, 1, 1, 1, 1, 1]);
  });
});

describe("Sg.Points colors", () => {
  it("is one colour per point on the one draw", () => {
    const [ro, ...rest] = leavesOf(Sg.Points({ points: pts.slice(0, 2), colors: [red, green] }));
    expect(rest.length).toBe(0);
    expect([...floats(ro!, "a_color")]).toEqual([1, 0, 0, 1, 0, 1, 0, 1]);
    expect(ro!.uniforms.tryGet("ScreenColor")).toBeUndefined();
  });
});
