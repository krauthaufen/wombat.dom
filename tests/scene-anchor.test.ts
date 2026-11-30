// `<Sg Billboard>` / `<Sg PixelScale>`: what the scope makes of the state and
// of the leaves under it. (Pixels: tests-browser/anchor.browser.test.ts.)
import { afterEach, describe, expect, it, vi } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact } from "@aardworx/wombat.adaptive";
import { Box3d, Intersectable, Trafo3d, V3d } from "@aardworx/wombat.base";
import { stage, type Effect } from "@aardworx/wombat.shader";
import { parseShader, type EntryRequest } from "@aardworx/wombat.shader/frontend";
import { Tf32, Vec, type Type } from "@aardworx/wombat.shader/ir";
import { IBuffer, ElementType } from "@aardworx/wombat.rendering/core";
import type { BufferView, DrawCall, RenderObject } from "@aardworx/wombat.rendering/core";
import { anchoredTrafoRules, isDerivedRule, isHeapEligible } from "@aardworx/wombat.rendering/runtime";

import { Sg } from "../src/scene/index.js";
import { TraversalState } from "../src/scene/traversalState.js";
import { sceneEfficiency } from "../src/scene/template.js";
import { leavesOf } from "./leavesTestUtil.js";

const Tvec4f: Type = Vec(Tf32, 4);
const effect: Effect = stage(parseShader({
  source: `
    function vsMain(input: { Positions: V4f }): { gl_Position: V4f } {
      return { gl_Position: input.Positions };
    }
    function fsMain(input: {}): { Color: V4f } {
      return { Color: new V4f(1.0, 1.0, 1.0, 1.0) };
    }
  `,
  entries: [
    {
      name: "vsMain", stage: "vertex",
      inputs: [{ name: "Positions", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [{ name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] }],
    },
    { name: "fsMain", stage: "fragment", inputs: [], outputs: [{ name: "Color", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }] },
  ] as EntryRequest[],
}));
const quad = (): ReturnType<typeof Sg.shader> => Sg.shader(effect, Sg.leaf({
  vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", {
    buffer: AVal.constant(IBuffer.fromHost(new Float32Array(18))), elementType: ElementType.V3f,
  }),
  drawCall: AVal.constant<DrawCall>({ kind: "non-indexed", vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }),
}));
const ruleOf = (ro: RenderObject, name: string): unknown => (ro.uniforms as { tryGetRule?(n: string): unknown }).tryGetRule?.(name);
const value = <T>(ro: RenderObject, name: string): T => (ro.uniforms.tryGet(name) as { getValue(t: AdaptiveToken): T }).getValue(AdaptiveToken.top);
const at = Trafo3d.translation(new V3d(5, 6, 7));
const inner = Trafo3d.translation(new V3d(0, 1, 0));

afterEach(() => { vi.restoreAllMocks(); });

describe("Billboard / PixelScale scope", () => {
  it("without a scope: no rules, the model chain as ever", () => {
    const [ro] = leavesOf(Sg({ Trafo: at, children: [quad()] } as never));
    expect(ruleOf(ro!, "ModelViewTrafo")).toBeUndefined();
    expect(ro!.modelChain?.length).toBe(1);
    expect(isDerivedRule(ro!.uniforms.tryGet("ModelViewTrafo"))).toBe(false);
  });

  it("the three kinds: Billboard, PixelScale, both", () => {
    const kinds = [
      [{ Billboard: true }, "face"], [{ PixelScale: 12 }, "pixel"], [{ Billboard: true, PixelScale: 12 }, "facePixel"],
    ] as const;
    for (const [props, kind] of kinds) {
      const [ro] = leavesOf(Sg({ Trafo: at, ...props, children: [quad()] } as never));
      for (const [name, r] of anchoredTrafoRules(kind)) {
        // the SAME rule objects for every leaf, on both ways the renderer asks
        expect(ruleOf(ro!, name)).toBe(r);
        expect(ro!.uniforms.tryGet(name)).toBe(r);
      }
      // camera trafos are not the scope's business
      expect(ruleOf(ro!, "ViewProjTrafo")).toBeUndefined();
      expect(ruleOf(ro!, "ViewTrafo")).toBeUndefined();
      expect(AVal.force(isHeapEligible(ro!))).toBe(true);
    }
    expect(Sg({ Billboard: false, children: [quad()] } as never)).toEqual(Sg({ children: [quad()] } as never));
  });

  it("a leaf under a uniform scope of its own still gets the rules", () => {
    const [ro] = leavesOf(Sg({ Billboard: true, children: [Sg({ Uniform: { Tint: AVal.constant(1) }, children: [quad()] } as never)] } as never));
    expect(ruleOf(ro!, "ModelViewTrafo")).toBe(anchoredTrafoRules("face").get("ModelViewTrafo"));
    expect(ro!.uniforms.tryGet("Tint")).toBeDefined();
  });

  it("the trafo above is the anchor, the trafos inside start again, and no chain goes to the heap", () => {
    const [ro] = leavesOf(Sg({ Trafo: at, Billboard: true, children: [Sg.trafo(inner, quad())] } as never));
    expect(value<Trafo3d>(ro!, "BillboardAnchor").forward.transformPos(new V3d(0, 0, 0))).toEqual(new V3d(5, 6, 7));
    expect(value<Trafo3d>(ro!, "BillboardInner").forward.transformPos(new V3d(0, 0, 0))).toEqual(new V3d(0, 1, 0));
    expect(ro!.modelChain).toBeUndefined();
    // world size: no scale leaf
    expect(ro!.uniforms.tryGet("BillboardScale")).toBeUndefined();
    // direct children share ONE identity for the inside
    const [a, b] = leavesOf(Sg({ Trafo: at, Billboard: true, children: [quad(), quad()] } as never));
    expect(a!.uniforms.tryGet("BillboardInner")).toBe(b!.uniforms.tryGet("BillboardInner"));
    expect(a!.uniforms.tryGet("BillboardAnchor")).toBe(b!.uniforms.tryGet("BillboardAnchor"));
  });

  it("the pixel size is 2 n / viewport height as a scaling, shared per size and following both", () => {
    const viewport = cval({ width: 800, height: 600 });
    const state = TraversalState.empty.withViewport(viewport);
    const px = cval(30);
    const a = state.pushAnchor(true, AVal.constant(12)), b = state.pushTrafo(at).pushAnchor(false, AVal.constant(12));
    const c = state.pushAnchor(true, px);
    const k = (s: TraversalState): number => (s.tryGet("BillboardScale") as { getValue(t: AdaptiveToken): Trafo3d }).getValue(AdaptiveToken.top).forward.M00;
    expect(k(a)).toBeCloseTo(24 / 600, 12);
    expect(a.tryGet("BillboardScale")).toBe(b.tryGet("BillboardScale"));
    expect(k(c)).toBeCloseTo(60 / 600, 12);
    transact(() => { px.value = 15; viewport.value = { width: 800, height: 300 }; });
    expect(k(c)).toBeCloseTo(30 / 300, 12);
    expect(k(a)).toBeCloseTo(24 / 300, 12);
  });

  it("scopes inside one another add up; the anchor stays the outer one's", () => {
    const s = TraversalState.empty.pushTrafo(at).pushAnchor(true, undefined).pushTrafo(inner).pushAnchor(false, AVal.constant(8));
    expect(s.anchor!.kind).toBe("facePixel");
    expect(AVal.force(s.anchor!.outer()).forward.transformPos(new V3d(0, 0, 0))).toEqual(new V3d(5, 6, 7));
    expect(TraversalState.empty.pushAnchor(false, AVal.constant(8)).pushAnchor(true, undefined).anchor!.kind).toBe("facePixel");
    expect(TraversalState.empty.pushAnchor(false, AVal.constant(8)).pushAnchor(false, AVal.constant(9)).anchor!.kind).toBe("pixel");
  });

  it("the state's model under the scope is the turned local-to-world trafo, following the camera", () => {
    const eye = cval(new V3d(5, 6, 17));
    const view = eye.map((e) => Trafo3d.viewTrafoRH(e, new V3d(0, 1, 0), new V3d(5, 6, 7).sub(e).normalize()));
    const proj = Trafo3d.perspectiveProjectionRH(-0.1, 0.1, -0.1, 0.1, 0.1, 100);
    const s = TraversalState.empty.withViewport(AVal.constant({ width: 400, height: 400 })).withCamera(view, AVal.constant(proj))
      .pushTrafo(Trafo3d.rotation(new V3d(0, 1, 0), 1.1).mul(at)).pushAnchor(true, AVal.constant(20));
    const m = s.modelLazy()();
    const axis = (): V3d => AVal.force(m).forward.transformPos(new V3d(1, 0, 0)).sub(new V3d(5, 6, 7));
    // seen along -z from 10 away: +x is world +x, and 20 px are 20 * 10 / 200 units
    expect(axis().distance(new V3d(1, 0, 0))).toBeLessThan(1e-9);
    // seen along -x: +x is the camera's right, world -z... and the distance is the same
    transact(() => { eye.value = new V3d(15, 6, 7); });
    expect(axis().distance(new V3d(0, 0, -1))).toBeLessThan(1e-9);
    // the inverse is its inverse
    const t = AVal.force(m);
    expect(t.backward.transformPos(t.forward.transformPos(new V3d(0.3, -0.2, 0.5))).distance(new V3d(0.3, -0.2, 0.5))).toBeLessThan(1e-9);
  });

  it("an Intersectable under the scope is not handed to the ray cast, and says so once", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const scopes: { intersectable?: unknown }[] = [];
    const registry = { acquire: (scope: { intersectable?: unknown }) => { scopes.push(scope); return scopes.length; }, release: () => {} };
    const box = Intersectable.box(Box3d.fromMinMax(new V3d(-1, -1, -1), new V3d(1, 1, 1)));
    const scene = (anchored: boolean) => Sg({ ...(anchored ? { Billboard: true } : {}), Intersectable: box, OnClick: () => {}, children: [quad()] } as never);
    leavesOf(scene(false), { picking: { registry } } as never);
    expect(scopes[0]!.intersectable).toBeDefined();
    expect(warn).not.toHaveBeenCalled();
    leavesOf(scene(true), { picking: { registry } } as never);
    leavesOf(scene(true), { picking: { registry } } as never);
    expect(scopes[1]!.intersectable).toBeUndefined();
    expect(scopes[2]!.intersectable).toBeUndefined();
    expect(warn.mock.calls.filter((c) => String(c[0]).includes("Intersectable inside a Billboard"))).toHaveLength(1);
  });

  it("the intersectable a primitive attaches by itself is dropped under the scope without a word", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const scopes: { intersectable?: unknown }[] = [];
    const registry = { acquire: (scope: { intersectable?: unknown }) => { scopes.push(scope); return scopes.length; }, release: () => {} };
    leavesOf(Sg({ OnClick: () => {}, Shader: effect, children: [Sg.Box({})] } as never), { picking: { registry } } as never);
    leavesOf(Sg({ PixelScale: 10, OnClick: () => {}, Shader: effect, children: [Sg.Box({})] } as never), { picking: { registry } } as never);
    expect(scopes[0]!.intersectable).toBeDefined();
    expect(scopes[1]!.intersectable).toBeUndefined();
    expect(warn.mock.calls.filter((c) => String(c[0]).includes("Intersectable inside a Billboard"))).toHaveLength(0);
  });

  it("Sg.Instanced under the scope is refused", () => {
    const scene = Sg({ Billboard: true, children: [Sg.instanced({ count: 2, attributes: HashMap.empty<string, BufferView>() })(quad())] } as never);
    expect(() => leavesOf(scene)).toThrow(/Sg\.Instanced inside a Billboard/);
  });

  it("children of a collection under (or holding) the scope are lowered one by one, not as rows", () => {
    const before = sceneEfficiency().bails.find((b) => b.reason === "anchored-scope")?.count ?? 0;
    const under = leavesOf(Sg({ Billboard: true, children: [Sg.unordered([Sg.trafo(at, quad()), Sg.trafo(inner, quad())])] } as never));
    const holding = leavesOf(Sg.unordered([Sg({ Trafo: at, PixelScale: 9, children: [quad()] } as never), Sg({ Trafo: inner, PixelScale: 9, children: [quad()] } as never)]));
    for (const ro of [...under, ...holding]) expect(ruleOf(ro, "ModelViewProjTrafo")).toBeDefined();
    expect(under.length + holding.length).toBe(4);
    expect((sceneEfficiency().bails.find((b) => b.reason === "anchored-scope")?.count ?? 0) - before).toBe(4);
  });
});
