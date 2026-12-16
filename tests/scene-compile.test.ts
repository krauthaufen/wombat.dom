// M3 — scene → RenderTree lowering. Verifies that:
//   - SgNode kinds map to the expected RenderTree variants;
//   - leaves carry RenderObjects whose uniforms include the
//     auto-injected Model/View/Proj and the user-provided overrides
//     (with user-wins on key conflict);
//   - active gating drops dead leaves;
//   - alist-/aset-/aval-shaped children produce the corresponding
//     delta-driven RenderTree node;
//   - effect resolution falls back through `defaultEffect`.
//
// No real GPU here — RenderTree is a pure data structure.

import { __renderCommands, __basePassTree } from "../src/scene/compile.js";
import { describe, expect, it } from "vitest";
import { AList, AVal, HashMap, cval, transact, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V2i, V3d } from "@aardworx/wombat.base";
import type {
  BufferView, DrawCall, Effect, IFramebuffer, RenderTree,
} from "@aardworx/wombat.rendering/core";
import { ElementType, RenderTree as RenderTreeNs } from "@aardworx/wombat.rendering/core";

import {
  Sg, TraversalState, compileScene, idleRegistration,
  type SgLeaf, type SgNode,
} from "../src/scene/index.js";
import { LoweringScope } from "../src/scene/lifetime.js";

// ---------------------------------------------------------------------------
// Fakes — leaf + framebuffer + effect placeholders. None of the
// rendering machinery needs to inspect them at this layer.
// ---------------------------------------------------------------------------

const fbo: ReturnType<typeof AVal.constant<IFramebuffer>> = AVal.constant({} as IFramebuffer);

const dummyDraw: DrawCall = {
  kind: "non-indexed",
  vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0,
};

const dummyView: BufferView = {
  buffer: AVal.constant({ kind: "host", data: new Float32Array(0), sizeBytes: 0  }),
  offset: 0, stride: 12, elementType: ElementType.V3f,
};

function leaf(): SgLeaf {
  return Sg.leaf({
    vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", dummyView),
    drawCall: AVal.constant(dummyDraw),
  });
}

const fakeEffect = { id: "fakeEffect" } as unknown as Effect;
const fakeEffect2 = { id: "fakeEffect2" } as unknown as Effect;

function singleRender(cmds: ReturnType<typeof compileScene>): RenderTree {
  const list = AVal.force(cmds.content);
  // ofList yields a single Render command unless `clear` is set.
  const r = __renderCommands(list.toArray())[0];
  if (r === undefined || r.kind !== "Render") throw new Error("no render command");
  return __basePassTree(r.tree);
}

function getLeafObject(tree: RenderTree): RenderTree extends infer _ ? RenderTree & { kind: "Leaf" } : never {
  if (tree.kind !== "Leaf") throw new Error(`expected Leaf, got ${tree.kind}`);
  return tree as RenderTree & { kind: "Leaf" };
}

// ---------------------------------------------------------------------------
// Lowering basics
// ---------------------------------------------------------------------------

describe("compileScene — lowering basics", () => {
  it("Empty SG → Empty RenderTree", () => {
    const cmds = compileScene(Sg.empty);
    expect(singleRender(cmds).kind).toBe("Empty");
  });

  it("Leaf without a Shader scope or defaultEffect drops silently", () => {
    const cmds = compileScene(leaf());
    expect(singleRender(cmds).kind).toBe("Empty");
  });

  it("Leaf with defaultEffect builds a RenderObject", () => {
    const cmds = compileScene(leaf(), { defaultEffect: fakeEffect });
    const lt = getLeafObject(singleRender(cmds));
    expect(lt.object.effect).toBe(fakeEffect);
    expect(lt.object.drawCall).toBeDefined();
  });

  it("Shader scope wins over defaultEffect", () => {
    const tree = Sg.shader(fakeEffect2, leaf());
    const cmds = compileScene(tree, { defaultEffect: fakeEffect });
    const lt = getLeafObject(singleRender(cmds));
    expect(lt.object.effect).toBe(fakeEffect2);
  });

  it("Group → OrderedFromList; UnorderedGroup → Unordered[Rows, UnorderedFromSet]", () => {
    const ordered = Sg.shader(fakeEffect, Sg.group([leaf(), leaf()]));
    expect(singleRender(compileScene(ordered)).kind).toBe("OrderedFromList");

    // Row store: an unordered group now emits its RowSet alongside the
    // classic child-set container.
    const unordered = Sg.shader(fakeEffect, Sg.unordered([leaf(), leaf()]));
    const rt = singleRender(compileScene(unordered));
    expect(rt.kind).toBe("Unordered");
    if (rt.kind === "Unordered") {
      expect(rt.children.map((c) => c.kind).sort()).toEqual(["Rows", "UnorderedFromSet"]);
    }
  });

  it("AdaptiveGroup → Adaptive(aval<RenderTree>)", () => {
    const c = cval<SgNode>(leaf());
    const tree = Sg.shader(fakeEffect, Sg.adaptive(c));
    const rt = singleRender(compileScene(tree));
    expect(rt.kind).toBe("Adaptive");
    if (rt.kind === "Adaptive") {
      const inner = AVal.force(rt.tree);
      expect(inner.kind).toBe("Leaf");
      // Swap → empty
      transact(() => { c.value = Sg.empty; });
      expect(AVal.force(rt.tree).kind).toBe("Empty");
    }
  });
});

// ---------------------------------------------------------------------------
// Auto-injected uniforms
// ---------------------------------------------------------------------------

describe("compileScene — auto-injected uniforms", () => {
  it("ModelTrafo / ViewTrafo / ProjTrafo / ViewProjTrafo are injected by default", () => {
    const cmds = compileScene(Sg.shader(fakeEffect, leaf()));
    const lt = getLeafObject(singleRender(cmds));
    for (const k of ["ModelTrafo", "ViewTrafo", "ProjTrafo", "ViewProjTrafo", "ViewportSize"]) {
      expect(lt.object.uniforms.tryGet(k)).toBeDefined();
    }
  });

  it("ViewportSize is the viewport as a V2i (what the uniform packers read)", () => {
    const initialState = TraversalState.empty.withViewport(AVal.constant({ width: 640, height: 480 }));
    const cmds = compileScene(Sg.shader(fakeEffect, leaf()), { initialState });
    const lt = getLeafObject(singleRender(cmds));
    const v = AVal.force(lt.object.uniforms.tryGet("ViewportSize") as aval<V2i>);
    expect([v.x, v.y]).toEqual([640, 480]);
  });

  it("autoUniforms: false suppresses the injection", () => {
    const cmds = compileScene(Sg.shader(fakeEffect, leaf()), { autoUniforms: false });
    const lt = getLeafObject(singleRender(cmds));
    expect(lt.object.uniforms.tryGet("ModelTrafo")).toBeUndefined();
  });

  it("user-provided uniform with the same name overrides the auto-injected one", () => {
    const userTrafo = AVal.constant(Trafo3d.translation(new V3d(99, 0, 0)));
    const tree =
      Sg.shader(
        fakeEffect,
        Sg.uniform({ ModelTrafo: userTrafo }, leaf()),
      );
    const cmds = compileScene(tree);
    const lt = getLeafObject(singleRender(cmds));
    const got = lt.object.uniforms.tryGet("ModelTrafo")!;
    // Sg now passes Trafo3d through unchanged — the runtime UBO
    // packer and §7 derived compute pass both recognise it. The
    // forward row-major translation column is at M03 / M13 / M23.
    const t = AVal.force(got) as Trafo3d;
    expect(t.forward.M03).toBeCloseTo(99, 6);
  });

  it("ModelTrafo reflects accumulated Trafo scopes", () => {
    const tree =
      Sg.shader(
        fakeEffect,
        Sg.trafo(
          Sg.translate(new V3d(1, 0, 0)) as Trafo3d,
          Sg.trafo(Sg.scale(2) as Trafo3d, leaf()),
        ),
      );
    const cmds = compileScene(tree);
    const lt = getLeafObject(singleRender(cmds));
    const model = lt.object.uniforms.tryGet("ModelTrafo")!;
    const t = AVal.force(model) as Trafo3d;
    const m = t.forward;
    // Outer trafo is translate(1,0,0) applied last; inner is scale(2).
    // Combined: scale then translate; tx = 1, sx = sy = sz = 2.
    expect(m.M03).toBeCloseTo(1, 6);
    expect(m.M00).toBeCloseTo(2, 6);
    expect(m.M11).toBeCloseTo(2, 6);
    expect(m.M22).toBeCloseTo(2, 6);
  });
});

// ---------------------------------------------------------------------------
// Active gating
// ---------------------------------------------------------------------------

describe("compileScene — Active gating", () => {
  it("constantly-active leaf passes through as a Leaf", () => {
    const tree = Sg.shader(fakeEffect, Sg.active(AVal.constant(true), leaf()));
    expect(singleRender(compileScene(tree)).kind).toBe("Leaf");
  });

  it("constantly-inactive leaf becomes Empty", () => {
    const tree = Sg.shader(fakeEffect, Sg.active(AVal.constant(false), leaf()));
    expect(singleRender(compileScene(tree)).kind).toBe("Empty");
  });

  it("dynamic active: lowered once, its leaves gated in place by the `active` aval", () => {
    const a = cval(true);
    const tree = Sg.shader(fakeEffect, Sg.active(a, leaf()));
    const rt = singleRender(compileScene(tree));
    // One adaptive node that latches on the first active value; the
    // subtree under it is a plain Leaf carrying the gate.
    expect(rt.kind).toBe("Adaptive");
    if (rt.kind !== "Adaptive") return;
    const inner = AVal.force(rt.tree);
    expect(inner.kind).toBe("Leaf");
    if (inner.kind !== "Leaf") return;
    const active = inner.object.active;
    expect(active).toBe(a);
    transact(() => { a.value = false; });
    expect(AVal.force(active!)).toBe(false);
    // Toggling does not lower again: the same tree, the same object.
    expect(AVal.force(rt.tree)).toBe(inner);
    transact(() => { a.value = true; });
    expect(AVal.force(rt.tree)).toBe(inner);
  });

  it("a subtree inactive from the start is not lowered nor read until first shown", () => {
    const a = cval(false);
    let reads = 0;
    const probe = AVal.custom(() => { reads++; return Trafo3d.identity; });
    const tree = Sg.shader(fakeEffect, Sg.active(a, Sg.trafo(probe, leaf())));
    const rt = singleRender(compileScene(tree));
    expect(rt.kind).toBe("Adaptive");
    if (rt.kind !== "Adaptive") return;
    expect(AVal.force(rt.tree).kind).toBe("Empty");
    expect(reads).toBe(0);
    transact(() => { a.value = true; });
    const shown = AVal.force(rt.tree);
    expect(shown.kind).toBe("Leaf");
    if (shown.kind === "Leaf") AVal.force(shown.object.uniforms.tryGet("ModelTrafo")!);
    expect(reads).toBe(1);
    // Hidden again: kept, gated.
    transact(() => { a.value = false; });
    expect(AVal.force(rt.tree)).toBe(shown);
  });

  it("eager, idle: hidden subtrees are built after the load, in order, once each", () => {
    idleRegistration.runNow(); // nothing of other tests waiting
    const order: number[] = [];
    const as = [0, 1, 2, 3].map(() => cval(false));
    // lowering a subtree runs its delay
    const lowered = as.map((_, i) => Sg.delay(() => { order.push(i); return leaf(); }));
    // (scenes compiled in this order: their subtrees wait in it)
    const kids = as.map((a, i) => singleRender(compileScene(Sg.shader(fakeEffect, Sg.active(a, lowered[i]!, { eager: true })))));
    const built = () => kids.map((k) => k.kind === "Adaptive" ? AVal.force(k.tree).kind : k.kind);
    expect(built()).toEqual(["Empty", "Empty", "Empty", "Empty"]);
    expect(idleRegistration.pending).toBe(4);
    // a show before its turn builds it at once
    transact(() => { as[2]!.value = true; });
    expect(built()).toEqual(["Empty", "Empty", "Leaf", "Empty"]);
    const shown = AVal.force((kids[2] as Extract<RenderTree, { kind: "Adaptive" }>).tree);
    // idle slices: the rest, in order; the shown one not again
    idleRegistration.runNow(1);
    expect(built()).toEqual(["Leaf", "Empty", "Leaf", "Empty"]);
    idleRegistration.runNow();
    expect(built()).toEqual(["Leaf", "Leaf", "Leaf", "Leaf"]);
    expect(idleRegistration.pending).toBe(0);
    expect(AVal.force((kids[2] as Extract<RenderTree, { kind: "Adaptive" }>).tree)).toBe(shown);
    expect(order).toEqual([2, 0, 1, 3]);
    // built hidden: its draws gated by its own flag
    const first = AVal.force((kids[0] as Extract<RenderTree, { kind: "Adaptive" }>).tree);
    expect(first.kind === "Leaf" && AVal.force(first.object.active!)).toBe(false);
  });

  it("eager guarded, idle: one that raises while off is left until shown", () => {
    idleRegistration.runNow();
    const rtNs = RenderTreeNs as unknown as { guarded?: unknown };
    const saved = rtNs.guarded;
    rtNs.guarded = (active: unknown, child: unknown) => ({ kind: "Guarded", active, child });
    try {
      const a = cval(false);
      let valid = false;
      let tries = 0;
      const child = Sg.delay(() => { tries++; if (!valid) throw new Error("not valid while off"); return leaf(); });
      const rt = singleRender(compileScene(Sg.shader(fakeEffect, Sg.active(a, child, { eager: "guarded" })))) as unknown as { kind: string; child: RenderTree };
      expect(rt.kind).toBe("Guarded");
      expect(() => idleRegistration.runNow()).not.toThrow();
      expect(tries).toBe(1);
      if (rt.child.kind !== "Adaptive") throw new Error("adaptive");
      // the renderer's read (under its guard) raises: left out
      expect(() => AVal.force((rt.child as Extract<RenderTree, { kind: "Adaptive" }>).tree)).toThrow();
      // shown, now valid: built
      valid = true;
      transact(() => { a.value = true; });
      expect(AVal.force(rt.child.tree).kind).toBe("Leaf");
    } finally {
      rtNs.guarded = saved;
    }
  });

  it("eager, idle: a lowering disposed before its turn is never built", async () => {
    idleRegistration.runNow();
    let reads = 0;
    const probe = AVal.custom(() => { reads++; return Trafo3d.identity; });
    const lifetime = new LoweringScope();
    const tree = Sg.shader(fakeEffect, Sg.active(cval(false), Sg.trafo(probe, leaf()), { eager: true }));
    compileScene(tree, { lifetime });
    expect(idleRegistration.pending).toBe(1);
    lifetime.dispose();
    expect(idleRegistration.pending).toBe(0);
    idleRegistration.runNow();
    expect(reads).toBe(0);
    await idleRegistration.whenDone();
  });

  it("eager, idle: released in idle time by itself", async () => {
    idleRegistration.runNow();
    const a = cval(false);
    const tree = Sg.shader(fakeEffect, Sg.active(a, leaf(), { eager: true }));
    const rt = singleRender(compileScene(tree));
    expect(rt.kind === "Adaptive" && AVal.force(rt.tree).kind).toBe("Empty");
    await idleRegistration.whenDone();
    expect(rt.kind === "Adaptive" && AVal.force(rt.tree).kind).toBe("Leaf");
  });

  it("eager: a subtree inactive from the start is lowered at once, its leaves registered gated", () => {
    const a = cval(false);
    const tree = Sg.shader(fakeEffect, Sg.active(a, leaf(), { eager: true, idle: false }));
    const rt = singleRender(compileScene(tree));
    // No latch: the leaf itself, handed to the renderer now, off.
    expect(rt.kind).toBe("Leaf");
    if (rt.kind !== "Leaf") return;
    expect(rt.object.active).toBe(a);
    expect(AVal.force(rt.object.active!)).toBe(false);
    transact(() => { a.value = true; });
    expect(AVal.force(rt.object.active!)).toBe(true);
  });

  it("eager guarded: handed to the renderer's guard at once, lowered when it reads it", () => {
    const rtNs = RenderTreeNs as unknown as { guarded?: unknown };
    const saved = rtNs.guarded;
    rtNs.guarded = (active: unknown, child: unknown) => ({ kind: "Guarded", active, child });
    try {
      const a = cval(false);
      let reads = 0;
      const probe = AVal.custom(() => { reads++; return Trafo3d.identity; });
      const tree = Sg.shader(fakeEffect, Sg.active(a, Sg.trafo(probe, leaf()), { eager: "guarded", idle: false }));
      const rt = singleRender(compileScene(tree)) as unknown as { kind: string; active: unknown; child: RenderTree };
      expect(rt.kind).toBe("Guarded");
      expect(rt.active).toBe(a);
      expect(rt.child.kind).toBe("Adaptive");
      if (rt.child.kind !== "Adaptive") return;
      // lowered once the renderer reads it (under its guard), not before
      const inner = AVal.force(rt.child.tree);
      expect(inner.kind).toBe("Leaf");
      if (inner.kind !== "Leaf") return;
      expect(inner.object.active).toBe(a);
      expect(AVal.force(rt.child.tree)).toBe(inner);
      expect(reads).toBe(0);
    } finally {
      rtNs.guarded = saved;
    }
  });

  it("nested Active under a constant true adds no cell; reactive scopes AND-compose", () => {
    const a = cval(true);
    const b = cval(true);
    const once = TraversalState.empty.pushActive(AVal.constant(true)).pushActive(a);
    expect(once.active).toBe(a);
    const both = once.pushActive(b);
    expect(AVal.force(both.active)).toBe(true);
    transact(() => { b.value = false; });
    expect(AVal.force(both.active)).toBe(false);
    const off = TraversalState.empty.pushActive(AVal.constant(false)).pushActive(a);
    expect(off.active.isConstant).toBe(true);
    expect(AVal.force(off.active)).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Children flow + alist deltas
// ---------------------------------------------------------------------------

describe("compileScene — children", () => {
  it("Group with alist children produces a derived alist of RenderTrees", () => {
    const list = AList.ofList<SgNode>([leaf(), leaf()]);
    const tree = Sg.shader(fakeEffect, Sg.group(list));
    const rt = singleRender(compileScene(tree));
    expect(rt.kind).toBe("OrderedFromList");
    if (rt.kind === "OrderedFromList") {
      const arr = AVal.force(rt.children.content).toArray();
      expect(arr).toHaveLength(2);
      for (const child of arr) expect(child.kind).toBe("Leaf");
    }
  });
});

// ---------------------------------------------------------------------------
// Clear command emission
// ---------------------------------------------------------------------------

describe("compileScene — Clear", () => {
  it("emits a Clear command before the passes when `clear` is set", () => {
    const cmds = compileScene(leaf(), {
      defaultEffect: fakeEffect,
      clear: { colors: HashMap.empty() } as never,
    });
    const arr = AVal.force(cmds.content).toArray();
    expect(arr).toHaveLength(2);
    expect(arr[0]!.kind).toBe("Clear");
    expect(arr[1]!.kind).toBe("Passes");
  });

  it("omits Clear when not set", () => {
    const cmds = compileScene(leaf(), { defaultEffect: fakeEffect });
    const arr = AVal.force(cmds.content).toArray();
    expect(arr).toHaveLength(1);
    expect(arr[0]!.kind).toBe("Passes");
  });
});

// ---------------------------------------------------------------------------
// TraversalState immutability after compile
// ---------------------------------------------------------------------------

describe("compileScene — View / Proj / Delay", () => {
  it("View / Proj scopes feed ViewTrafo / ProjTrafo auto-uniforms", () => {
    const v = AVal.constant(Trafo3d.translation(new V3d(0, 0, -5)));
    const p = AVal.constant(Trafo3d.scaling(0.5));
    const tree = Sg.shader(fakeEffect, Sg.view(v, Sg.proj(p, leaf())));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    const view = (AVal.force(lt.object.uniforms.tryGet("ViewTrafo")!) as Trafo3d).forward;
    const proj = (AVal.force(lt.object.uniforms.tryGet("ProjTrafo")!) as Trafo3d).forward;
    // Translate-z(-5): M23 = -5
    expect(view.M23).toBeCloseTo(-5, 6);
    // Uniform scale 0.5: M00 = 0.5
    expect(proj.M00).toBeCloseTo(0.5, 6);
  });

  it("Sg.camera sets both at once", () => {
    const v = AVal.constant(Trafo3d.translation(new V3d(1, 2, 3)));
    const p = AVal.constant(Trafo3d.scaling(2));
    const tree = Sg.shader(fakeEffect, Sg.camera(v, p, leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    const view = (AVal.force(lt.object.uniforms.tryGet("ViewTrafo")!) as Trafo3d).forward;
    const proj = (AVal.force(lt.object.uniforms.tryGet("ProjTrafo")!) as Trafo3d).forward;
    expect(view.M03).toBeCloseTo(1, 6);   // tx
    expect(view.M13).toBeCloseTo(2, 6);   // ty
    expect(view.M23).toBeCloseTo(3, 6);   // tz
    expect(proj.M00).toBeCloseTo(2, 6);   // scale
  });

  it("Sg.delay produces a sub-tree from the accumulated state", () => {
    const tree = Sg.shader(
      fakeEffect,
      Sg.trafo(
        Sg.translate(new V3d(5, 0, 0)) as Trafo3d,
        Sg.delay(state => {
          // Build a leaf only when model.x > 0 — exercises the
          // "decide structure based on traversal" pattern.
          const at = AVal.force(state.model).transform(V3d.zero);
          return at.x > 0 ? leaf() : Sg.empty;
        }),
      ),
    );
    const rt = singleRender(compileScene(tree));
    expect(rt.kind).toBe("Leaf");
  });
});

// ---------------------------------------------------------------------------
// Derived-mode rules — per-axis SG wiring (Phase 5c.3 follow-up)
// ---------------------------------------------------------------------------

describe("compileScene — derived-mode rules per axis", () => {
  // Build a minimal rule per axis. CPU-only (no `gpu` spec) — the
  // wiring path is what we exercise here, not the runtime evaluation.
  const cullRule       = { __derivedModeRule: true, axis: "cull",          evaluate: (_u: unknown, d: "back" | "front" | "none") => d } as const;
  const frontFaceRule  = { __derivedModeRule: true, axis: "frontFace",     evaluate: (_u: unknown, d: "ccw" | "cw")              => d } as const;
  const topologyRule   = { __derivedModeRule: true, axis: "topology",      evaluate: (_u: unknown, d: string)                    => d } as const;
  const depthCmpRule   = { __derivedModeRule: true, axis: "depthCompare",  evaluate: (_u: unknown, d: GPUCompareFunction)        => d } as const;
  const depthWriteRule = { __derivedModeRule: true, axis: "depthWrite",    evaluate: (_u: unknown, d: boolean)                   => d } as const;

  it("CullMode={rule} routes to RO.modeRules.cull", () => {
    const tree = Sg.shader(fakeEffect, Sg.cullMode(cullRule as never)(leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.cull).toMatchObject(cullRule);
    expect(lt.object.modeRules?.frontFace).toBeUndefined();
  });

  it("FrontFace={rule} routes to RO.modeRules.frontFace", () => {
    const tree = Sg.shader(fakeEffect, Sg.frontFace(frontFaceRule as never)(leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.frontFace).toMatchObject(frontFaceRule);
  });

  it("Mode={rule} routes to RO.modeRules.topology", () => {
    const tree = Sg.shader(fakeEffect, Sg.mode(topologyRule as never)(leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.topology).toMatchObject(topologyRule);
  });

  it("DepthTest={rule} routes to RO.modeRules.depthCompare", () => {
    const tree = Sg.shader(fakeEffect, Sg.depthTest(depthCmpRule as never)(leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.depthCompare).toMatchObject(depthCmpRule);
  });

  it("DepthMask={rule} routes to RO.modeRules.depthWrite", () => {
    const tree = Sg.shader(fakeEffect, Sg.depthMask(depthWriteRule as never)(leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.depthWrite).toMatchObject(depthWriteRule);
  });

  it("stacking multiple rule scopes lands all on modeRules", () => {
    const inner = Sg.depthTest(depthCmpRule as never)(leaf());
    const mid   = Sg.frontFace(frontFaceRule as never)(inner);
    const outer = Sg.cullMode(cullRule as never)(mid);
    const tree  = Sg.shader(fakeEffect, outer);
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.cull).toMatchObject(cullRule);
    expect(lt.object.modeRules?.frontFace).toMatchObject(frontFaceRule);
    expect(lt.object.modeRules?.depthCompare).toMatchObject(depthCmpRule);
  });

  it("an aval value (no rule) leaves modeRules undefined for that axis", () => {
    const tree = Sg.shader(fakeEffect, Sg.cullMode(AVal.constant<"back" | "front" | "none">("back"))(leaf()));
    const lt = getLeafObject(singleRender(compileScene(tree)));
    expect(lt.object.modeRules?.cull).toBeUndefined();
  });
});

describe("compileScene — non-mutating", () => {
  it("supplied initialState is not mutated", () => {
    const before = TraversalState.empty;
    const tree = Sg.shader(fakeEffect, Sg.trafo(Sg.translate(new V3d(7, 0, 0)) as Trafo3d, leaf()));
    compileScene(tree, { initialState: before });
    expect(AVal.force(before.model)).toBe(Trafo3d.identity);
    expect(before.shader).toBeUndefined();
  });
});
