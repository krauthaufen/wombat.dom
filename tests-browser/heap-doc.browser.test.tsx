// The code of docs/heap.md, on a real GPU: one leaf per thing with its own
// trafo, uniform and handler; a colour changed and a thing added later; and
// the same scene fed from a uniform column.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cset, cval, markOutdated, transact } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V3f, V4f } from "@aardworx/wombat.base";
import { effect, fragment, vertex } from "@aardworx/wombat.shader";
import { uniform } from "@aardworx/wombat.shader/uniforms";
import { uniformColumn } from "@aardworx/wombat.rendering/core";
import { allocateFramebuffer, createFramebufferSignature, readTextureRegion } from "@aardworx/wombat.rendering/resources";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

import { Sg, TraversalState, compileScene, type SgNode } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";

declare module "@aardworx/wombat.shader/uniforms" {
  interface UniformScope { readonly Tint: V4f }
}

// ── docs/heap.md: the pattern ────────────────────────────────────────
interface Thing { id: number; pos: cval<V3d>; tint: cval<V4f> }

const shader = effect(
  vertex((v: { Positions: V4f; Normals: V3f }) => ({
    gl_Position: uniform.ModelViewProjTrafo.mul(v.Positions),   // nobody supplies it
    Normals: v.Normals,
  })),
  fragment((_v: { Normals: V3f }) => ({ Colors: uniform.Tint })),
);

const clicked: number[] = [];
const thingNode = (t: Thing): SgNode => (
  <Sg
    Trafo={t.pos.map((p) => Trafo3d.translation(p))}
    Uniform={{ Tint: t.tint }}
    OnClick={() => { clicked.push(t.id); }}
  >
    <Sg.Box />
  </Sg>
) as SgNode;

const sceneOf = (things: { map<B>(f: (t: Thing) => B): unknown }): SgNode => (
  <Sg Shader={shader} CullMode="none">
    {things.map(thingNode)}
  </Sg>
) as SgNode;
// ─────────────────────────────────────────────────────────────────────

const W = 240, H = 240;                       // 40 pixels per unit
const proj = Trafo3d.orthoProjectionRH(-3, 3, -3, 3, 0.1, 100);
const view = Trafo3d.viewTrafoRH(new V3d(0, 0, 10), new V3d(0, 1, 0), new V3d(0, 0, -1));
const red = new V4f(1, 0, 0, 1), green = new V4f(0, 1, 0, 1), blue = new V4f(0, 0, 1, 1), white = new V4f(1, 1, 1, 1);

async function stage(scene: SgNode) {
  const device = await requestRealDevice();
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  const runtime = new Runtime({ device });
  const signature = createFramebufferSignature({ colors: { Colors: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const fbo = allocateFramebuffer(device, signature, AVal.constant({ width: W, height: H }), { extraUsage: GPUTextureUsage.COPY_SRC });
  fbo.acquire();
  const clear = { colors: HashMap.empty<string, V4f>().add("Colors", new V4f(0, 0, 0, 0)), depth: 1 };
  const initial = TraversalState.empty.withViewport(AVal.constant({ width: W, height: H })).withCamera(AVal.constant(view), AVal.constant(proj));
  const task = runtime.compile(signature, compileScene(scene as never, { clear, initialState: initial }));
  return {
    /** Colour at the centre of the unit box whose corner is at world x. */
    async colours(...xs: number[]): Promise<number[][]> {
      task.run(fbo.getValue(AdaptiveToken.top) as never, AdaptiveToken.top);
      await device.queue.onSubmittedWorkDone();
      const tex = fbo.getValue(AdaptiveToken.top).colorTextures!.tryFind("Colors")!;
      const img = new Uint8Array(await readTextureRegion(device, tex, { origin: [0, 0], size: [W, H] }));
      expect(errors).toEqual([]);
      return xs.map((x) => { const px = Math.floor((x + 0.5 + 3) * 40), py = Math.floor((3 - 0.5) * 40), i = (py * W + px) * 4; return [img[i]!, img[i + 1]!, img[i + 2]!, img[i + 3]!]; });
    },
    dispose() { task.dispose(); device.destroy(); },
  };
}
const R = [255, 0, 0, 255], G = [0, 255, 0, 255], B = [0, 0, 255, 255], Wh = [255, 255, 255, 255], none = [0, 0, 0, 0];

describe("docs/heap.md", () => {
  it("one leaf per thing: own colours, one changed, one added, one removed", async () => {
    const mk = (id: number, x: number, c: V4f): Thing => ({ id, pos: cval(new V3d(x, 0, 0)), tint: cval(c) });
    const a = mk(0, -2.5, red), b = mk(1, -0.5, green);
    const things = cset<Thing>([a, b]);
    const s = await stage(sceneOf(things));
    try {
      expect(await s.colours(-2.5, -0.5, 1.5)).toEqual([R, G, none]);
      transact(() => { b.tint.value = white; });                  // one cval, nothing rebuilt
      expect(await s.colours(-2.5, -0.5, 1.5)).toEqual([R, Wh, none]);
      const c = mk(2, 1.5, blue);
      transact(() => { things.add(c); });                         // one leaf in
      expect(await s.colours(-2.5, -0.5, 1.5)).toEqual([R, Wh, B]);
      transact(() => { a.pos.value = new V3d(-1.5, 0, 0); things.remove(b); });
      expect(await s.colours(-2.5, -1.5, -0.5, 1.5)).toEqual([none, R, none, B]);
    } finally { s.dispose(); }
  }, 30000);

  it("a uniform column: every colour changed with one write", async () => {
    // ── docs/heap.md: uniform tables ──
    const data = new Float32Array(4 * 16);
    const dataC = cval(data);
    const tints = uniformColumn("vec4<f32>", dataC);
    const set = (i: number, c: V4f): void => { data.set([c.x, c.y, c.z, c.w], i * 4); };
    const node = (i: number, x: number): SgNode => (
      <Sg Trafo={Trafo3d.translation(new V3d(x, 0, 0))} Uniform={{ Tint: tints.at(i) }}>
        <Sg.Box />
      </Sg>
    ) as SgNode;
    // ──
    set(0, red); set(1, green); set(2, blue);
    const s = await stage((<Sg Shader={shader} CullMode="none">{[node(0, -2.5), node(1, -0.5), node(2, 1.5)]}</Sg>) as SgNode);
    try {
      expect(await s.colours(-2.5, -0.5, 1.5)).toEqual([R, G, B]);
      set(0, blue); set(1, white); set(2, red);
      transact(() => { markOutdated(dataC); });                  // same array, one mark, one upload
      expect(await s.colours(-2.5, -0.5, 1.5)).toEqual([B, Wh, R]);
    } finally { s.dispose(); }
  }, 30000);
});
