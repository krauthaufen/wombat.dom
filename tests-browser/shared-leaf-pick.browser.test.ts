// Many things drawing ONE leaf node object (one geometry), each under its
// own trafo (a per-thing uniform), its own click handler and its own pick
// tag, in a changeable unordered group — the shape a scene of many equal
// objects has when the geometry leaf is built once and shared (the F#
// binding hands out one leaf per geometry). Real GPU, through the pick
// buffer the things are drawn into: a pick at a thing's place finds ITS
// handler and tag, a pick beside it finds nothing; moving one thing moves only that one; removed things are gone and
// the rest still answer for themselves; a thing added later joins in.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cset, cval, transact } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4d, V4f } from "@aardworx/wombat.base";
import { effect } from "@aardworx/wombat.shader";
import type { BufferView, DrawCall } from "@aardworx/wombat.rendering/core";
import { ElementType } from "@aardworx/wombat.rendering/core";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

// the built package: native browser ESM needs the shader-marker imports the build strips
import { DefaultSurfaces, Sg, renderToPickable, type SgNode } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";

const W = 320, H = 240, COLS = 8, ROWS = 6, N = COLS * ROWS;
const proj = Trafo3d.perspectiveProjectionRHFov(Math.PI / 3, W / H, 1, 100);
const view = Trafo3d.viewTrafoRH(new V3d(0, 0, 10), new V3d(0, 1, 0), new V3d(0, 0, -1));
/** Where thing `i` sits (z = 0). */
const place = (i: number): V3d => new V3d((i % COLS) - (COLS - 1) / 2, Math.floor(i / COLS) - (ROWS - 1) / 2, 0);
/** A free place off the grid's side. */
const aside = new V3d(5.5, 0, 0);
/** The device pixel a world point is drawn at. */
function pixelOf(w: V3d): { x: number; y: number } {
  const v = view.forward.transformPos(w);
  const c = proj.forward.transform(new V4d(v.x, v.y, v.z, 1));
  return { x: Math.floor((c.x / c.w + 1) / 2 * W), y: Math.floor((1 - c.y / c.w) / 2 * H) };
}

interface Thing { readonly id: number; readonly pos: ReturnType<typeof cval<Trafo3d>>; readonly clicks: number[]; readonly handler: () => void; readonly node: SgNode }

describe("many things sharing one leaf node (real GPU)", () => {
  it("each is drawn at its own place and picked for itself, through moves, removals and additions", async () => {
    const device = await requestRealDevice();
    try {
      const runtime = new Runtime({ device });
      const s = 0.3;
      const data = new Float32Array([-s, -s, 0, s, -s, 0, -s, s, 0, -s, s, 0, s, -s, 0, s, s, 0]);
      const positions: BufferView = { buffer: AVal.constant({ kind: "host", data, sizeBytes: data.byteLength }), elementType: ElementType.V3f };
      // ONE leaf node object for every thing
      const quad = Sg.leaf({
        vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", positions),
        drawCall: AVal.constant<DrawCall>({ kind: "non-indexed", vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }),
      });
      const thing = (id: number, at: V3d): Thing => {
        const pos = cval(Trafo3d.translation(at));
        const clicks: number[] = [];
        const handler = (): void => { clicks.push(id); };
        return { id, pos, clicks, handler, node: Sg.trafo(pos, Sg.pickTag(id)(Sg.onClick(handler)(quad))) };
      };
      const things = Array.from({ length: N }, (_, i) => thing(i, place(i)));
      const nodes = cset<SgNode>(things.map((t) => t.node));
      const r = renderToPickable(runtime, device, Sg.shader(effect(DefaultSurfaces.trafo(), DefaultSurfaces.constantColor(new V4f(1, 1, 1, 1))), Sg.unordered(nodes)), {
        size: AVal.constant({ width: W, height: H }), view: AVal.constant(view), proj: AVal.constant(proj),
      });
      r.framebuffer.acquire();   // (a target draws only while it is acquired)
      const frame = async (): Promise<void> => {
        r.framebuffer.getValue(AdaptiveToken.top);
        await device.queue.onSubmittedWorkDone();
      };
      /** The thing a pick at the world point finds: by its tag AND by its own handler. */
      const pickedAt = async (w: V3d, all: readonly Thing[]): Promise<number | undefined> => {
        const p = pixelOf(w);
        const hit = (await r.pick.pickAt(p.x, p.y))?.hit;
        if (hit === undefined) return undefined;
        const fn = hit.scope.handlers[hit.scope.handlers.length - 1]!.handlers.bubble!.OnClick as () => void;
        const byHandler = all.find((t) => t.handler === fn);
        expect(byHandler, "the hit's handler is one of the things'").toBeDefined();
        expect(hit.scope.tag, "tag and handler name the same thing").toBe(byHandler!.id);
        // the handler runs for its own thing
        fn();
        expect(byHandler!.clicks.pop()).toBe(byHandler!.id);
        return byHandler!.id;
      };

      await frame();
      // every thing at its own place, picked for itself; nothing in between or aside
      for (const t of things) {
        expect(await pickedAt(place(t.id), things), `pick at thing ${t.id}`).toBe(t.id);
      }
      expect(await pickedAt(aside, things)).toBeUndefined();
      expect(await pickedAt(place(0).add(new V3d(0.5, 0.5, 0)), things)).toBeUndefined();

      // one thing's own trafo: only that thing moves
      transact(() => { things[5]!.pos.value = Trafo3d.translation(aside); });
      await frame();
      expect(await pickedAt(place(5), things)).toBeUndefined();
      expect(await pickedAt(aside, things)).toBe(5);
      for (const i of [4, 6, 13]) expect(await pickedAt(place(i), things), `neighbour ${i} unmoved`).toBe(i);
      transact(() => { things[5]!.pos.value = Trafo3d.translation(place(5)); });

      // remove every even thing: gone, and the odd ones still answer for themselves
      transact(() => { for (const t of things) if (t.id % 2 === 0) nodes.remove(t.node); });
      await frame();
      for (const t of things) {
        const gone = t.id % 2 === 0;
        expect(await pickedAt(place(t.id), things), `pick at thing ${t.id}`).toBe(gone ? undefined : t.id);
      }

      // a new thing (the same leaf again) where thing 0 was, and thing 2 back
      const late = thing(1000, place(0));
      transact(() => { nodes.add(late.node); nodes.add(things[2]!.node); });
      await frame();
      const all = [...things, late];
      expect(await pickedAt(place(0), all)).toBe(1000);
      expect(await pickedAt(place(2), all)).toBe(2);
      expect(await pickedAt(place(1), all)).toBe(1);
      expect(await pickedAt(place(4), all)).toBeUndefined();
      r.dispose();
    } finally { device.destroy(); }
  });
});
