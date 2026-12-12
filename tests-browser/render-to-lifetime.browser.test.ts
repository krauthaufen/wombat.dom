// An offscreen target composited into another scene, on a real GPU. The
// outer scene's draw is what acquires the inner target, so the inner task
// exists, draws and goes with it: nothing here disposes the inner target.
// Nothing moves, so each image is the FIRST frame after an acquire.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap } from "@aardworx/wombat.adaptive";
import { Trafo3d, V2f, V4f } from "@aardworx/wombat.base";
import { effect, fragment, vertex } from "@aardworx/wombat.shader";
import type { Sampler2D } from "@aardworx/wombat.shader/types";
import type { BufferView, DrawCall } from "@aardworx/wombat.rendering/core";
import { ElementType } from "@aardworx/wombat.rendering/core";
import { readTextureRegion } from "@aardworx/wombat.rendering/resources";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

// the built package: native browser ESM needs the shader-marker imports the build strips
import { Sg, renderSceneTo, renderToPickable } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";

// (a shader intrinsic, known to the shader compiler by name: the package has no such export at run time)
declare function texture(sampler: Sampler2D, uv: V2f): V4f;

const InnerTex: Sampler2D = null as unknown as Sampler2D;

const clipVS = vertex((v: { Positions: V4f }) => ({
  gl_Position: new V4f(v.Positions.x, v.Positions.y, 0.5, 1.0),
  RawPos: new V2f(v.Positions.x, v.Positions.y),
}));
const green = effect(clipVS, fragment((_v: { RawPos: V2f }) => ({ Colors: new V4f(0.0, 1.0, 0.0, 1.0) })));
const composite = effect(clipVS, fragment((v: { RawPos: V2f }) => ({
  Colors: texture(InnerTex, new V2f(v.RawPos.x * 0.5 + 0.5, 0.5 - v.RawPos.y * 0.5)),
})));

const W = 32, H = 32;
const size = AVal.constant({ width: W, height: H });
const identity = AVal.constant(Trafo3d.identity);

function quad() {
  const data = new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1, 1, 0]);
  const positions: BufferView = { buffer: AVal.constant({ kind: "host", data, sizeBytes: data.byteLength }), elementType: ElementType.V3f };
  return Sg.leaf({
    vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", positions),
    drawCall: AVal.constant<DrawCall>({ kind: "non-indexed", vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }),
  });
}

for (const pickable of [false, true]) {
  describe(`${pickable ? "renderToPickable" : "renderSceneTo"} composited into another scene (real GPU)`, () => {
    it("is drawn while the outer scene is acquired, let go with it, and drawn again when it comes back", async () => {
      const device = await requestRealDevice();
      const errors: string[] = [];
      device.addEventListener("uncapturederror", (e) => errors.push((e as GPUUncapturedErrorEvent).error.message));
      try {
        const runtime = new Runtime({ device });
        const tasks = (): number => (runtime as unknown as { _tasks: Set<unknown> })._tasks.size;
        const innerScene = Sg.shader(green, pickable ? Sg.onPointerMove(() => {})(quad()) : quad());
        // (cleared each frame: an offscreen target clears nothing unless told, and its depth starts at 0)
        const opts = { size, view: identity, proj: identity, clear: { colors: HashMap.empty<string, V4f>().add("Colors", new V4f(0, 0, 0, 1)), depth: 1 } };
        const inner = pickable ? renderToPickable(runtime, device, innerScene, opts) : renderSceneTo(runtime, device, innerScene, opts);
        const outer = renderSceneTo(runtime, device, Sg.shader(composite, Sg.uniform({ InnerTex: inner.color() }, quad())), { ...opts, extraUsage: GPUTextureUsage.COPY_SRC });
        expect(tasks()).toBe(0);

        const centre = async (): Promise<number[]> => {
          const fb = outer.framebuffer.getValue(AdaptiveToken.top);
          await device.queue.onSubmittedWorkDone();
          const img = new Uint8Array(await readTextureRegion(device, fb.colorTextures!.tryFind("Colors")!, { origin: [0, 0], size: [W, H] }));
          const i = ((H / 2) * W + W / 2) * 4;
          return [img[i]!, img[i + 1]!, img[i + 2]!, img[i + 3]!];
        };

        for (let round = 0; round < 2; round++) {
          outer.framebuffer.acquire();
          expect(await centre(), `round ${round}: the inner image shows`).toEqual([0, 255, 0, 255]);
          expect(inner.framebuffer.refCount, `round ${round}: the inner target is in use`).toBeGreaterThan(0);
          expect(tasks()).toBe(2);
          if (pickable) {
            const hit = await (inner as ReturnType<typeof renderToPickable>).pick.pickAt(W / 2, H / 2);
            expect(hit, `round ${round}: a pick inside hits`).toBeDefined();
          }
          outer.framebuffer.release();
          expect(inner.framebuffer.refCount, `round ${round}: the inner target is let go`).toBe(0);
          expect(tasks()).toBe(0);
          if (pickable) expect(await (inner as ReturnType<typeof renderToPickable>).pick.pickAt(W / 2, H / 2)).toBeUndefined();
        }
        expect(errors).toEqual([]);
      } finally { device.destroy(); }
    });
  });
}
