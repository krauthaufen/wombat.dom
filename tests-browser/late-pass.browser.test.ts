// A render pass first met at runtime (behind an adaptive container) is drawn
// in the frame that meets it, not one frame later: the task brings the base
// pass up to date, then asks the scene for its passes (rendering's `Passes`
// command). With a heap arena shared by the task's scenes, the late pass's
// update grows the arena between the base pass's update and its encode: the
// base pass is still drawn right.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact } from "@aardworx/wombat.adaptive";
import { Box3d, Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { effect } from "@aardworx/wombat.shader";
import { allocateFramebuffer, createFramebufferSignature, readTextureRegion } from "@aardworx/wombat.rendering/resources";
import { Runtime, createHeapStorage } from "@aardworx/wombat.rendering/runtime";

import { DefaultSurfaces, Sg, TraversalState, compileScene, type SgNode } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";

const W = 240, H = 240;                       // 40 pixels per unit under the projection below
const proj = Trafo3d.orthoProjectionRH(-3, 3, -3, 3, 0.1, 100);
const view = Trafo3d.viewTrafoRH(new V3d(0, 0, 10), new V3d(0, 1, 0), new V3d(0, 0, -1));
const red = new V4f(1, 0, 0, 1), green = new V4f(0, 1, 0, 1), blue = new V4f(0, 0, 1, 1);
const cc = (c: V4f) => effect(DefaultSurfaces.trafo(), DefaultSurfaces.constantColor(c));
const box = (c: V4f, x0: number, y0: number, x1: number, y1: number, z = 0): SgNode =>
  Sg({ Shader: cc(c), children: [Sg.Box({ box: Box3d.fromMinMax(new V3d(x0, y0, z - 0.5), new V3d(x1, y1, z + 0.5)) })] } as never) as never;

async function scenario(shared: boolean): Promise<void> {
  const device = await requestRealDevice();
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  const runtime = new Runtime({ device });
  const signature = createFramebufferSignature({ colors: { Colors: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const fbo = allocateFramebuffer(device, signature, AVal.constant({ width: W, height: H }), { extraUsage: GPUTextureUsage.COPY_SRC });
  fbo.acquire();
  const clear = { colors: HashMap.empty<string, V4f>().add("Colors", new V4f(0, 0, 0, 0)), depth: 1 };
  const initial = TraversalState.empty.withViewport(AVal.constant({ width: W, height: H })).withCamera(AVal.constant(view), AVal.constant(proj));
  const slot = cval<SgNode>(Sg.empty);
  const scene = Sg({ CullMode: "none", children: [box(red, -2, -1, -1, 1), Sg.adaptive(slot)] } as never);
  const task = runtime.compile(signature, compileScene(scene as never, { clear, initialState: initial }),
    shared ? { heapStorage: createHeapStorage(device) } : {});
  /** ONE frame, then the pixel at a world position. */
  const frame = async (): Promise<(wx: number, wy: number) => number[]> => {
    task.run(fbo.getValue(AdaptiveToken.top) as never, AdaptiveToken.top);
    await device.queue.onSubmittedWorkDone();
    const tex = fbo.getValue(AdaptiveToken.top).colorTextures!.tryFind("Colors")!;
    const img = new Uint8Array(await readTextureRegion(device, tex, { origin: [0, 0], size: [W, H] }));
    return (wx, wy) => { const x = Math.floor((wx + 3) * 40), y = Math.floor((3 - wy) * 40), i = (y * W + x) * 4; return [img[i]!, img[i + 1]!, img[i + 2]!, img[i + 3]!]; };
  };
  let at = await frame();
  expect(at(-1.5, 0)).toEqual([255, 0, 0, 255]);
  expect(at(1.5, 0)).toEqual([0, 0, 0, 0]);

  // A pass behind the base appears: a green box, and many more under it (enough geometry to grow a shared arena
  // while the base pass, already up to date, waits to be encoded).
  const many: SgNode[] = [];
  for (let i = 0; i < 400; i++) many.push(box(green, 1, -1, 2, 1, -2 - i * 0.01));
  transact(() => { slot.value = Sg.pass(10, Sg({ children: [box(green, 1, -1, 2, 1), ...many] } as never) as never); });
  at = await frame();
  expect(at(1.5, 0), "the new pass in its first frame").toEqual([0, 255, 0, 255]);
  expect(at(-1.5, 0), "the base pass beside it").toEqual([255, 0, 0, 255]);

  // A pass in FRONT of the base appears (drawn before it): a blue box the red one covers in part.
  transact(() => { slot.value = Sg.pass(-10, box(blue, -1.5, -2, 0, 2, -3)); });
  at = await frame();
  expect(at(-0.5, 0), "the new pass in its first frame").toEqual([0, 0, 255, 255]);
  expect(at(-1.25, 0), "the base pass over it").toEqual([255, 0, 0, 255]);
  expect(at(1.5, 0), "the pass that left").toEqual([0, 0, 0, 0]);

  // And gone again.
  transact(() => { slot.value = Sg.empty; });
  at = await frame();
  expect(at(-0.5, 0)).toEqual([0, 0, 0, 0]);
  expect(at(-1.5, 0)).toEqual([255, 0, 0, 255]);

  task.dispose(); device.destroy();
  expect(errors).toEqual([]);
}

describe("a pass first met at runtime", () => {
  it("is drawn in the frame that meets it", () => scenario(false));
  it("also when the task's scenes share a heap arena, which its update grows", () => scenario(true));
});
