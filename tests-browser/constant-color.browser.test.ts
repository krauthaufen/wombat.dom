// Two `DefaultSurfaces.constantColor` effects with different colours in
// one scene draw their own colours (the colour is a captured value: one
// effect template, two programs).

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap } from "@aardworx/wombat.adaptive";
import { Box3d, Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { effect } from "@aardworx/wombat.shader";
import { allocateFramebuffer, createFramebufferSignature, readTextureRegion } from "@aardworx/wombat.rendering/resources";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

import { DefaultSurfaces, Sg, TraversalState, compileScene, type SgNode } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";

const W = 240, H = 240;                       // 40 pixels per unit under the projection below
const proj = Trafo3d.orthoProjectionRH(-3, 3, -3, 3, 0.1, 100);
const view = Trafo3d.viewTrafoRH(new V3d(0, 0, 10), new V3d(0, 1, 0), new V3d(0, 0, -1));
const red = new V4f(1, 0, 0, 1), green = new V4f(0, 1, 0, 1);

async function draw(...children: SgNode[]): Promise<Uint8Array> {
  const device = await requestRealDevice();
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  const runtime = new Runtime({ device });
  const signature = createFramebufferSignature({ colors: { Colors: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const fbo = allocateFramebuffer(device, signature, AVal.constant({ width: W, height: H }), { extraUsage: GPUTextureUsage.COPY_SRC });
  fbo.acquire();
  const clear = { colors: HashMap.empty<string, V4f>().add("Colors", new V4f(0, 0, 0, 0)), depth: 1 };
  const initial = TraversalState.empty.withViewport(AVal.constant({ width: W, height: H })).withCamera(AVal.constant(view), AVal.constant(proj));
  const scene = Sg({ CullMode: "none", children } as never);
  const task = runtime.compile(signature, compileScene(scene as never, { clear, initialState: initial }));
  task.run(fbo.getValue(AdaptiveToken.top) as never, AdaptiveToken.top);
  await device.queue.onSubmittedWorkDone();
  const tex = fbo.getValue(AdaptiveToken.top).colorTextures!.tryFind("Colors")!;
  const img = new Uint8Array(await readTextureRegion(device, tex, { origin: [0, 0], size: [W, H] }));
  task.dispose(); device.destroy();
  expect(errors).toEqual([]);
  return img;
}

/** World-space extent (x0, y0, x1, y1) of the pixels `pick` accepts. */
function extent(img: Uint8Array, pick: (r: number, g: number) => boolean): number[] {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 4;
    if (!pick(img[i]!, img[i + 1]!)) continue;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  // pixel rows run downwards
  return [x0 / 40 - 3, 3 - (y1 + 1) / 40, (x1 + 1) / 40 - 3, 3 - y0 / 40];
}
const isRed = (r: number, g: number) => r > 200 && g < 60;
const isGreen = (r: number, g: number) => g > 200 && r < 60;
const close = (got: number[], want: number[]): void => {
  for (let i = 0; i < 4; i++) expect(Math.abs(got[i]! - want[i]!), `${got} vs ${want}`).toBeLessThanOrEqual(0.03);
};


const cc = (c: V4f) => effect(DefaultSurfaces.trafo(), DefaultSurfaces.constantColor(c));
describe("constantColor", () => {
  it("two colours in one scene", async () => {
    const img = await draw(
      Sg({ Shader: cc(red), children: [Sg.Box({ box: Box3d.fromMinMax(new V3d(-2, -1, -1), new V3d(-1, 1, 1)) })] } as never) as never,
      Sg({ Shader: cc(green), children: [Sg.Box({ box: Box3d.fromMinMax(new V3d(1, -1, -1), new V3d(2, 1, 1)) })] } as never) as never,
    );
    const at = (wx: number, wy: number) => { const x = Math.floor((wx + 3) * 40), y = Math.floor((3 - wy) * 40), i = (y * W + x) * 4; return [img[i], img[i + 1], img[i + 2], img[i + 3]]; };
    expect(at(-1.5, 0)).toEqual([255, 0, 0, 255]);
    expect(at(1.5, 0)).toEqual([0, 255, 0, 255]);
  });
});
