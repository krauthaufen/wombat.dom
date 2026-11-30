// Per-thing props that used to need hand-batching or CPU trafos, drawn on a
// real GPU and checked by pixels:
//   - `Sg.Lines` / `Sg.Points` `colors`: one colour per segment / point
//   - `Sg.Text` `billboard`: faces the camera from every direction
//   - `Sg.Text` `pixelSize`: the same height in pixels at every distance

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { Font } from "@aardworx/wombat.base/font";
import { allocateFramebuffer, createFramebufferSignature, readTextureRegion } from "@aardworx/wombat.rendering/resources";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

import { Sg, TraversalState, compileScene } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";
// @ts-expect-error a vite url import
import latoUrl from "../examples/path-rendering/src/lato.ttf?url";

const W = 256, H = 256;

interface Box { x0: number; y0: number; x1: number; y1: number; count: number }
/** The box of the pixels `pick` accepts (rows from the top). */
function boxOf(img: Uint8Array, pick: (r: number, g: number, b: number, a: number) => boolean): Box {
  const box = { x0: W, y0: H, x1: -1, y1: -1, count: 0 };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 4;
    if (!pick(img[i]!, img[i + 1]!, img[i + 2]!, img[i + 3]!)) continue;
    box.count++;
    box.x0 = Math.min(box.x0, x); box.x1 = Math.max(box.x1, x);
    box.y0 = Math.min(box.y0, y); box.y1 = Math.max(box.y1, y);
  }
  return box;
}
const isRed = (r: number, g: number, b: number) => r > 200 && g < 60 && b < 60;
const isGreen = (r: number, g: number, b: number) => g > 200 && r < 60 && b < 60;
const isBlue = (r: number, g: number, b: number) => b > 200 && r < 60 && g < 60;

/** A scene drawn offscreen under an adaptive camera; `draw` renders and reads the colours back. */
async function offscreen(scene: unknown, view: Trafo3d, proj: Trafo3d) {
  const device = await requestRealDevice();
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  const runtime = new Runtime({ device });
  const signature = createFramebufferSignature({ colors: { Colors: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const fbo = allocateFramebuffer(device, signature, AVal.constant({ width: W, height: H }), { extraUsage: GPUTextureUsage.COPY_SRC });
  fbo.acquire();
  const clear = { colors: HashMap.empty<string, V4f>().add("Colors", new V4f(0, 0, 0, 0)), depth: 1 };
  const viewC = cval(view), projC = cval(proj);
  const initial = TraversalState.empty.withViewport(AVal.constant({ width: W, height: H })).withCamera(viewC, projC);
  const task = runtime.compile(signature, compileScene(scene as never, { clear, initialState: initial }));
  return {
    errors,
    async draw(v?: Trafo3d, p?: Trafo3d): Promise<Uint8Array> {
      if (v !== undefined || p !== undefined) transact(() => { if (v) viewC.value = v; if (p) projC.value = p; });
      task.run(fbo.getValue(AdaptiveToken.top) as never, AdaptiveToken.top);
      await device.queue.onSubmittedWorkDone();
      const tex = fbo.getValue(AdaptiveToken.top).colorTextures!.tryFind("Colors")!;
      return new Uint8Array(await readTextureRegion(device, tex, { origin: [0, 0], size: [W, H] }));
    },
    dispose() { task.dispose(); device.destroy(); },
  };
}

/** A camera at `eye` aimed at `target`; `up` need not be orthogonal to the direction. */
const lookAt = (eye: V3d, target = new V3d(0, 0, 0), up = new V3d(0, 1, 0)) => {
  const forward = target.sub(eye).normalize();
  const right = forward.cross(up).normalize();
  return Trafo3d.viewTrafoRH(eye, right.cross(forward), forward);
};
const perspective = Trafo3d.perspectiveProjectionRH(-0.1, 0.1, -0.1, 0.1, 0.1, 100);   // 90 degrees, square

describe("Sg.Lines / Sg.Points colors (real GPU)", () => {
  it("two segments of one node are drawn in their two colours", async () => {
    const red = new V4f(1, 0, 0, 1), green = new V4f(0, 1, 0, 1), blue = new V4f(0, 0, 1, 1);
    // a red segment in the upper half, a green one in the lower; a blue and a red point between
    const scene = Sg({
      children: [
        Sg.Lines({ lines: [new V3d(-0.5, 0.5, 0), new V3d(0.5, 0.5, 0), new V3d(-0.5, -0.5, 0), new V3d(0.5, -0.5, 0)], width: 6, colors: [red, green] }),
        Sg.Points({ points: [new V3d(-0.3, 0, 0), new V3d(0.3, 0, 0)], size: 12, colors: [blue, red] }),
      ],
    } as never);
    const t = await offscreen(scene, lookAt(new V3d(0, 0, 1)), perspective);
    try {
      const img = await t.draw();
      const r = boxOf(img, (r, g, b, a) => isRed(r, g, b) && a > 200);
      const upper = boxOf(img.subarray(0, W * 100 * 4), isRed);        // rows 0..99: the red segment
      const g = boxOf(img, isGreen), b = boxOf(img, isBlue);
      // the red segment: 128 px long, 6 px wide, at y = 64
      expect(upper.x1 - upper.x0).toBeGreaterThan(120);
      expect(Math.abs((upper.y0 + upper.y1) / 2 - 64)).toBeLessThan(2);
      expect(upper.y1 - upper.y0 + 1).toBeGreaterThanOrEqual(5);
      expect(upper.y1 - upper.y0 + 1).toBeLessThanOrEqual(7);
      // the green one at y = 192, and no green anywhere else
      expect(g.x1 - g.x0).toBeGreaterThan(120);
      expect(Math.abs((g.y0 + g.y1) / 2 - 192)).toBeLessThan(2);
      expect(g.y0).toBeGreaterThan(180);
      // the blue point left of the middle, the red point right of it
      expect(Math.abs((b.x0 + b.x1) / 2 - (128 - 38.4))).toBeLessThan(2);
      expect(b.x1 - b.x0 + 1).toBeGreaterThanOrEqual(10);
      expect(b.x1 - b.x0 + 1).toBeLessThanOrEqual(13);
      const redPoint = boxOf(img, (r, g, b_) => isRed(r, g, b_)).count - upper.count;
      expect(redPoint).toBeGreaterThan(60);
      expect(r.y1).toBeLessThan(140);
      expect(t.errors).toEqual([]);
    } finally { t.dispose(); }
  }, 60000);
});

describe("Sg.Text facing the camera (real GPU)", () => {
  for (const aa of ["none", "alpha-blending"] as const) {
    it(`billboard (aa ${aa}): the label keeps its shape seen from the front, the side, above and behind`, async () => {
      const font = await Font.load(latoUrl);
      const red = new V4f(1, 0, 0, 1);
      // "L" is not symmetric: mirrored or rotated text has another box/centre of mass.
      const scene = Sg.Text({ font, text: "L", aa, Color: red, billboard: true, align: "center", Trafo: Trafo3d.scaling(1.0) });
      const t = await offscreen(scene, lookAt(new V3d(0, 0, 3)), perspective);
      try {
        const solid = (r: number, g: number, b: number, a: number) => a > 128;
        const front = boxOf(await t.draw(), solid);
        expect(front.count).toBeGreaterThan(150);
        // one em is 256 / 6 px here: the L is about 0.72 em high
        expect(front.y1 - front.y0 + 1).toBeGreaterThan(26);
        expect(front.y1 - front.y0 + 1).toBeLessThan(36);
        const eyes = [new V3d(3, 0, 0), new V3d(0, 0, -3), new V3d(2, 0.5, -2).normalize().mul(3)];
        for (const eye of eyes) {
          const b = boxOf(await t.draw(lookAt(eye)), solid);
          expect(Math.abs(b.x0 - front.x0)).toBeLessThanOrEqual(1);
          expect(Math.abs(b.x1 - front.x1)).toBeLessThanOrEqual(1);
          expect(Math.abs(b.y0 - front.y0)).toBeLessThanOrEqual(1);
          expect(Math.abs(b.y1 - front.y1)).toBeLessThanOrEqual(1);
          expect(Math.abs(b.count - front.count)).toBeLessThan(front.count * 0.1);
        }
        // from above, with the camera's up along -z
        const above = boxOf(await t.draw(lookAt(new V3d(0, 3, 0), new V3d(0, 0, 0), new V3d(0, 0, -1))), solid);
        expect(Math.abs(above.y1 - above.y0 - (front.y1 - front.y0))).toBeLessThanOrEqual(1);
        expect(Math.abs(above.x1 - above.x0 - (front.x1 - front.x0))).toBeLessThanOrEqual(1);
        // world units: twice as far, half the size
        const far = boxOf(await t.draw(lookAt(new V3d(0, 0, 6))), solid);
        expect(Math.abs((far.y1 - far.y0 + 1) * 2 - (front.y1 - front.y0 + 1))).toBeLessThanOrEqual(3);
        expect(t.errors).toEqual([]);
      } finally { t.dispose(); }
    }, 60000);

    it(`without billboard (aa ${aa}) the same label is edge-on from the side`, async () => {
      const font = await Font.load(latoUrl);
      const scene = Sg.Text({ font, text: "L", aa, Color: new V4f(1, 0, 0, 1), align: "center" });
      const t = await offscreen(scene, lookAt(new V3d(3, 0, 0)), perspective);
      try {
        const side = boxOf(await t.draw(), (r, g, b, a) => a > 128);
        expect(side.count).toBeLessThan(40);
      } finally { t.dispose(); }
    }, 60000);

    it(`pixelSize (aa ${aa}): the plate and the glyph keep their height in pixels at two distances and from the side`, async () => {
      const font = await Font.load(latoUrl);
      const em = 1 / font.unitsPerEm;
      const px = 48;
      const size = cval(px);
      const scene = Sg.Text({
        font, text: "L", aa, Color: new V4f(1, 0, 0, 1), background: new V4f(0, 0, 1, 1), padding: [0.25, 0.125],
        pixelSize: size, align: "center", Trafo: Trafo3d.translation(new V3d(0.2, 0.1, 0)),
      });
      const t = await offscreen(scene, lookAt(new V3d(0.2, 0.1, 2), new V3d(0.2, 0.1, 0)), perspective);
      try {
        const plateHeight = (font.ascender - font.descender) * em * px + 2 * 0.125 * px;
        const any = (r: number, g: number, b: number, a: number) => a > 128;
        const measure = async (eye: V3d, p?: Trafo3d) => {
          const img = await t.draw(lookAt(eye, new V3d(0.2, 0.1, 0)), p);
          return { plate: boxOf(img, any), glyph: boxOf(img, isRed) };
        };
        const near = await measure(new V3d(0.2, 0.1, 2));
        expect(Math.abs(near.plate.y1 - near.plate.y0 + 1 - plateHeight)).toBeLessThanOrEqual(1.5);
        // the L: about 0.72 em high
        expect(near.glyph.y1 - near.glyph.y0 + 1).toBeGreaterThan(0.6 * px);
        expect(near.glyph.y1 - near.glyph.y0 + 1).toBeLessThan(0.8 * px);
        // the anchor (the baseline's middle) is where the node's origin is: the frame's centre
        expect(Math.abs((near.plate.x0 + near.plate.x1 + 1) / 2 - W / 2)).toBeLessThanOrEqual(1.5);
        const ortho = Trafo3d.orthoProjectionRH(-3, 3, -3, 3, 0.1, 100);
        for (const m of [await measure(new V3d(0.2, 0.1, 20)), await measure(new V3d(9.2, 0.1, 0)), await measure(new V3d(0.2, 0.1, 5), ortho)]) {
          expect(Math.abs((m.plate.y1 - m.plate.y0) - (near.plate.y1 - near.plate.y0))).toBeLessThanOrEqual(1);
          expect(Math.abs((m.plate.x1 - m.plate.x0) - (near.plate.x1 - near.plate.x0))).toBeLessThanOrEqual(1);
          expect(Math.abs((m.glyph.y1 - m.glyph.y0) - (near.glyph.y1 - near.glyph.y0))).toBeLessThanOrEqual(1);
          expect(Math.abs((m.glyph.x1 - m.glyph.x0) - (near.glyph.x1 - near.glyph.x0))).toBeLessThanOrEqual(1);
        }
        // the size is a uniform: half of it, half the height
        transact(() => { size.value = px / 2; });
        const half = await measure(new V3d(0.2, 0.1, 2), perspective);
        expect(Math.abs((half.plate.y1 - half.plate.y0 + 1) - plateHeight / 2)).toBeLessThanOrEqual(1.5);
        expect(t.errors).toEqual([]);
      } finally { t.dispose(); }
    }, 60000);
  }
});
