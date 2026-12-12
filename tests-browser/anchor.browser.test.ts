// `<Sg Billboard>` / `<Sg PixelScale>` around an ordinary mesh, on a real
// GPU: the subtree faces the camera from every direction, keeps a size in
// pixels at every distance and under an orthographic projection, stays
// where it is 4e6 units from the origin, and is picked where it is drawn.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { effect } from "@aardworx/wombat.shader";
import { allocateFramebuffer, createFramebufferSignature, readTextureRegion } from "@aardworx/wombat.rendering/resources";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

import { DefaultSurfaces, Sg, TraversalState, compileScene, renderToPickable, type SgNode } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";
import { Font } from "@aardworx/wombat.base/font";
// @ts-expect-error a vite url import
import latoUrl from "../examples/path-rendering/src/lato.ttf?url";

const W = 256, H = 256;

interface Box { x0: number; y0: number; x1: number; y1: number; count: number }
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
const sameBox = (a: Box, b: Box, what: string, tol = 1): void => {
  for (const k of ["x0", "y0", "x1", "y1"] as const) expect(Math.abs(a[k] - b[k]), `${what}: ${k} ${a[k]} vs ${b[k]}`).toBeLessThanOrEqual(tol);
};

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

/** A camera at `eye` aimed at `target`. */
const lookAt = (eye: V3d, target = new V3d(0, 0, 0), up = new V3d(0, 1, 0)) => {
  const forward = target.sub(eye).normalize();
  const right = forward.cross(up).normalize();
  return Trafo3d.viewTrafoRH(eye, right.cross(forward), forward);
};
const perspective = Trafo3d.perspectiveProjectionRH(-0.1, 0.1, -0.1, 0.1, 0.1, 100);   // 90 degrees, square
const ortho = Trafo3d.orthoProjectionRH(-3, 3, -3, 3, 0.1, 100);

const red = new V4f(1, 0, 0, 1), green = new V4f(0, 1, 0, 1);
const unlit = effect(DefaultSurfaces.trafo(), DefaultSurfaces.vertexColor());
/** The rectangle [x0, x1] x [y0, y1] in the plane z = 0: a unit quad placed by a trafo of its own. */
const rect = (color: V4f, x0: number, y0: number, x1: number, y1: number): SgNode =>
  Sg.trafo(Trafo3d.translation(new V3d((x0 + x1) / 2, (y0 + y1) / 2, 0)), Sg.Quad({ width: (x1 - x0) / 2, height: (y1 - y0) / 2, Color: color }) as never);
const unlitGroup = (...children: SgNode[]): SgNode => Sg({ Shader: unlit, CullMode: "none", children } as never);

/**
 * A marker of three parts, each placed by a trafo INSIDE the scope: a red
 * "L" one unit high (not symmetric: a mirrored or rotated one has another
 * box) of two rectangles, and a green square to its upper right.
 */
const marker = (): SgNode => unlitGroup(
  rect(red, 0, 0, 0.25, 1), rect(red, 0.25, 0, 0.6, 0.25),
  rect(green, 0.7, 0.7, 0.9, 0.9),
);

/** Draws of the scene compiled last: on the heap path, and on the classic one. */
function pathsOfLastScene(): { heap: number; legacy: number } {
  const all = (globalThis as unknown as { __hybridScenes: { heap(): number; legacy(): number }[] }).__hybridScenes;
  const last = all[all.length - 1]!;
  return { heap: last.heap(), legacy: last.legacy() };
}

const eyes = (d: number): V3d[] => [new V3d(d, 0, 0), new V3d(0, 0, -d), new V3d(2, 0.5, -2).normalize().mul(d), new V3d(-1, 2, 1).normalize().mul(d)];

describe("<Sg Billboard> / <Sg PixelScale> (real GPU)", () => {
  it("Billboard: a mesh keeps its shape seen from the front, the side, behind, obliquely and from above; its parts stay together", async () => {
    // scaled by 1.5 and rotated above the scope: the scale stays, the rotation does not
    const outer = Trafo3d.scaling(1.5).mul(Trafo3d.rotation(new V3d(0, 1, 0), 0.7));
    const t = await offscreen(Sg({ Trafo: outer, Billboard: true, children: [marker()] } as never), lookAt(new V3d(0, 0, 4)), perspective);
    try {
      const front = await t.draw();
      const L = boxOf(front, isRed), dot = boxOf(front, isGreen);
      // 4 away under 90 degrees: 32 px per unit, the L is 1.5 units high
      expect(Math.abs(L.y1 - L.y0 + 1 - 48)).toBeLessThanOrEqual(1);
      expect(Math.abs(L.x1 - L.x0 + 1 - 0.6 * 48)).toBeLessThanOrEqual(1);
      // its lower left corner is the anchor: the frame's centre
      expect(Math.abs(L.x0 - 128)).toBeLessThanOrEqual(1);
      expect(Math.abs(L.y1 - 127)).toBeLessThanOrEqual(1);
      expect(dot.count).toBeGreaterThan(50);
      expect(dot.x0).toBeGreaterThan(L.x1);          // to the right of the L
      for (const eye of eyes(4)) {
        const img = await t.draw(lookAt(eye));
        sameBox(boxOf(img, isRed), L, `L from ${eye}`);
        sameBox(boxOf(img, isGreen), dot, `square from ${eye}`);
      }
      // from above, with the camera's up along -z
      const above = await t.draw(lookAt(new V3d(0, 4, 0), new V3d(0, 0, 0), new V3d(0, 0, -1)));
      sameBox(boxOf(above, isRed), L, "L from above");
      // world size: twice as far, half as high
      const far = boxOf(await t.draw(lookAt(new V3d(0, 0, 8))), isRed);
      expect(Math.abs(far.y1 - far.y0 + 1 - 24)).toBeLessThanOrEqual(1);
      // the three leaves are heap draws, none went the classic way
      expect(pathsOfLastScene()).toEqual({ heap: 3, legacy: 0 });
      expect(t.errors).toEqual([]);
    } finally { t.dispose(); }
  }, 60000);

  it("without the scope the same mesh is edge-on from the side", async () => {
    const t = await offscreen(marker(), lookAt(new V3d(4, 0, 0)), perspective);
    try {
      expect(boxOf(await t.draw(), isRed).count).toBeLessThan(60);
    } finally { t.dispose(); }
  }, 60000);

  it("Billboard + PixelScale: a size in pixels at two distances, under an orthographic projection, from every side, and it follows its number", async () => {
    const px = cval(40);
    const at = new V3d(0.3, -0.2, 0.1);
    // the scale above the scope does not count
    const scene = Sg({ Trafo: Trafo3d.scaling(7).mul(Trafo3d.translation(at)), Billboard: true, PixelScale: px, children: [marker()] } as never);
    const t = await offscreen(scene, lookAt(at.add(new V3d(0, 0, 3)), at), perspective);
    try {
      const near = await t.draw();
      const L = boxOf(near, isRed), dot = boxOf(near, isGreen);
      expect(Math.abs(L.y1 - L.y0 + 1 - 40)).toBeLessThanOrEqual(1);
      expect(Math.abs(L.x1 - L.x0 + 1 - 24)).toBeLessThanOrEqual(1);
      expect(Math.abs(L.x0 - 128)).toBeLessThanOrEqual(1);
      expect(Math.abs(dot.x1 - dot.x0 + 1 - 8)).toBeLessThanOrEqual(1);
      const views: [string, Trafo3d, Trafo3d][] = [
        ["ten times as far", lookAt(at.add(new V3d(0, 0, 30)), at), perspective],
        ["from the side", lookAt(at.add(new V3d(12, 0, 0)), at), perspective],
        ["obliquely", lookAt(at.add(new V3d(3, 4, -5)), at), perspective],
        ["orthographic", lookAt(at.add(new V3d(0, 0, 5)), at), Trafo3d.orthoProjectionRH(-2, 2, -2, 2, 0.1, 100)],
        ["orthographic, another extent", lookAt(at.add(new V3d(5, 0, 5)), at), ortho],
      ];
      for (const [what, v, p] of views) {
        const img = await t.draw(v, p);
        sameBox(boxOf(img, isRed), L, `L ${what}`);
        sameBox(boxOf(img, isGreen), dot, `square ${what}`);
      }
      transact(() => { px.value = 20; });
      const half = boxOf(await t.draw(lookAt(at.add(new V3d(0, 0, 3)), at), perspective), isRed);
      expect(Math.abs(half.y1 - half.y0 + 1 - 20)).toBeLessThanOrEqual(1);
      expect(pathsOfLastScene()).toEqual({ heap: 3, legacy: 0 });
      expect(t.errors).toEqual([]);
    } finally { t.dispose(); }
  }, 60000);

  it("PixelScale alone: a size in pixels, the orientation stays the world's", async () => {
    const scene = Sg({ Trafo: Trafo3d.scaling(3), PixelScale: 40, children: [marker()] } as never);
    const t = await offscreen(scene, lookAt(new V3d(0, 0, 3)), perspective);
    try {
      const L = boxOf(await t.draw(), isRed);
      expect(Math.abs(L.y1 - L.y0 + 1 - 40)).toBeLessThanOrEqual(1);
      expect(Math.abs(L.x1 - L.x0 + 1 - 24)).toBeLessThanOrEqual(1);
      sameBox(boxOf(await t.draw(lookAt(new V3d(0, 0, 30))), isRed), L, "ten times as far");
      // from behind it is mirrored: the L's foot points to the left of the anchor
      const behind = boxOf(await t.draw(lookAt(new V3d(0, 0, -3))), isRed);
      expect(Math.abs(behind.x1 - 127)).toBeLessThanOrEqual(1);
      expect(Math.abs(behind.x1 - behind.x0 + 1 - 24)).toBeLessThanOrEqual(1);
      expect(Math.abs(behind.y1 - behind.y0 + 1 - 40)).toBeLessThanOrEqual(1);
      // from the side it is edge-on
      expect(boxOf(await t.draw(lookAt(new V3d(3, 0, 0))), isRed).count).toBeLessThan(60);
      // from 45 degrees its width is foreshortened, its height is not
      const oblique = boxOf(await t.draw(lookAt(new V3d(3, 0, 3))), isRed);
      expect(Math.abs(oblique.y1 - oblique.y0 + 1 - 40)).toBeLessThanOrEqual(2);
      expect(oblique.x1 - oblique.x0 + 1).toBeGreaterThan(13);
      expect(oblique.x1 - oblique.x0 + 1).toBeLessThan(21);
      expect(t.errors).toEqual([]);
    } finally { t.dispose(); }
  }, 60000);

  for (const [what, props] of [["Billboard", { Billboard: true }], ["Billboard + PixelScale", { Billboard: true, PixelScale: 40 }], ["PixelScale", { PixelScale: 40 }]] as const) {
    it(`${what}: 4e6 units from the origin the picture is the one at the origin, for a camera that moves by millimetres`, async () => {
      const far = new V3d(4250557.25, 857436.5, 4662583.125);
      const local = Trafo3d.scaling(1.5).mul(Trafo3d.rotation(new V3d(0, 1, 0), 0.4));
      const sceneAt = (o: V3d) => Sg({ Trafo: local.mul(Trafo3d.translation(o)), ...props, children: [marker()] } as never);
      const eye = new V3d(1.5, 0.75, 3.5);
      const steps = [new V3d(0, 0, 0), new V3d(0.004, 0, 0), new V3d(0.004, 0.003, 0), new V3d(0.011, 0.003, 0.002), new V3d(0.25, 0.1, 0)];
      const here = await offscreen(sceneAt(new V3d(0, 0, 0)), lookAt(eye), perspective);
      const there = await offscreen(sceneAt(far), lookAt(far.add(eye), far), perspective);
      try {
        for (const s of steps) {
          const a = await here.draw(lookAt(eye.add(s), s));
          const b = await there.draw(lookAt(far.add(eye).add(s), far.add(s)));
          const la = boxOf(a, isRed), lb = boxOf(b, isRed);
          expect(la.count).toBeGreaterThan(300);
          sameBox(lb, la, `L, camera moved by ${s}`);
          sameBox(boxOf(b, isGreen), boxOf(a, isGreen), `square, camera moved by ${s}`);
          expect(Math.abs(lb.count - la.count)).toBeLessThanOrEqual(la.count * 0.06);
        }
        expect(here.errors).toEqual([]);
        expect(there.errors).toEqual([]);
      } finally { here.dispose(); there.dispose(); }
    }, 60000);
  }

  for (const aa of ["none", "alpha-blending"] as const) {
    it(`plain Sg.Text (aa ${aa}) under the scope is drawn like Sg.Text with pixelSize`, async () => {
      const font = await Font.load(latoUrl);
      const at = Trafo3d.translation(new V3d(0.2, 0.1, 0));
      const text = { font, text: "L", aa, Color: red, align: "center" } as const;
      const own = await offscreen(Sg.Text({ ...text, pixelSize: 48, Trafo: at }), lookAt(new V3d(3, 0.1, 0), new V3d(0.2, 0.1, 0)), perspective);
      const scoped = await offscreen(Sg({ Trafo: at, Billboard: true, PixelScale: 48, children: [Sg.Text(text)] } as never), lookAt(new V3d(3, 0.1, 0), new V3d(0.2, 0.1, 0)), perspective);
      try {
        const solid = (r: number, g: number, b: number, a: number) => a > 128;
        for (const eye of [new V3d(3, 0.1, 0), new V3d(0.2, 0.1, 9), new V3d(-2, 3, -4)]) {
          const v = lookAt(eye, new V3d(0.2, 0.1, 0));
          const a = boxOf(await own.draw(v), solid), b = boxOf(await scoped.draw(v), solid);
          expect(a.count).toBeGreaterThan(200);
          sameBox(b, a, `text from ${eye}`);
          expect(Math.abs(b.count - a.count)).toBeLessThanOrEqual(a.count * 0.03);
        }
        expect(scoped.errors).toEqual([]);
      } finally { own.dispose(); scoped.dispose(); }
    }, 60000);
  }

  it("a click hits the subtree where it is drawn, and its event frame is the turned one", async () => {
    const device = await requestRealDevice();
    try {
      const runtime = new Runtime({ device });
      const at = new V3d(1, 0.5, 0);
      let clicks = 0;
      const handler = (): void => { clicks++; };
      // a square of 30 px around the anchor, facing the camera
      const scene = Sg({
        Trafo: Trafo3d.rotation(new V3d(0, 1, 0), 0.3).mul(Trafo3d.translation(at)), Billboard: true, PixelScale: 30,
        OnClick: handler,
        children: [unlitGroup(rect(red, -0.5, -0.5, 0.5, 0.5))],
      } as never);
      // seen from the SIDE: without the scope the square would be edge-on
      const view = cval(lookAt(new V3d(6, 0.5, 0), new V3d(0, 0.5, 0)));
      const r = renderToPickable(runtime, device, scene, {
        size: AVal.constant({ width: W, height: H }), view, proj: AVal.constant(perspective),
      });
      r.framebuffer.acquire();   // (a target draws only while it is acquired)
      const frame = async (): Promise<void> => { r.framebuffer.getValue(AdaptiveToken.top); await device.queue.onSubmittedWorkDone(); };
      const hitAt = async (x: number, y: number) => (await r.pick.pickAt(x, y))?.hit;
      await frame();
      // the anchor is 1 unit in front of the look-at point, on the view axis: the frame's centre
      for (const [dx, dy] of [[0, 0], [12, 0], [-12, 0], [0, 12], [0, -12], [12, -12]]) {
        const hit = await hitAt(128 + dx!, 128 + dy!);
        expect(hit, `a pick ${dx}, ${dy} from the centre`).toBeDefined();
        const fn = hit!.scope.handlers[hit!.scope.handlers.length - 1]!.handlers.bubble!.OnClick as () => void;
        expect(fn).toBe(handler);
      }
      for (const [dx, dy] of [[19, 0], [-19, 0], [0, 19], [0, -19], [60, 40]]) {
        expect(await hitAt(128 + dx!, 128 + dy!), `a pick ${dx}, ${dy} from the centre`).toBeUndefined();
      }
      // the scope's local-to-world trafo (what an event's local coordinates go through):
      // the origin is the anchor, +x is the camera's right (world -z here), one unit is 30 px
      const hit = (await hitAt(128, 128))!;
      const m = AVal.force(hit.scope.model());
      const o = m.forward.transformPos(new V3d(0, 0, 0));
      expect(o.distance(at)).toBeLessThan(1e-9);
      const x = m.forward.transformPos(new V3d(1, 0, 0)).sub(o);
      // 5 away under 90 degrees: 128 px per 5 units, so 30 px are 30 * 5 / 128 units
      expect(Math.abs(x.length() - 30 * 5 / 128)).toBeLessThan(1e-6);
      expect(x.normalize().distance(new V3d(0, 0, -1))).toBeLessThan(1e-9);
      // and it follows the camera: from the other side, +x is world +z
      transact(() => { view.value = lookAt(new V3d(-4, 0.5, 0), new V3d(0, 0.5, 0)); });
      await frame();
      const hit2 = (await hitAt(128, 128))!;
      expect(hit2).toBeDefined();
      const m2 = AVal.force(hit2.scope.model());
      expect(m2.forward.transformPos(new V3d(1, 0, 0)).sub(at).normalize().distance(new V3d(0, 0, 1))).toBeLessThan(1e-9);
      expect(clicks).toBe(0);
      r.dispose();
    } finally { device.destroy(); }
  }, 60000);
});
