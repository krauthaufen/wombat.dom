// A RenderControl and a lost device (real GPU). A control given a device and
// runtime by its owner (an app shell sharing one device among its controls)
// stays stopped when that device is lost and requests none of its own: the
// owner asks for the next device and mounts the control anew. A control that
// requested its own device still requests the next one itself.

import { describe, expect, it } from "vitest";
import { Runtime } from "@aardworx/wombat.rendering/runtime";

// the built package: native browser ESM needs the shader-marker imports the build strips
import { mount } from "../dist/index.js";
import { jsx } from "../dist/jsx-runtime.js";
import { RenderControl, Sg } from "../dist/scene/index.js";
import { requestRealDevice } from "./_realGpu.js";

const frames = (count: number): Promise<void> =>
  new Promise((resolve) => {
    let left = count;
    const step = (): void => { if (--left <= 0) resolve(); else requestAnimationFrame(step); };
    requestAnimationFrame(step);
  });

const until = async (check: () => boolean, ms = 5000): Promise<boolean> => {
  const began = performance.now();
  while (!check()) {
    if (performance.now() - began > ms) return false;
    await frames(1);
  }
  return true;
};

const shown = (): HTMLDivElement => {
  const root = document.createElement("div");
  root.style.cssText = "width:64px;height:64px";
  document.body.appendChild(root);
  return root;
};

const current = (): GPUDevice | undefined => (globalThis as { __wombatDevice?: GPUDevice }).__wombatDevice;

describe("RenderControl and a lost device (real GPU)", () => {
  it("a control given a device stops when it is lost and requests none of its own", async () => {
    const device = await requestRealDevice();
    const runtime = new Runtime({ device });
    const root = shown();
    let ready = false;
    const handle = mount(root, jsx(RenderControl, { scene: Sg.empty, device, runtime, onReady: () => { ready = true; } }) as never);
    const gpu = navigator.gpu as { requestAdapter: GPU["requestAdapter"] };
    const request = gpu.requestAdapter;
    let asked = 0;
    try {
      expect(await until(() => ready)).toBe(true);
      gpu.requestAdapter = function (this: GPU, ...given) { asked++; return request.apply(this, given); };
      device.destroy();
      await device.lost;
      await frames(30);
      expect(asked).toBe(0);
      expect(current()).toBe(device);
    } finally {
      gpu.requestAdapter = request;
      handle.dispose();
      root.remove();
      runtime.disposeAll();
    }
  }, 30000);

  it("a control that requested its own device requests the next one when it is lost", async () => {
    const root = shown();
    let ready = 0;
    const handle = mount(root, jsx(RenderControl, { scene: Sg.empty, onReady: () => { ready++; } }) as never);
    try {
      expect(await until(() => ready === 1)).toBe(true);
      const first = current()!;
      first.destroy();
      expect(await until(() => ready === 2 && current() !== first)).toBe(true);
    } finally {
      handle.dispose();
      root.remove();
    }
  }, 30000);
});
