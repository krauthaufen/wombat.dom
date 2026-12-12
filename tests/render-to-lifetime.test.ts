// An offscreen target's render task lives exactly as long as the target is
// acquired: compiled by the first acquire, disposed by the last release.
// The runtime holds every compiled task (and through it the scene) until
// the task is disposed, so a target nobody uses must hold none.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import type { Runtime } from "@aardworx/wombat.rendering";

import { Sg } from "../src/scene/constructors.js";
import { renderSceneTo, renderToPickable } from "../src/scene/renderTo.js";

const g = globalThis as Record<string, unknown>;
g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008, INDEX: 0x0010, VERTEX: 0x0020,
  UNIFORM: 0x0040, STORAGE: 0x0080, INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
};
g.GPUShaderStage ??= { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };

/** A device whose every call answers with another stand-in: nothing here draws. */
function standIn(): unknown {
  const target = function () { /* callable */ };
  return new Proxy(target, {
    get: (_t, key) => key === "then" ? undefined : key === Symbol.toPrimitive ? () => 1 : key === "width" || key === "height" ? 16 : standIn(),
    apply: () => standIn(),
  });
}

/** A runtime that counts the tasks it holds and the frames they ran. */
function countingRuntime() {
  const counts = { live: 0, compiled: 0, runs: 0 };
  const runtime = {
    compile: () => {
      counts.live++; counts.compiled++;
      let disposed = false;
      return {
        run() { counts.runs++; },
        dispose() { if (!disposed) { disposed = true; counts.live--; } },
      };
    },
  } as unknown as Runtime;
  return { runtime, counts };
}

const size = AVal.constant({ width: 16, height: 16 });
const targets = {
  renderSceneTo: (runtime: Runtime) => renderSceneTo(runtime, standIn() as GPUDevice, Sg.empty, { size }),
  renderToPickable: (runtime: Runtime) => renderToPickable(runtime, standIn() as GPUDevice, Sg.empty, { size }),
};

for (const [name, make] of Object.entries(targets)) {
  describe(`${name} — the task's lifetime is the target's ref-count`, () => {
    it("holds no task before the first acquire", () => {
      const { runtime, counts } = countingRuntime();
      make(runtime);
      expect(counts.live).toBe(0);
    });

    it("compiles with the first acquire and disposes with the last release", () => {
      const { runtime, counts } = countingRuntime();
      const r = make(runtime);
      const a = r.color(), b = r.color();
      a.acquire();
      expect(counts.live).toBe(1);
      b.acquire();
      expect(counts.live).toBe(1);
      a.release();
      expect(counts.live).toBe(1);
      b.release();
      expect(counts.live).toBe(0);
    });

    it("renders while acquired, and again after a release and a new acquire", () => {
      const { runtime, counts } = countingRuntime();
      const r = make(runtime);
      r.framebuffer.acquire();
      r.framebuffer.getValue(AdaptiveToken.top);
      expect(counts.runs).toBe(1);
      r.framebuffer.release();
      r.framebuffer.acquire();
      expect(counts.compiled).toBe(2);
      r.framebuffer.getValue(AdaptiveToken.top);
      expect(counts.runs).toBe(2);
      r.framebuffer.release();
      expect(counts.live).toBe(0);
    });

    it("dispose ends the task at once, and a later acquire compiles none", () => {
      const { runtime, counts } = countingRuntime();
      const r = make(runtime);
      r.framebuffer.acquire();
      r.dispose();
      expect(counts.live).toBe(0);
      r.framebuffer.release();
      r.framebuffer.acquire();
      expect(counts.live).toBe(0);
      r.framebuffer.release();
    });
  });
}

describe("renderToPickable — the pick texture follows the producer", () => {
  it("is a stand-in while the target is not acquired, the producer's while it is", () => {
    const { runtime } = countingRuntime();
    const made: unknown[] = [];
    const device = new Proxy(standIn() as object, {
      get: (t, key) => key === "createTexture"
        ? (d: { label?: string }) => { const tex = { label: d.label, width: 1, height: 1, destroy() { /* freed */ } }; made.push(tex); return tex; }
        : Reflect.get(t, key),
    }) as unknown as GPUDevice;
    const r = renderToPickable(runtime, device, Sg.empty, { size });
    const idle = r.pickTexture.getValue(AdaptiveToken.top);
    expect(idle.label).toBe("renderToPickable.pickTexture.idle");
    r.framebuffer.acquire();
    expect(r.pickTexture.getValue(AdaptiveToken.top)).not.toBe(idle);
    r.framebuffer.release();
    expect(r.pickTexture.getValue(AdaptiveToken.top)).toBe(idle);
  });
});
