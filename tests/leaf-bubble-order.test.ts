// A scene leaf's events bubble to the DOM handlers in the order they came, per pointer, whichever pick settles first.
// The DOM handlers (a camera controller's drag, a gizmo) apply each move against the last one they saw, so a move
// handled after a later one leaves the drag where that earlier move was.

import { afterEach, describe, expect, it, vi } from "vitest";

import { RegionRouter, type SceneLeaf } from "../src/eventRouter.js";

function pointer(el: Element, type: string, x: number, pointerId = 1): void {
  const Ctor = (globalThis as { PointerEvent?: typeof PointerEvent }).PointerEvent
            ?? (globalThis as { MouseEvent: typeof MouseEvent }).MouseEvent;
  const ev = new Ctor(type, { clientX: x, clientY: 0, bubbles: true, cancelable: true }) as PointerEvent;
  Object.defineProperty(ev, "pointerId", { value: pointerId, configurable: true });
  el.dispatchEvent(ev);
}

async function flush(): Promise<void> {
  for (let i = 0; i < 10; i++) await Promise.resolve();
}

/** root > ancestor > canvas, the canvas a scene leaf whose picks settle when the test says: `picks[i]` settles the
 *  i-th event's. The ancestor's bubble handlers log what they see. */
function harness() {
  const root = document.createElement("div");
  const ancestor = document.createElement("div");
  const canvas = document.createElement("canvas");
  root.appendChild(ancestor);
  ancestor.appendChild(canvas);
  document.body.appendChild(root);
  const router = new RegionRouter(root);
  const picks: Array<() => void> = [];
  const leaf: SceneLeaf = {
    dispatch: (name) => {
      if (name === "pointercancel") return;
      return new Promise<void>((resolve) => { picks.push(resolve); });
    },
  };
  router.registerSceneLeaf(canvas, leaf);
  const seen: string[] = [];
  for (const name of ["pointerdown", "pointermove", "pointerup", "pointercancel"] as const) {
    router.registerHandler(ancestor, "bubble", name, (ev) => {
      const p = ev as PointerEvent;
      seen.push(`${name} ${p.clientX}${p.pointerId === 1 ? "" : ` (pointer ${p.pointerId})`}`);
    });
  }
  return { root, canvas, router, picks, seen };
}

afterEach(() => { vi.useRealTimers(); document.body.innerHTML = ""; });

describe("a scene leaf's DOM bubble keeps each pointer's event order", () => {
  it("two moves whose picks settle in reverse bubble in the order they came", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointermove", 10);
    pointer(canvas, "pointermove", 20);
    picks[1]!();
    await flush();
    picks[0]!();
    await flush();
    expect(seen).toEqual(["pointermove 10", "pointermove 20"]);
  });

  it("a move whose pick runs past the cap bubbles at the cap, and the next one, settled at once, after it", async () => {
    vi.useFakeTimers();
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointermove", 10);
    pointer(canvas, "pointermove", 20);
    picks[1]!();
    await flush();
    expect(seen).toEqual([]);
    await vi.advanceTimersByTimeAsync(250);
    expect(seen).toEqual(["pointermove 10", "pointermove 20"]);
  });

  it("a drag's down, moves and up bubble in order whatever order their picks settle in", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    for (const x of [10, 20, 30]) pointer(canvas, "pointermove", x);
    pointer(canvas, "pointerup", 30);
    for (const i of [3, 1, 4, 0, 2]) { picks[i]!(); await flush(); }
    expect(seen).toEqual(["pointerdown 0", "pointermove 10", "pointermove 20", "pointermove 30", "pointerup 30"]);
  });

  it("a cancel the scene takes at once still bubbles after the moves before it", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointermove", 10);
    pointer(canvas, "pointercancel", 10);
    expect(seen).toEqual([]);
    picks[0]!();
    await flush();
    expect(seen).toEqual(["pointermove 10", "pointercancel 10"]);
  });

  it("a cancel with nothing before it bubbles at once, inside its own dispatch", () => {
    const { canvas, seen } = harness();
    pointer(canvas, "pointercancel", 10);
    expect(seen).toEqual(["pointercancel 10"]);
  });

  it("another pointer's events do not wait for this pointer's pick", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointermove", 10, 1);
    pointer(canvas, "pointermove", 20, 2);
    picks[1]!();
    await flush();
    expect(seen).toEqual(["pointermove 20 (pointer 2)"]);
    picks[0]!();
    await flush();
    expect(seen).toEqual(["pointermove 20 (pointer 2)", "pointermove 10"]);
  });
});
