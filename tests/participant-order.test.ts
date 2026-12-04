// A DOM participant gets a pointer's events in the order they came. A participant that claims the pointer on its
// press gets the moves after the claim straight away, skipping the scene pick, without waiting for picks still on
// their way: a drag follows the pointer however long picks take. A move dispatched before the claim whose pick lands
// after a later event was delivered is dropped, as any overtaken move is: a drag handler applies each move against the
// last one it saw, so delivering it would end the drag at the overtaken move.

import { afterEach, describe, expect, it, vi } from "vitest";
import { Trafo3d } from "@aardworx/wombat.base";

import { RegionRouter } from "../src/eventRouter.js";
import { PickDispatcher, type DomParticipantHandle } from "../src/scene/picking/dispatcher.js";
import { PickRegistry } from "../src/scene/picking/registry.js";
import { noPixel } from "./pickArgminTestUtil.js";
import type { PickArgminResult } from "../src/scene/picking/pickArgminCompute.js";

function pointer(el: Element, type: string, x: number, button = 1, id = 1): void {
  const Ctor = (globalThis as { PointerEvent?: typeof PointerEvent }).PointerEvent
            ?? (globalThis as { MouseEvent: typeof MouseEvent }).MouseEvent;
  const ev = new Ctor(type, { clientX: x, clientY: 10, bubbles: true, cancelable: true, button }) as PointerEvent;
  Object.defineProperty(ev, "pointerId", { value: id, configurable: true });
  Object.defineProperty(ev, "pointerType", { value: "mouse", configurable: true });
  el.dispatchEvent(ev);
}

async function flush(): Promise<void> {
  for (let i = 0; i < 12; i++) await Promise.resolve();
}

/** root > canvas with a router and the dispatcher in region mode, whose picks settle when the test says (`picks[i]`
 *  settles the i-th pick, a miss). One participant claims the pointer on its press, as a capturing press listener
 *  does, and logs what it gets. */
function harness() {
  const root = document.createElement("div");
  const canvas = document.createElement("canvas");
  canvas.width = 200; canvas.height = 100;
  canvas.getBoundingClientRect = (): DOMRect => {
    const r = { x: 0, y: 0, top: 0, left: 0, right: 200, bottom: 100, width: 200, height: 100 };
    return { ...r, toJSON: () => r } as DOMRect;
  };
  root.appendChild(canvas);
  document.body.appendChild(root);
  const router = new RegionRouter(root);
  const d = new PickDispatcher(new PickRegistry(), () => Trafo3d.identity, () => Trafo3d.identity, () => canvas.getBoundingClientRect());
  const picks: Array<() => void> = [];
  const resolvePixel = (): Promise<PickArgminResult | undefined> =>
    new Promise((resolve) => { picks.push(() => resolve(noPixel())); });
  d.attach(canvas, resolvePixel, { region: router });
  const seen: string[] = [];
  const log = (name: string) => (e: Event): void => { seen.push(`${name} ${(e as PointerEvent).clientX}`); };
  let handle: DomParticipantHandle | undefined;
  handle = d.registerDomParticipant({
    bubble: {
      pointerdown: (e) => { log("down")(e); handle?.capturePointer((e as PointerEvent).pointerId); },
      pointermove: log("move"),
      pointerup: log("up"),
      pointercancel: log("cancel"),
    },
  });
  return { canvas, picks, seen };
}

afterEach(() => { vi.useRealTimers(); document.body.innerHTML = ""; });

describe("a DOM participant keeps a pointer's event order", () => {
  it("a move after the press's claim is delivered at once, and a move before it whose pick lands later is dropped", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    pointer(canvas, "pointermove", 10);
    picks[0]!();
    await flush();
    expect(seen).toEqual(["down 0"]);
    pointer(canvas, "pointermove", 20);
    expect(seen).toEqual(["down 0", "move 20"]);
    picks[1]!();
    await flush();
    expect(seen).toEqual(["down 0", "move 20"]);
  });

  it("a move before the claim whose pick lands first is delivered before the moves after it", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    pointer(canvas, "pointermove", 10);
    picks[0]!();
    picks[1]!();
    await flush();
    pointer(canvas, "pointermove", 20);
    expect(seen).toEqual(["down 0", "move 10", "move 20"]);
  });

  it("a claimed move with nothing pending before it is delivered inside its own dispatch", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    picks[0]!();
    await flush();
    pointer(canvas, "pointermove", 20);
    expect(seen).toEqual(["down 0", "move 20"]);
  });

  it("a pick that never settles holds none of the moves after it", async () => {
    vi.useFakeTimers();
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    pointer(canvas, "pointermove", 10);
    picks[0]!();
    await flush();
    pointer(canvas, "pointermove", 20);
    pointer(canvas, "pointermove", 30);
    expect(seen).toEqual(["down 0", "move 20", "move 30"]);
  });

  it("another pointer's move whose pick lands after this pointer's claimed move is still delivered", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    picks[0]!();
    await flush();
    pointer(canvas, "pointermove", 15, 1, 2);
    pointer(canvas, "pointermove", 20);
    picks[1]!();
    await flush();
    expect(seen).toEqual(["down 0", "move 20", "move 15"]);
  });

  it("a cancel is delivered at once, and a move before it whose pick lands later is dropped", async () => {
    const { canvas, picks, seen } = harness();
    pointer(canvas, "pointerdown", 0);
    pointer(canvas, "pointermove", 10);
    picks[0]!();
    await flush();
    pointer(canvas, "pointercancel", 10);
    expect(seen).toEqual(["down 0", "cancel 10"]);
    picks[1]!();
    await flush();
    expect(seen).toEqual(["down 0", "cancel 10"]);
  });
});
