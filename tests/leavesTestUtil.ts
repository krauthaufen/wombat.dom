// The render objects a scene lowers to (base pass), for tests.
import { AVal } from "@aardworx/wombat.adaptive";
import { materializeRow } from "@aardworx/wombat.rendering/core";
import type { RenderObject, RenderTree } from "@aardworx/wombat.rendering/core";
import { compileScene } from "../src/scene/index.js";
import { __basePassTree } from "../src/scene/compile.js";

export function leavesOf(scene: unknown, opts: Parameters<typeof compileScene>[1] = {}): RenderObject[] {
  const cmds = compileScene(scene as never, opts);
  const render = AVal.force(cmds.content).toArray().find((c: { kind: string }) => c.kind === "Render") as { tree: RenderTree };
  const out: RenderObject[] = [];
  const walk = (t: RenderTree): void => {
    if (t.kind === "Leaf") { out.push(t.object); return; }
    const children = (t as { children?: unknown }).children;
    if (Array.isArray(children)) { for (const c of children) walk(c as RenderTree); return; }
    if (t.kind === "Empty") return;
    if (t.kind === "Rows") {
      const rows = AVal.force((t.set.rows as unknown as { content: never }).content) as Iterable<never>;
      for (const r of rows) out.push(materializeRow(t.set, r));
      return;
    }
    if (t.kind === "Adaptive") { walk(AVal.force(t.tree)); return; }
    if (t.kind === "Guarded") { walk(t.child); return; }
    if (t.kind === "OrderedFromList" || t.kind === "UnorderedFromSet") {
      for (const c of AVal.force((t.children as unknown as { content: never }).content) as Iterable<RenderTree>) walk(c);
      return;
    }
    throw new Error(`unexpected render tree node ${t.kind}`);
  };
  walk(__basePassTree(render.tree));
  return out;
}

