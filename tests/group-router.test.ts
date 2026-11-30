// A changeable unordered group is lowered by ONE reader (the router in
// compile.ts) instead of a chain of set operators. The chain is still
// what constant groups use, and it stays switchable for this test: the
// same scene, edited the same way, must give the same row sets, classic
// subtrees and pick registrations either way — with rows of two plans, a
// classic child, a split child, removals and re-additions.

import { __basePassTree, __setFusedGroups } from "../src/scene/compile.js";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AVal, HashMap, cset, cval, transact } from "@aardworx/wombat.adaptive";
import { stage, type Effect } from "@aardworx/wombat.shader";
import { parseShader, type EntryRequest } from "@aardworx/wombat.shader/frontend";
import { Tf32, Vec, type Type } from "@aardworx/wombat.shader/ir";
import { IBuffer, ElementType } from "@aardworx/wombat.rendering/core";
import type { BufferView, DrawCall, RenderTree } from "@aardworx/wombat.rendering/core";
import { Sg, compileScene, resetEfficiency, __setRowLowering, type SgNode } from "../src/scene/index.js";
import { PickRegistry } from "../src/scene/picking/registry.js";
import { resetTemplates } from "../src/scene/template.js";

const dummyDraw: DrawCall = { kind: "non-indexed", vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 };
function leaf(): SgNode {
  const view: BufferView = { buffer: AVal.constant(IBuffer.fromHost(new Float32Array(9).buffer)), elementType: ElementType.V3f };
  return Sg.leaf({ vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", view), drawCall: AVal.constant(dummyDraw) });
}
const Tvec4f: Type = Vec(Tf32, 4);
function eff(): Effect {
  const source = `
    function vsMain(input: { Positions: V4f }): { gl_Position: V4f } {
      return { gl_Position: input.Positions };
    }
    function fsMain(input: {}): { Color: V4f } {
      return { Color: new V4f(1.0, 1.0, 1.0, 1.0) };
    }
  `;
  const entries: EntryRequest[] = [
    {
      name: "vsMain", stage: "vertex",
      inputs: [{ name: "Positions", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [{ name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] }],
    },
    { name: "fsMain", stage: "fragment", inputs: [], outputs: [{ name: "Color", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }] },
  ];
  return stage(parseShader({ source, entries }));
}

/** What the group's tree holds now: rows per set (sorted), classic subtrees, row sets named by the classic set. */
function parts(tree: RenderTree): { rows: number[]; classic: number; moreSets: number; pickIds: number[] } {
  expect(tree.kind).toBe("Unordered");
  const kids = (tree as RenderTree & { kind: "Unordered" }).children;
  const rowsNode = kids.find((k) => k.kind === "Rows") as RenderTree & { kind: "Rows" };
  const setNode = kids.find((k) => k.kind === "UnorderedFromSet") as RenderTree & { kind: "UnorderedFromSet" };
  const rowsOf = (n: RenderTree & { kind: "Rows" }): { pickId?: number }[] =>
    [...(AVal.force((n.set.rows as unknown as { content: never }).content) as Iterable<{ pickId?: number }>)];
  const inSet = [...(AVal.force((setNode as unknown as { children: { content: never } }).children.content) as Iterable<RenderTree>)]
    .filter((t) => t.kind !== "Empty");
  const more = inSet.filter((t) => t.kind === "Rows") as Array<RenderTree & { kind: "Rows" }>;
  const sets = [rowsOf(rowsNode), ...more.map(rowsOf)];
  return {
    rows: sets.map((s) => s.length).sort((a, b) => a - b),
    classic: inSet.filter((t) => t.kind !== "Rows").length,
    moreSets: more.length,
    pickIds: sets.flat().map((r) => r.pickId ?? -1).filter((id) => id >= 0).sort((a, b) => a - b),
  };
}

/** The scene and its edits, built afresh for each way of lowering. */
function run(fused: boolean): unknown[] {
  resetTemplates(); resetEfficiency(); __setRowLowering(true); __setFusedGroups(fused);
  const click = (): void => {};
  const a = (i: number): SgNode => Sg.uniform({ LineColor: AVal.init(i) }, Sg.onClick(click)(leaf()));
  const b = (i: number): SgNode => Sg.uniform({ OtherName: AVal.init(i) }, leaf());          // a second plan
  const swap = cval<SgNode>(leaf());
  const classic = (): SgNode => Sg.adaptive(swap);                                             // a classic subtree
  const split = (i: number): SgNode => Sg.unordered([a(i), a(i + 1), b(i + 2)]);               // a split child
  const as = [a(1), a(2), a(3), a(4)], bs = [b(10), b(11)], c1 = classic(), s1 = split(20), s2 = split(30);
  const set = cset<SgNode>([as[0]!, as[1]!, bs[0]!]);
  const registry = new PickRegistry();
  const cmds = compileScene(Sg.shader(eff(), Sg.unordered(set)), { picking: { registry } });
  const tree = (): RenderTree => {
    const render = AVal.force(cmds.content).toArray().find((c: { kind: string }) => c.kind === "Render") as { tree: RenderTree };
    return __basePassTree(render.tree);
  };
  const out: unknown[] = [];
  const snap = (): void => { out.push({ ...parts(tree()), registered: registry.size() }); };
  snap();
  transact(() => { set.add(as[2]!); set.add(bs[1]!); set.add(c1); });
  snap();
  transact(() => { set.add(s1); });
  snap();
  transact(() => { set.remove(as[0]!); set.remove(bs[0]!); set.add(as[3]!); });
  snap();
  transact(() => { set.remove(s1); set.add(s2); set.remove(c1); });
  snap();
  // the same node out and in again within one change, and a node that left comes back
  transact(() => { set.remove(as[1]!); set.add(as[1]!); set.add(as[0]!); });
  snap();
  transact(() => { set.clear(); });
  snap();
  transact(() => { set.add(as[0]!); set.add(c1); set.add(bs[0]!); });
  snap();
  return out;
}

beforeEach(() => { resetTemplates(); resetEfficiency(); __setRowLowering(true); __setFusedGroups(true); });
afterEach(() => { __setFusedGroups(true); });

describe("changeable unordered group: one reader, routed", () => {
  it("gives what the chain of set operators gives, through every edit", () => {
    const chained = run(false);
    const fused = run(true);
    expect(fused).toEqual(chained);
    // (and the scene is what it is meant to be: rows of two plans, a classic child, split leaves)
    const first = fused[0] as ReturnType<typeof parts> & { registered: number };
    expect(first.rows).toEqual([1, 2]);
    expect(first.classic).toBe(0);
    const withSplit = fused[2] as ReturnType<typeof parts> & { registered: number };
    expect(withSplit.rows).toEqual([3, 5]);     // b: 2 + 1 split, a: 3 + 2 split
    expect(withSplit.classic).toBe(1);
    const cleared = fused[6] as ReturnType<typeof parts> & { registered: number };
    expect(cleared.rows.reduce((x, y) => x + y, 0)).toBe(0);
    expect(cleared.classic).toBe(0);
    expect(cleared.registered).toBe(0);
  });
});
