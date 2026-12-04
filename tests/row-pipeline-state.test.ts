// A row draws with its set's template pipeline state, so children whose own scopes set a pipeline state reactively
// (an aval: a hole of their template, not part of its key) may share a row set only with children holding the same
// avals. Two children alike but for their own reactive DepthTest drew both with the first one's compare: a disc drawn
// twice, full where nothing is in front of it and faint where something is, lost its faint draw.

import { __basePassTree } from "../src/scene/compile.js";
import { beforeEach, describe, expect, it } from "vitest";
import { AVal, HashMap, cval } from "@aardworx/wombat.adaptive";
import { stage, type Effect } from "@aardworx/wombat.shader";
import { parseShader, type EntryRequest } from "@aardworx/wombat.shader/frontend";
import { Tf32, Vec, type Type } from "@aardworx/wombat.shader/ir";
import { IBuffer, ElementType } from "@aardworx/wombat.rendering/core";
import type { BufferView, DrawCall, RenderObject, RenderTree } from "@aardworx/wombat.rendering/core";
import { Sg, compileScene, resetEfficiency, __setRowLowering } from "../src/scene/index.js";
import { resetTemplates } from "../src/scene/template.js";

const dummyDraw: DrawCall = { kind: "non-indexed", vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 };
function leaf(): ReturnType<typeof Sg.leaf> {
  return Sg.leaf({
    vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", {
      buffer: AVal.constant(IBuffer.fromHost(new Float32Array(9).buffer)), elementType: ElementType.V3f,
    }),
    drawCall: AVal.constant(dummyDraw),
  });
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

/** The depth compare each draw of the tree is drawn with: a leaf's own, a row set's template's for each of its rows. */
function comparesOf(tree: RenderTree): string[] {
  const out: string[] = [];
  const compare = (ro: RenderObject) => String(AVal.force(ro.pipelineState.depth!.compare));
  const walk = (t: RenderTree): void => {
    switch (t.kind) {
      case "Leaf": out.push(compare(t.object)); return;
      case "Rows": {
        const rows = [...(AVal.force((t.set.rows as unknown as { content: never }).content) as Iterable<unknown>)];
        for (let i = 0; i < rows.length; i++) out.push(compare(t.set.template!));
        return;
      }
      case "Unordered": case "Ordered": for (const c of t.children) walk(c); return;
      case "UnorderedFromSet": case "OrderedFromList": {
        const kids = AVal.force((t as unknown as { children: { content: never } }).children.content) as Iterable<RenderTree>;
        for (const c of kids) walk(c);
        return;
      }
      case "Empty": return;
      default: throw new Error(`unexpected tree ${t.kind}`);
    }
  };
  walk(tree);
  return out.sort();
}

function drawnCompares(scene: Parameters<typeof compileScene>[0]): string[] {
  const render = AVal.force(compileScene(scene, {}).content).toArray().find((c: { kind: string }) => c.kind === "Render") as { tree: RenderTree };
  return comparesOf(__basePassTree(render.tree));
}

beforeEach(() => { resetTemplates(); resetEfficiency(); __setRowLowering(true); });

describe("a row set's pipeline state", () => {
  it("is each child's own where children set a pipeline state reactively", () => {
    const full = cval<"greater-equal" | "less">("greater-equal");
    const faint = cval<"greater-equal" | "less">("less");
    const e = eff();
    const scene = Sg.shader(e, Sg.unordered([Sg.depthTest(full)(leaf()), Sg.depthTest(faint)(leaf())]));
    expect(drawnCompares(scene)).toEqual(["greater-equal", "less"]);
  });

  it("is shared by children holding the same aval", () => {
    const shared = cval<"greater-equal" | "less">("less");
    const scene = Sg.shader(eff(), Sg.unordered([Sg.depthTest(shared)(leaf()), Sg.depthTest(shared)(leaf()), Sg.depthTest(shared)(leaf())]));
    expect(drawnCompares(scene)).toEqual(["less", "less", "less"]);
  });
});
