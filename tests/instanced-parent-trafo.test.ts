// Sg.Instanced without per-instance trafos under an Sg.Trafo: the leaf's model is the chain above the scope composed
// with the one inside it, as for any leaf. Only per-instance trafos pre-merge the subtree's trafos (applyInstancing's
// trafos branch), so a scope of plain attributes keeps its parent's model.
import { describe, expect, it } from "vitest";
import { AVal, HashMap } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d } from "@aardworx/wombat.base";
import type { BufferView, DrawCall, RenderTree } from "@aardworx/wombat.rendering/core";
import { ElementType, IBuffer, materializeRow } from "@aardworx/wombat.rendering/core";
import { stage } from "@aardworx/wombat.shader";
import { parseShader, type EntryRequest } from "@aardworx/wombat.shader/frontend";
import { Tf32, Vec, type Type } from "@aardworx/wombat.shader/ir";
import { __basePassTree } from "../src/scene/compile.js";
import { Sg, compileScene, __setRowLowering } from "../src/scene/index.js";
import type { SgNode } from "../src/scene/sg.js";
import { resetTemplates } from "../src/scene/template.js";

const draw: DrawCall = { kind: "non-indexed", vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 };
const view = (): BufferView => ({ buffer: AVal.constant(IBuffer.fromHost(new Float32Array(9).buffer)), elementType: ElementType.V3f });
const leaf = () => Sg.leaf({ vertexAttributes: HashMap.empty<string, BufferView>().add("Positions", view()), drawCall: AVal.constant(draw) });
const Tvec4f: Type = Vec(Tf32, 4);
function effect() {
  const source = `
    function vsMain(input: { Positions: V4f }): { gl_Position: V4f } {
      return { gl_Position: input.Positions };
    }
    function fsMain(input: {}): { Color: V4f } {
      return { Color: new V4f(1.0, 1.0, 1.0, 1.0) };
    }
  `;
  const entries: EntryRequest[] = [
    { name: "vsMain", stage: "vertex",
      inputs: [{ name: "Positions", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [{ name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] }] },
    { name: "fsMain", stage: "fragment", inputs: [], outputs: [{ name: "Color", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }] },
  ];
  return stage(parseShader({ source, entries }));
}

function leaves(tree: RenderTree): Array<RenderTree & { kind: "Leaf" }> {
  const out: Array<RenderTree & { kind: "Leaf" }> = [];
  const walk = (t: RenderTree): void => {
    if (t.kind === "Leaf") { out.push(t as RenderTree & { kind: "Leaf" }); return; }
    if (t.kind === "Ordered" || t.kind === "Unordered") { for (const c of (t as { children: readonly RenderTree[] }).children) walk(c); return; }
    if (t.kind === "Rows") {
      const set = (t as RenderTree & { kind: "Rows" }).set;
      for (const r of AVal.force((set.rows as unknown as { content: never }).content) as Iterable<never>) out.push({ kind: "Leaf", object: materializeRow(set, r) } as never);
      return;
    }
    if (t.kind === "UnorderedFromSet") for (const c of AVal.force((t as unknown as { children: { content: never } }).children.content) as Iterable<RenderTree>) walk(c);
  };
  walk(tree);
  return out;
}

/** The ModelTrafo of the one leaf a scene draws, with row lowering on or off. */
function modelOf(scene: ReturnType<typeof Sg.shader>, rows: boolean): Trafo3d {
  resetTemplates();
  __setRowLowering(rows);
  try {
    const list = AVal.force(compileScene(scene).content);
    const render = list.toArray().find((c: { kind: string }) => c.kind === "Render") as { tree: RenderTree };
    const found = leaves(__basePassTree(render.tree));
    expect(found.length).toBe(1);
    return AVal.force(found[0]!.object.uniforms.tryGet("ModelTrafo") as never) as Trafo3d;
  } finally {
    __setRowLowering(true);
  }
}

const instanced = (child: SgNode) =>
  Sg.instanced({ count: AVal.constant(2), attributes: HashMap.empty<string, BufferView>().add("Offset", view()) })(child);

describe("Sg.Instanced without trafos keeps the trafo above it", () => {
  for (const rows of [true, false]) {
    it(`a translation above the scope reaches the leaf (row lowering ${rows ? "on" : "off"})`, () => {
      const parent = Trafo3d.translation(new V3d(5, -2, 3));
      const model = modelOf(Sg.shader(effect(), Sg.trafo(parent, instanced(leaf()))), rows);
      expect(model.forward.equals(parent.forward), model.forward.toArray().join(",")).toBe(true);
    });

    it(`trafos above and inside the scope compose, the inner one first (row lowering ${rows ? "on" : "off"})`, () => {
      const parent = Trafo3d.translation(new V3d(5, 0, 0));
      const inner = Trafo3d.scaling(2, 2, 2);
      const model = modelOf(Sg.shader(effect(), Sg.trafo(parent, instanced(Sg.trafo(inner, leaf())))), rows);
      const expected = inner.mul(parent);
      expect(model.forward.equals(expected.forward), model.forward.toArray().join(",")).toBe(true);
    });
  }
});
