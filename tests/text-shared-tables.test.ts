// The glyph tables of a font (vertices, indices, the SDF's storage buffers)
// are one set of buffers for all its texts: the heap shares an allocation by
// its aval, so a text with avals of its own would upload the whole atlas
// again.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
// @ts-expect-error no type declarations in this package
import * as opentype from "opentype.js";
import { AVal } from "@aardworx/wombat.adaptive";
import { Font } from "@aardworx/wombat.base/font";
import type { IBuffer, RenderObject } from "@aardworx/wombat.rendering/core";

import { Sg } from "../src/scene/index.js";
import { leavesOf } from "./leavesTestUtil.js";

// (parsed here: see text-facing.test.ts)
const bytes = readFileSync(resolve(process.cwd(), "examples/path-rendering/src/lato.ttf"));
const parse: (b: ArrayBuffer) => unknown = (opentype.default ?? opentype).parse;
const newFont = (): Font => new (Font as unknown as new (raw: unknown) => Font)(
  parse(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer));

/** The avals of a draw's glyph tables, by name: all but its instance offsets. */
function tablesOf(ro: RenderObject): Map<string, object> {
  const tables = new Map<string, object>([["indices", ro.indices!.buffer]]);
  for (const name of ro.vertexAttributes.names()) tables.set(name, ro.vertexAttributes.tryGet(name)!.buffer);
  ro.storageBuffers?.iter((name, buffer) => { tables.set(name, buffer); });
  return tables;
}
const bytesIn = (ros: readonly RenderObject[]): number => {
  const buffers = new Set(ros.flatMap((ro) => [...tablesOf(ro).values()]));
  return [...buffers].reduce((sum, b) => sum + (AVal.force(b as never) as IBuffer).sizeBytes, 0);
};

for (const mode of [{ aa: "none" }, { aa: "alpha-blending" }, { aa: "none", wireframe: true }] as const) {
  describe(`Sg.Text's glyph tables (${JSON.stringify(mode)})`, () => {
    it("are the same buffers for every text of a font, whatever it says", () => {
      const font = newFont();
      const first = leavesOf(Sg.Text({ font, text: "HOUSE", ...mode }));
      const second = leavesOf(Sg.Text({ font, text: "SHOE HOUSE", pixelSize: 16, ...mode }));
      expect(first.length).toBe(5);
      expect(second.length).toBe(5);
      for (const ro of [...first, ...second]) for (const [name, table] of tablesOf(ro)) expect(table, name).toBe(tablesOf(first[0]!).get(name));
      expect(bytesIn([...first, ...second])).toBe(bytesIn(first));
    });

    it("are made anew for a text with a glyph they lack, and stay with the texts before it", () => {
      const font = newFont();
      const before = leavesOf(Sg.Text({ font, text: "HOUSE", ...mode }))[0]!;
      const was = tablesOf(before);
      const after = leavesOf(Sg.Text({ font, text: "MOUSE", ...mode }))[0]!;
      for (const [name, table] of tablesOf(after)) expect(table, name).not.toBe(was.get(name));
      for (const [name, table] of tablesOf(before)) expect(table, name).toBe(was.get(name));
      expect(bytesIn([after])).toBeGreaterThan(bytesIn([before]));
      const again = leavesOf(Sg.Text({ font, text: "HOUSE", ...mode }))[0]!;
      for (const [name, table] of tablesOf(again)) expect(table, name).toBe(tablesOf(after).get(name));
    });
  });
}
