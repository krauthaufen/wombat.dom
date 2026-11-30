// A camera matrix passed through `Uniform` is called out, once per name.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AVal } from "@aardworx/wombat.adaptive";
import { Trafo3d, V4f } from "@aardworx/wombat.base";
import { Sg, setCameraUniformWarning } from "../src/scene/index.js";
import { __resetCameraUniformWarning } from "../src/scene/cameraUniformWarning.js";

let warn: { mock: { calls: unknown[][] }; mockClear(): void; mockRestore(): void };
const said = (): string[] => warn.mock.calls.map((c) => String(c[0]));
const withUniform = (u: Record<string, unknown>): unknown => Sg.uniform(u, Sg.Box({}) as never);

beforeEach(() => {
  __resetCameraUniformWarning();
  setCameraUniformWarning(true);
  warn = vi.spyOn(console, "warn").mockImplementation(() => {}) as never;
});
afterEach(() => warn.mockRestore());

describe("camera uniform warning", () => {
  it("a derived name passed by hand", () => {
    withUniform({ ViewProjTrafo: AVal.constant(Trafo3d.identity) });
    expect(said()).toHaveLength(1);
    expect(said()[0]).toContain('"ViewProjTrafo" is passed by hand');
  });

  it("another spelling of a camera matrix, naming the uniform to read", () => {
    for (const [name, real] of [["ViewProj", "ViewProjTrafo"], ["MVP", "ModelViewProjTrafo"], ["view_matrix", "ViewTrafo"],
      ["ProjectionMatrix", "ProjTrafo"], ["InvViewProj", "ViewProjTrafoInv"], ["ViewProjMatrixInv", "ViewProjTrafoInv"], ["cameraPos", "CameraLocation"]] as const) {
      warn.mockClear();
      withUniform({ [name]: AVal.constant(Trafo3d.identity) });
      expect(said(), name).toHaveLength(1);
      expect(said()[0], name).toContain(`can read "${real}"`);
    }
  });

  it("once per name", () => {
    withUniform({ ViewProj: 1 });
    withUniform({ ViewProj: 2 });
    expect(said()).toHaveLength(1);
  });

  it("says nothing for ordinary uniforms, also ones that only start alike", () => {
    withUniform({
      Tint: new V4f(1, 0, 0, 1), LightLocation: 1, ViewportSize: 1, ModelTrafo: 1, LightViewProjTrafo: 1,
      ViewportScale: 1, ProjectorTexture: 1, Viewer: 1, p: 1, v: 1, PointSize: 1, Phase: 1,
    });
    expect(said()).toEqual([]);
  });

  it("can be turned off", () => {
    setCameraUniformWarning(false);
    withUniform({ ViewProjTrafo: 1, MVP: 1 });
    expect(said()).toEqual([]);
  });
});
