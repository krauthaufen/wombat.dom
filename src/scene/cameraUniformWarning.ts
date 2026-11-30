// A warning for the most common way to work against the renderer: handing
// it a camera matrix as a uniform.
//
// The camera trafos and everything derived from them (`ViewProjTrafo`,
// `ModelViewProjTrafo`, the inverses, `NormalMatrix`, `CameraLocation`) are
// uniforms a shader may read without anyone supplying them: they are
// derived per leaf on the GPU from the leaf's model trafo and the scope's
// camera. A value passed through `Uniform` under one of these names
// REPLACES that, and one passed under a name of its own (`ViewProj`, `MVP`)
// duplicates it; either way it is computed on the CPU and uploaded on every
// camera move, per leaf if it involves the model.
//
// Checked where a uniform bag is built, by name only, and said once per
// name. The check is one Map lookup per uniform.

/** Names the renderer derives from the camera (`LightLocation`, `ViewportSize` and `ModelTrafo` are left to the caller). */
const DERIVED = new Set<string>([
  "ViewTrafo", "ProjTrafo", "ModelViewTrafo", "ViewProjTrafo", "ModelViewProjTrafo",
  "ViewTrafoInv", "ProjTrafoInv", "ModelViewTrafoInv", "ViewProjTrafoInv", "ModelViewProjTrafoInv",
  "NormalMatrix", "CameraLocation",
]);

/** Other spellings of the same things, compared without case, `_`, and a trailing `Trafo` / `Matrix` / `Mat`. */
const ALIASES = new Map<string, string>([
  ["view", "ViewTrafo"], ["v", "ViewTrafo"],
  ["proj", "ProjTrafo"], ["projection", "ProjTrafo"], ["p", "ProjTrafo"],
  ["viewproj", "ViewProjTrafo"], ["viewprojection", "ViewProjTrafo"], ["vp", "ViewProjTrafo"],
  ["modelview", "ModelViewTrafo"], ["mv", "ModelViewTrafo"],
  ["modelviewproj", "ModelViewProjTrafo"], ["modelviewprojection", "ModelViewProjTrafo"], ["mvp", "ModelViewProjTrafo"],
  ["viewinv", "ViewTrafoInv"], ["projinv", "ProjTrafoInv"], ["viewprojinv", "ViewProjTrafoInv"],
  ["invview", "ViewTrafoInv"], ["invproj", "ProjTrafoInv"], ["invviewproj", "ViewProjTrafoInv"],
  ["inverseview", "ViewTrafoInv"], ["inverseproj", "ProjTrafoInv"], ["inverseviewproj", "ViewProjTrafoInv"],
  ["camerapos", "CameraLocation"], ["cameraposition", "CameraLocation"], ["campos", "CameraLocation"],
  ["eyepos", "CameraLocation"], ["eyeposition", "CameraLocation"],
]);

function aliasOf(name: string): string | undefined {
  // Single letters only in capitals as written (`V`, `P`): a lower-case `p` or `v` is anything.
  if (name.length === 1 && name !== name.toUpperCase()) return undefined;
  let n = name.toLowerCase().replace(/_/g, "");
  n = n.replace(/(trafo|matrix|mat)(inv)?$/, "$2");
  return ALIASES.get(n);
}

let enabled = true;
/** name → already looked at (and said, if there was something to say). */
const seen = new Map<string, true>();

/**
 * Turn the warning off (or on again). For an app that overrides a camera
 * uniform on purpose; the usual way to draw with another camera is `View`
 * / `Proj` on a scene scope.
 */
export function setCameraUniformWarning(on: boolean): void {
  enabled = on;
}

/** TEST-ONLY: forget which names were seen. */
export function __resetCameraUniformWarning(): void {
  seen.clear();
}

/** Called for every name of a uniform bag as it is built. */
export function checkCameraUniform(name: string): void {
  if (!enabled || seen.has(name)) return;
  seen.set(name, true);
  if (DERIVED.has(name)) {
    console.warn(
      `[wombat.dom] Uniform "${name}" is passed by hand. The renderer derives it for every leaf on the GPU, and a shader ` +
      `reads it without anyone supplying it; the value passed here replaces that one and is recomputed on the CPU on ` +
      `every camera move. Remove it. To draw a subtree with another camera, put View / Proj on its scope. ` +
      `(setCameraUniformWarning(false) turns this off.)`,
    );
    return;
  }
  const alias = aliasOf(name);
  if (alias !== undefined) {
    console.warn(
      `[wombat.dom] Uniform "${name}" looks like a camera matrix passed by hand. The shader can read "${alias}" ` +
      `(also ViewTrafo, ProjTrafo, ViewProjTrafo, ModelViewTrafo, ModelViewProjTrafo, their ...Inv forms, NormalMatrix, ` +
      `CameraLocation) without anyone supplying it: derived per leaf on the GPU, nothing per camera move in JS. ` +
      `If "${name}" is something else, ignore this or call setCameraUniformWarning(false).`,
    );
  }
}
