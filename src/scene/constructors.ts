// `Sg` — unified scene-graph surface. Three things on one
// namespace:
//
//   1. JSX component:
//        <Sg Trafo={t} Shader={s}>...</Sg>
//      Wraps children with the supplied scope attributes. Returns
//      a tagged-Fragment VNode that <RenderControl> recognises.
//
//   2. JSX sub-components:
//        <Sg.Unordered>     <Sg.Adaptive value={...}>
//        <Sg.Box/>          <Sg.Quad/>
//
//   3. Imperative builders + math helpers, for code-generated
//      trees and `Trafo` array elements:
//        Sg.empty / Sg.group / Sg.shader / Sg.uniform / Sg.trafo
//        Sg.view / Sg.proj / Sg.camera / Sg.delay / Sg.on / ...
//        Sg.translate / Sg.scale / Sg.rotate / Sg.identity
//
// Locking the JSX surface to one identifier (`Sg`) keeps the user-
// facing DSL terse (`<Sg Trafo={[Sg.translate(v), Sg.scale(2)]}>`)
// while still exposing the full imperative API for advanced uses.

import {
  AList, ASet, AVal,
  HashMap, type alist, type amap, type aset, type aval,
} from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f, Rot3d, Scale3d, Shift3d, Box3d, Sphere3d, Cylinder3d, Cone3d, Intersectable, type IIntersectable } from "@aardworx/wombat.base";
import { tetrahedronCornersV3, octahedronCornersV3 } from "./primitives/geometry.js";
import type { Effect } from "@aardworx/wombat.shader";
import type {
  BlendState, BufferView, DrawCall, IBuffer,
} from "@aardworx/wombat.rendering/core";
import { isDerivedRule } from "@aardworx/wombat.rendering/runtime";

import type { Child, VNode } from "../vnode.js";
import { isVNode } from "../vnode.js";
import { isAList, isASet, isAVal } from "../guards.js";
import type {
  BlendConstantValue,
  ColorMaskValue,
  CullValue,
  DepthBiasValue,
  DepthCompare,
  DepthCompareByProjection,
  EventHandlers,
  FillModeValue,
  FrontFaceValue,
  ModeValue,
  SceneEventHandler,
  SgNode,
  SgLeaf,
  StencilModeValue,
  TrafoValue,
  UniformBag,
} from "./sg.js";
import { RenderPass, autoIntersectable, isAutoIntersectable } from "./sg.js";
import type { SceneEventKind } from "./picking/sceneEvent.js";
import { checkCameraUniform } from "./cameraUniformWarning.js";
import { box as boxLeaf, quad as quadLeaf, type BoxOptions, type QuadOptions } from "./primitives.js";
import {
  getTetrahedronGeometry, getWireTetrahedronGeometry,
  getOctahedronGeometry, getWireOctahedronGeometry,
  getWireBoxGeometry,
  getSphereGeometry, getWireSphereGeometry,
  getCylinderGeometry, getWireCylinderGeometry,
  getConeGeometry, getWireConeGeometry,
  getFullscreenQuadGeometry, getScreenQuadGeometry,
  type GeometryHandle,
} from "./primitives/index.js";
import { colorAval } from "./primitives/colorBuffer.js";
import {
  SG_KINDS,
} from "./sgVNode.js";

// ---------------------------------------------------------------------------
// Imperative builders
// ---------------------------------------------------------------------------

const empty: SgNode = { kind: "Empty" };

function leaf(spec: {
  vertexAttributes: HashMap<string, BufferView>;
  instanceAttributes?: HashMap<string, BufferView>;
  indices?: BufferView | BufferView | undefined;
  drawCall: aval<DrawCall>;
  storageBuffers?: HashMap<string, aval<IBuffer>>;
}): SgLeaf {
  return {
    kind: "Leaf",
    vertexAttributes: spec.vertexAttributes,
    ...(spec.instanceAttributes !== undefined ? { instanceAttributes: spec.instanceAttributes } : {}),
    ...(spec.indices !== undefined ? { indices: spec.indices as BufferView | undefined } : {}),
    drawCall: spec.drawCall,
    ...(spec.storageBuffers !== undefined ? { storageBuffers: spec.storageBuffers } : {}),
  };
}

function group(children: alist<SgNode> | ReadonlyArray<SgNode> | SgNode): SgNode {
  if (Array.isArray(children)) {
    return { kind: "Group", children: AList.ofList(children as SgNode[]) };
  }
  if ((children as alist<SgNode>).getReader !== undefined) {
    return { kind: "Group", children: children as alist<SgNode> };
  }
  return { kind: "Group", children: AList.ofList([children as SgNode]) };
}

function unordered(children: aset<SgNode> | ReadonlyArray<SgNode>): SgNode {
  if (Array.isArray(children)) {
    return { kind: "UnorderedGroup", children: ASet.ofList(children as SgNode[]) };
  }
  return { kind: "UnorderedGroup", children: children as aset<SgNode> };
}

function adaptive(child: aval<SgNode>): SgNode {
  return { kind: "AdaptiveGroup", child };
}

/**
 * Coerce a heterogeneous JSX/SgNode child value into a single
 * `SgNode`. Centralised here so the imperative builders (`Sg.trafo`,
 * `Sg.proj`, ...) can accept the same children-shape that
 * `<Sg ...>` accepts as JSX children — including `<Sg ...>` /
 * `<Sg.Box/>` carrier VNodes. Without this, passing a JSX VNode to
 * an imperative builder produced an `SgNode` whose `child` was a
 * VNode (`{kind: undefined}`), surfacing as a "tree.kind: undefined"
 * runtime error during compileScene.
 */
type SgChild = SgNode | Child | ReadonlyArray<Child | SgNode>;
function coerceChild(child: SgChild): SgNode {
  return isRawSgNode(child) ? child : collectSgChildren(child);
}

function trafo(value: TrafoValue, child: SgChild): SgNode {
  return { kind: "Trafo", value, child: coerceChild(child) };
}

function shader(effect: Effect, child: SgChild): SgNode {
  return { kind: "Shader", effect, child: coerceChild(child) };
}

function uniformBag(entries: Record<string, unknown | aval<unknown>>): UniformBag {
  let map = HashMap.empty<string, aval<unknown>>();
  for (const [k, v] of Object.entries(entries)) {
    // A uniform binding is either a value (an aval / constant) or a §7 rule (a
    // `DerivedRule` from `derivedUniform(...)`). Rules pass through the uniform map
    // raw — the heap renderer recognises them and routes them to the compute pre-pass.
    const binding: aval<unknown> = isDerivedRule(v) || isAValRuntime(v)
      ? (v as aval<unknown>)
      : AVal.constant(v);
    checkCameraUniform(k);
    map = map.add(k, binding);
  }
  return { kind: "Static", entries: map };
}

function uniform(entries: Record<string, unknown | aval<unknown>>, child: SgChild): SgNode;
function uniform(entries: amap<string, aval<unknown>>, child: SgChild): SgNode;
function uniform(entries: Record<string, unknown> | amap<string, aval<unknown>>, child: SgChild): SgNode {
  const c = coerceChild(child);
  if ((entries as amap<string, aval<unknown>>).content !== undefined) {
    return {
      kind: "Uniform",
      bag: { kind: "Dynamic", entries: entries as amap<string, aval<unknown>> },
      child: c,
    };
  }
  return { kind: "Uniform", bag: uniformBag(entries as Record<string, unknown>), child: c };
}

function blendMode(mode: BlendState, child: SgChild): SgNode {
  return { kind: "BlendMode", mode, child: coerceChild(child) };
}

function cursor(value: string | aval<string>, child: SgChild): SgNode {
  return { kind: "Cursor", cursor: value, child: coerceChild(child) };
}

function pickThrough(value: boolean, child: SgChild): SgNode {
  return { kind: "PickThrough", value, child: coerceChild(child) };
}

function intersectable(value: IIntersectable | aval<IIntersectable>): (child: SgNode) => SgNode {
  const i: aval<IIntersectable> = isAValRuntime(value)
    ? value as aval<IIntersectable>
    : AVal.constant(value as IIntersectable);
  if (isAutoIntersectable(value)) autoIntersectable(i);
  return (child: SgNode): SgNode => ({ kind: "Intersectable", intersectable: i, child });
}

function pickTag(value: unknown): (child: SgNode) => SgNode {
  return (child: SgNode): SgNode => ({ kind: "PickTag", value, child });
}

/**
 * `Billboard` / `PixelScale` as one scope: `face` turns the subtree to the
 * camera, `pixel` gives one model unit that many framebuffer pixels.
 */
function anchor(face: boolean, pixel: number | aval<number> | undefined, child: SgNode): SgNode {
  if (!face && pixel === undefined) return child;
  return { kind: "Anchor", face, pixel: pixel === undefined ? undefined : liftAval(pixel), child };
}
/** `Sg.billboard(child)`: the subtree faces the camera around its origin, at its world size. */
function billboard(child: SgNode): SgNode { return anchor(true, undefined, child); }
/** `Sg.pixelScale(n, child)`: one model unit of the subtree is `n` framebuffer pixels at its origin. */
function pixelScale(pixels: number | aval<number>, child: SgNode): SgNode { return anchor(false, pixels, child); }

function pickPriority(value: number | aval<number>): (child: SgNode) => SgNode {
  const v = liftAval(value);
  return (child: SgNode): SgNode => ({ kind: "PickPriority", value: v, child });
}

function pixelSnapRadius(radius: number | aval<number>): (child: SgNode) => SgNode {
  const r: aval<number> = isAValRuntime(radius)
    ? radius as aval<number>
    : AVal.constant(radius as number);
  return (child: SgNode): SgNode => ({ kind: "PixelSnapRadius", radius: r, child });
}

function on(handlers: EventHandlers, child: SgChild): SgNode {
  return { kind: "On", handlers, child: coerceChild(child) };
}

/** Curried convenience: single-event SgOn. `capture: true` registers the
 * handler for the capture phase (outer→inner) instead of bubble —
 * Aardvark's `Sg.OnX(capture, action)` overloads. */
function onEvent(kind: SceneEventKind, fn: SceneEventHandler, capture?: boolean): (child: SgChild) => SgNode {
  return (child) => on(capture === true ? { capture: { [kind]: fn } } : { bubble: { [kind]: fn } }, child);
}

const onClick = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnClick", fn, capture);
const onPointerDown = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnPointerDown", fn, capture);
const onPointerUp = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnPointerUp", fn, capture);
const onPointerMove = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnPointerMove", fn, capture);
const onPointerEnter = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnPointerEnter", fn, capture);
const onPointerLeave = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnPointerLeave", fn, capture);
// Gesture / wheel / keyboard / focus / drag convenience factories. The
// dispatcher (picking/dispatcher.ts) already synthesises and routes every
// one of these SceneEventKinds — these are just the bubble-only single-event
// `Sg.on({bubble:{Kind:fn}}, child)` wrappers, matching the pointer set above.
const onTap = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnTap", fn, capture);
const onDoubleTap = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnDoubleTap", fn, capture);
const onLongPress = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnLongPress", fn, capture);
const onWheel = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnWheel", fn, capture);
const onFocus = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnFocus", fn, capture);
const onBlur = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnBlur", fn, capture);
const onKeyDown = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnKeyDown", fn, capture);
const onKeyUp = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnKeyUp", fn, capture);
const onKeyPress = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnKeyPress", fn, capture);
const onDragStart = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnDragStart", fn, capture);
const onDrag = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnDrag", fn, capture);
const onDragEnd = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnDragEnd", fn, capture);
const onDoubleClick = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnDoubleClick", fn, capture);
const onKeyInput    = (fn: SceneEventHandler, capture?: boolean): ((child: SgChild) => SgNode) => onEvent("OnKeyInput", fn, capture);

/** Options of `Sg.active`. */
export interface ActiveOptions {
  /**
   * Built and registered (inactive) at once, so the first show is a flag
   * flip. `true`: the subtree is valid while off. `"guarded"`: it may not
   * be; read under the renderer's guard, and left until its first show if
   * that raises. Default: built on first show.
   */
  readonly eager?: boolean | "guarded";
  /**
   * With `eager`: built after the load, in idle time, in order (default),
   * or `false`: with the scene. Either way a show builds it at once.
   */
  readonly idle?: boolean;
}

function active(value: aval<boolean>, child: SgChild, options?: ActiveOptions): SgNode {
  const eager = options?.eager;
  if (eager !== true && eager !== "guarded") return { kind: "Active", active: value, child: coerceChild(child) };
  return options?.idle === false
    ? { kind: "Active", active: value, child: coerceChild(child), eager, idle: false }
    : { kind: "Active", active: value, child: coerceChild(child), eager };
}

function viewScope(view: aval<Trafo3d>, child: SgChild): SgNode {
  return { kind: "View", view, child: coerceChild(child) };
}

function projScope(proj: aval<Trafo3d>, child: SgChild): SgNode {
  return { kind: "Proj", proj, child: coerceChild(child) };
}

function camera(view: aval<Trafo3d>, proj: aval<Trafo3d>, child: SgChild): SgNode {
  return viewScope(view, projScope(proj, child));
}

/**
 * `create` runs once per traversal with the accumulated state and the
 * lifetime of the subtree it builds: `scope.onDispose` runs when that
 * lowered subtree leaves the render tree (removed, swapped out, or the
 * compiled scene disposed); each traversal gets its own scope. Pass
 * discovery may also run it as a probe with `TraversalState.empty`, whose
 * scope has ended when `create` returns.
 */
function delay(
  create: (state: import("./traversalState.js").TraversalState, scope: import("./lifetime.js").SceneScope) => SgChild,
): SgNode {
  return { kind: "Delay", create: (state, scope) => coerceChild(create(state, scope)) };
}

// ---------------------------------------------------------------------------
// Phase 1 — render-state scope builders
// ---------------------------------------------------------------------------

function liftAval<T>(v: T | aval<T>): aval<T> {
  return isAValRuntime(v) ? (v as aval<T>) : AVal.constant(v as T);
}

function isDerivedModeRuleAny(v: unknown): boolean {
  return typeof v === "object" && v !== null
      && (v as { __derivedModeRule?: unknown }).__derivedModeRule === true;
}
const _byProjection = new Map<DepthCompare, DepthCompareByProjection>();
/**
 * `standard` as a depth test that follows the projection: as given under a
 * standard projection (nearer = smaller depth), flipped under a reversed-Z
 * one. For `DepthTest`. One shared value per test, so scopes using it
 * share their pipeline state.
 */
export function depthByProjection(standard: DepthCompare): DepthCompareByProjection {
  let m = _byProjection.get(standard);
  if (m === undefined) { m = Object.freeze({ depthByProjection: standard }); _byProjection.set(standard, m); }
  return m;
}
function isDepthByProjection(v: unknown): v is DepthCompareByProjection {
  return typeof v === "object" && v !== null
      && typeof (v as { depthByProjection?: unknown }).depthByProjection === "string";
}
function depthTest(
  mode:
    | DepthCompare
    | aval<DepthCompare>
    | DepthCompareByProjection
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare">,
): (child: SgNode) => SgNode {
  const m = isDerivedModeRuleAny(mode)
    ? mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare">
    : isDepthByProjection(mode) ? depthByProjection(mode.depthByProjection)
    : liftAval(mode as DepthCompare | aval<DepthCompare>);
  return (child: SgNode): SgNode => ({ kind: "DepthTest", mode: m, child });
}
function depthMask(
  write:
    | boolean
    | aval<boolean>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite">,
): (child: SgNode) => SgNode {
  const w = isDerivedModeRuleAny(write)
    ? write as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite">
    : liftAval(write as boolean | aval<boolean>);
  return (child: SgNode): SgNode => ({ kind: "DepthMask", write: w, child });
}
function depthBias(bias: DepthBiasValue | aval<DepthBiasValue>): (child: SgNode) => SgNode {
  const b = liftAval(bias);
  return (child: SgNode): SgNode => ({ kind: "DepthBias", bias: b, child });
}
function depthClamp(clamp: boolean | aval<boolean>): (child: SgNode) => SgNode {
  const c = liftAval(clamp);
  return (child: SgNode): SgNode => ({ kind: "DepthClamp", clamp: c, child });
}
function cullMode(
  mode:
    | CullValue
    | aval<CullValue>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull">,
): (child: SgNode) => SgNode {
  // Pass DerivedModeRule through untouched; lift everything else to
  // an aval. The traversal state (TraversalState.pushCullMode) does
  // the rule-vs-aval routing.
  const isRule = typeof mode === "object" && mode !== null
              && (mode as { __derivedModeRule?: unknown }).__derivedModeRule === true;
  const m = isRule
    ? mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull">
    : liftAval(mode as CullValue | aval<CullValue>);
  return (child: SgNode): SgNode => ({ kind: "CullMode", mode: m, child });
}
function frontFace(
  mode:
    | FrontFaceValue
    | aval<FrontFaceValue>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace">,
): (child: SgNode) => SgNode {
  const m = isDerivedModeRuleAny(mode)
    ? mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace">
    : liftAval(mode as FrontFaceValue | aval<FrontFaceValue>);
  return (child: SgNode): SgNode => ({ kind: "FrontFace", mode: m, child });
}
function fillMode(mode: FillModeValue | aval<FillModeValue>): (child: SgNode) => SgNode {
  const m = liftAval(mode);
  return (child: SgNode): SgNode => ({ kind: "FillMode", mode: m, child });
}
function blendConstant(value: BlendConstantValue | aval<BlendConstantValue>): (child: SgNode) => SgNode {
  const v = liftAval(value);
  return (child: SgNode): SgNode => ({ kind: "BlendConstant", value: v, child });
}
function colorMask(
  mask: ColorMaskValue | HashMap<string, ColorMaskValue> | aval<HashMap<string, ColorMaskValue>>,
): (child: SgNode) => SgNode {
  let m: aval<HashMap<string, ColorMaskValue>>;
  if (isAValRuntime(mask)) {
    m = mask as aval<HashMap<string, ColorMaskValue>>;
  } else if ((mask as HashMap<string, ColorMaskValue>).count !== undefined) {
    m = AVal.constant(mask as HashMap<string, ColorMaskValue>);
  } else {
    const single = mask as ColorMaskValue;
    m = AVal.constant(HashMap.empty<string, ColorMaskValue>().add("Colors", single));
  }
  return (child: SgNode): SgNode => ({ kind: "ColorMask", mask: m, child });
}
function stencilMode(mode: StencilModeValue | aval<StencilModeValue>): (child: SgNode) => SgNode {
  const m = liftAval(mode);
  return (child: SgNode): SgNode => ({ kind: "StencilMode", mode: m, child });
}
function pass(value: number, child: SgNode): SgNode {
  return { kind: "Pass", pass: value, child };
}
/** A pass that blends in linear light: its shaders write linear colour,
 *  which the frame stores sRGB-encoded (see `SgPass.linear`). */
function linearPass(value: number, child: SgNode): SgNode {
  return { kind: "Pass", pass: value, linear: true, child };
}

/** Marks a subtree as transparent (render-pass ordinal `RenderPass.transparent`).
 *  The order-independent-transparency path routes these objects through the
 *  WBOIT / A-buffer passes. Thin alias over `Sg.pass`. */
function transparent(child: SgNode): SgNode {
  return { kind: "Pass", pass: RenderPass.transparent, child };
}

/** Marks a subtree as opaque (the default, `RenderPass.main`). */
function opaque(child: SgNode): SgNode {
  return { kind: "Pass", pass: RenderPass.main, child };
}

// ---------------------------------------------------------------------------
// Phase 2 — geometry-attribute scopes
// ---------------------------------------------------------------------------

function vertexAttributes(
  attrs: HashMap<string, BufferView>,
): (child: SgNode) => SgNode {
  return (child: SgNode): SgNode => ({ kind: "VertexAttributes", attributes: attrs, child });
}
function instanceAttributes(
  attrs: HashMap<string, BufferView>,
): (child: SgNode) => SgNode {
  return (child: SgNode): SgNode => ({ kind: "InstanceAttributes", attributes: attrs, child });
}
// ---------------------------------------------------------------------------
// Auto-instancing scope
// ---------------------------------------------------------------------------

/**
 * Wrap `child` in an instanced-draw scope. `attrs` is keyed by the
 * uniform name the shader reads — at compile time those reads get
 * rewritten via `instanceUniforms` to come from per-instance vertex
 * attributes. See `docs/auto-instancing.md`.
 */
function instanced(
  args: {
    count: number | aval<number>;
    attributes?: HashMap<string, BufferView>;
    trafos?: aval<ReadonlyArray<Trafo3d>>;
  },
): (child: SgChild) => SgNode {
  const count: aval<number> = isAValRuntime(args.count)
    ? (args.count as aval<number>)
    : AVal.constant(args.count as number);
  const attributes = args.attributes ?? HashMap.empty<string, BufferView>();
  return (child: SgChild): SgNode => ({
    kind: "Instanced",
    count,
    ...(args.trafos !== undefined ? { trafos: args.trafos } : {}),
    attributes,
    child: coerceChild(child),
  });
}

/**
 * Convenience: instance a subtree with one `Trafo3d[]` stream as the
 * per-instance `ModelTrafo`. The runtime pre-multiplies the scope's
 * cumulative `ModelTrafo` into each entry on the CPU side.
 */
function instancedTrafos(
  trafos: aval<ReadonlyArray<Trafo3d>>,
): (child: SgChild) => SgNode {
  const count = trafos.map((arr) => arr.length);
  return instanced({ count, trafos });
}

function index(idx: BufferView | undefined): (child: SgNode) => SgNode {
  return (child: SgNode): SgNode => ({ kind: "Index", index: idx, child });
}
function mode(
  m:
    | ModeValue
    | aval<ModeValue>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology">,
): (child: SgNode) => SgNode {
  const v = isDerivedModeRuleAny(m)
    ? m as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology">
    : liftAval(m as ModeValue | aval<ModeValue>);
  return (child: SgNode): SgNode => ({ kind: "Mode", mode: v, child });
}

// ---------------------------------------------------------------------------
// Phase 3 — misc scopes
// ---------------------------------------------------------------------------

function noEvents(value: boolean | aval<boolean>, child: SgNode): SgNode {
  return { kind: "NoEvents", value: liftAval(value), child };
}
function forcePixelPicking(value: boolean | aval<boolean>, child: SgNode): SgNode {
  return { kind: "ForcePixelPicking", value: liftAval(value), child };
}
function canFocus(value: boolean | aval<boolean>, child: SgNode): SgNode {
  return { kind: "CanFocus", value: liftAval(value), child };
}
function pickContext(value: import("./picking/pickContext.js").IPickSubContext, child: SgNode): SgNode {
  return { kind: "PickContext", value, child };
}

// ---------------------------------------------------------------------------
// Trafo helpers — return Trafo3d (or aval<Trafo3d>) for use in arrays
// ---------------------------------------------------------------------------

const identity: Trafo3d = Trafo3d.identity;

function translate(v: V3d): Trafo3d;
function translate(v: aval<V3d>): aval<Trafo3d>;
function translate(v: V3d | aval<V3d>): Trafo3d | aval<Trafo3d> {
  return isAValRuntime(v)
    ? (v as aval<V3d>).map((vv) => Trafo3d.translation(vv as V3d))
    : Trafo3d.translation(v as V3d);
}

function scale(s: number | V3d | Scale3d): Trafo3d;
function scale(s: aval<number | V3d | Scale3d>): aval<Trafo3d>;
function scale(s: number | V3d | Scale3d | aval<number | V3d | Scale3d>): Trafo3d | aval<Trafo3d> {
  if (isAValRuntime(s)) return (s as aval<number | V3d | Scale3d>).map((v) => Trafo3d.scaling(v as number));
  return typeof s === "number" ? Trafo3d.scaling(s) : Trafo3d.scaling(s as V3d);
}

function rotate(a: Rot3d | { axis: V3d; rad: number }): Trafo3d;
function rotate(a: aval<Rot3d | { axis: V3d; rad: number }>): aval<Trafo3d>;
function rotate(a: unknown): Trafo3d | aval<Trafo3d> {
  const lift = (v: unknown): Trafo3d => {
    if ((v as Rot3d) instanceof Rot3d) return Trafo3d.rotation(v as Rot3d);
    const ar = v as { axis: V3d; rad: number };
    return Trafo3d.rotation(ar.axis, ar.rad);
  };
  return isAValRuntime(a) ? (a as aval<unknown>).map(lift) : lift(a);
}

function trafoOf(t: Trafo3d): Trafo3d { return t; }

function isAValRuntime(v: unknown): boolean {
  return typeof v === "object" && v !== null && typeof (v as { getValue?: unknown }).getValue === "function";
}

// ---------------------------------------------------------------------------
// JSX scope component — `<Sg Trafo Shader Uniform ...>...</Sg>`
// ---------------------------------------------------------------------------

export interface SgScopeProps {
  // Composing across nesting
  Trafo?:   TrafoValue;
  Uniform?: Record<string, unknown | aval<unknown>>;

  // Overriding (innermost wins)
  Shader?:      Effect;
  BlendMode?:   BlendState;
  Cursor?:      string | aval<string>;
  PickThrough?: boolean;
  Intersectable?: IIntersectable | aval<IIntersectable>;
  PixelSnapRadius?: number | aval<number>;
  /** Pick priority (integer, default 0, negatives allowed; clamped to
   *  [-8, 7]): within each candidate's own snap radius, the HIGHEST
   *  priority wins over any closer lower-priority hit; ties resolve to
   *  the candidate closest to the pointer. */
  PickPriority?: number | aval<number>;
  PickTag?: unknown;
  /**
   * The subtree turns to face the camera: it is anchored at the origin of
   * the model trafo accumulated ABOVE this scope (this scope's own `Trafo`
   * included) and its axes become the camera's — x to the right, y up, z
   * towards the viewer. Its size stays in world units (the scale of the
   * trafos above is kept, their rotation is not). Trafos INSIDE the scope
   * apply unchanged, in the turned frame, so a marker built of several
   * parts keeps its shape.
   *
   * Any subtree, any shader: the renderer derives the subtree's
   * `ModelViewTrafo`, `ModelViewProjTrafo`, `ModelTrafo`, their inverses
   * and `NormalMatrix` on the GPU from the camera it already has. Nothing
   * runs in JS when the camera moves, the leaves stay on the heap path and
   * batch with their effect's other leaves, and the anchor keeps full
   * precision far from the origin.
   *
   * Picking by pixel follows (handlers hit the subtree where it is drawn,
   * and an event's local frame is the turned one). Limits: an
   * `Intersectable` inside is not ray-cast (a warning says so; ray queries
   * do not see the subtree), `Sg.Instanced` inside throws, and children of
   * a collection under or holding the scope are lowered one by one instead
   * of as rows (more memory per leaf). A shader that reads `ModelTrafo`
   * itself gets an f32 world matrix, as everywhere.
   * Not adaptive: swap the subtree (`Sg.Adaptive`) to switch.
   */
  Billboard?: boolean;
  /**
   * One model unit of the subtree is this many framebuffer pixels where
   * its origin stands (perspective or orthographic), whatever the distance
   * and whatever the scale of the trafos above. Anchored like `Billboard`;
   * WITHOUT `Billboard` the subtree keeps its orientation in the world (an
   * axis cross of a fixed size on screen), WITH it the subtree also faces
   * the camera (a marker, a label). The number may be an `aval`.
   */
  PixelScale?: number | aval<number>;

  // Camera scopes — also sniffable from outside the scene.
  View?: aval<Trafo3d>;
  Proj?: aval<Trafo3d>;

  // Active gating (AND across nesting).
  Active?: aval<boolean>;

  // Phase 1 — render-state scopes (override semantics)
  DepthTest?:
    | DepthCompare
    | aval<DepthCompare>
    | DepthCompareByProjection
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare">;
  DepthMask?:
    | boolean
    | aval<boolean>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite">;
  DepthBias?: DepthBiasValue | aval<DepthBiasValue>;
  DepthClamp?: boolean | aval<boolean>;
  CullMode?:
    | CullValue
    | aval<CullValue>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull">;
  FrontFace?:
    | FrontFaceValue
    | aval<FrontFaceValue>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace">;
  FillMode?: FillModeValue | aval<FillModeValue>;
  BlendConstant?: BlendConstantValue | aval<BlendConstantValue>;
  ColorMask?:
    | ColorMaskValue
    | HashMap<string, ColorMaskValue>
    | aval<HashMap<string, ColorMaskValue>>;
  StencilMode?: StencilModeValue | aval<StencilModeValue>;
  Pass?: number;

  // Phase 2 — geometry attribute scopes
  VertexAttributes?: HashMap<string, BufferView>;
  InstanceAttributes?: HashMap<string, BufferView>;
  Index?: BufferView | undefined | BufferView | undefined;
  Mode?:
    | ModeValue
    | aval<ModeValue>
    | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology">;

  // Phase 3 — misc scopes
  NoEvents?: boolean | aval<boolean>;
  ForcePixelPicking?: boolean | aval<boolean>;
  CanFocus?: boolean | aval<boolean>;
  /** Portal pick recursion handle (`renderToPickable(...).pick`) —
   *  Sg.onClick etc. inside the referenced offscreen scene resolve
   *  through leaves under this scope. */
  PickContext?: import("./picking/pickContext.js").IPickSubContext;

  // Event handlers — appended to the chain at this scope. Each
  // pair is `On<Kind>` (bubble) and `OnCapture<Kind>` (capture);
  // the dispatcher walks capture outer-first then bubble inner-
  // first across the chain.
  OnClick?:           SceneEventHandler;
  OnCaptureClick?:    SceneEventHandler;
  OnPointerEnter?:    SceneEventHandler;
  OnCapturePointerEnter?: SceneEventHandler;
  OnPointerLeave?:    SceneEventHandler;
  OnCapturePointerLeave?: SceneEventHandler;
  OnPointerDown?:     SceneEventHandler;
  OnCapturePointerDown?: SceneEventHandler;
  OnPointerUp?:       SceneEventHandler;
  OnCapturePointerUp?: SceneEventHandler;
  OnPointerMove?:     SceneEventHandler;
  OnCapturePointerMove?: SceneEventHandler;
  OnTap?:             SceneEventHandler;
  OnCaptureTap?:      SceneEventHandler;
  OnDoubleTap?:       SceneEventHandler;
  OnCaptureDoubleTap?: SceneEventHandler;
  OnLongPress?:       SceneEventHandler;
  OnCaptureLongPress?: SceneEventHandler;
  // Phase 4
  OnWheel?:           SceneEventHandler;
  OnCaptureWheel?:    SceneEventHandler;
  // Phase 5 — focus/blur and keyboard
  OnFocus?:           SceneEventHandler;
  OnCaptureFocus?:    SceneEventHandler;
  OnBlur?:            SceneEventHandler;
  OnCaptureBlur?:     SceneEventHandler;
  OnKeyDown?:         SceneEventHandler;
  OnCaptureKeyDown?:  SceneEventHandler;
  OnKeyUp?:           SceneEventHandler;
  OnCaptureKeyUp?:    SceneEventHandler;
  OnKeyPress?:        SceneEventHandler;
  OnCaptureKeyPress?: SceneEventHandler;
  // Phase 6 — drag
  OnDragStart?:       SceneEventHandler;
  OnCaptureDragStart?: SceneEventHandler;
  OnDrag?:            SceneEventHandler;
  OnCaptureDrag?:     SceneEventHandler;
  OnDragEnd?:         SceneEventHandler;
  OnCaptureDragEnd?:  SceneEventHandler;

  /**
   * Children: ordinary JSX (Sg components, fragments, arrays) plus
   * raw `SgNode` values for code-generated trees and the
   * `Sg.delay` escape hatch. `collectSgChildren` flattens all of
   * the above.
   */
  children?: Child | Child[] | SgNode | ReadonlyArray<Child | SgNode>;
}

function applyScopeAttrs(node: SgNode, props: SgScopeProps): SgNode {
  // Order: events innermost, Trafo outermost. Wrapping inside-out
  // so the call site reads top-to-bottom. The JSX rule: leftmost
  // (= outermost wrapper) is applied last to a point.
  let n = node;
  const events = collectEventHandlers(props);
  if (events !== undefined) n = on(events, n);
  if (props.Proj !== undefined)        n = projScope(props.Proj, n);
  if (props.View !== undefined)        n = viewScope(props.View, n);
  if (props.Active !== undefined)      n = active(props.Active, n);
  if (props.PickThrough !== undefined) n = pickThrough(props.PickThrough, n);
  if (props.Intersectable !== undefined) n = intersectable(props.Intersectable)(n);
  if (props.PixelSnapRadius !== undefined) n = pixelSnapRadius(props.PixelSnapRadius)(n);
  if (props.PickPriority !== undefined)    n = pickPriority(props.PickPriority)(n);
  if (props.Billboard === true || props.PixelScale !== undefined) n = anchor(props.Billboard === true, props.PixelScale, n);
  if (props.PickTag !== undefined)         n = pickTag(props.PickTag)(n);
  if (props.Cursor !== undefined)      n = cursor(props.Cursor, n);
  if (props.BlendMode !== undefined)   n = blendMode(props.BlendMode, n);
  if (props.Shader !== undefined)      n = shader(props.Shader, n);
  if (props.Uniform !== undefined)     n = uniform(props.Uniform, n);
  // Phase 3 — innermost (close to leaves)
  if (props.NoEvents !== undefined)        n = noEvents(props.NoEvents, n);
  if (props.ForcePixelPicking !== undefined) n = forcePixelPicking(props.ForcePixelPicking, n);
  if (props.CanFocus !== undefined)        n = canFocus(props.CanFocus, n);
  if (props.PickContext !== undefined)     n = pickContext(props.PickContext, n);
  // Phase 2 — geometry
  if (props.VertexAttributes !== undefined)   n = vertexAttributes(props.VertexAttributes)(n);
  if (props.InstanceAttributes !== undefined) n = instanceAttributes(props.InstanceAttributes)(n);
  if (props.Index !== undefined)              n = index(props.Index)(n);
  if (props.Mode !== undefined)               n = mode(props.Mode)(n);
  // Phase 1 — render state
  if (props.DepthTest !== undefined)   n = depthTest(props.DepthTest)(n);
  if (props.DepthMask !== undefined)   n = depthMask(props.DepthMask)(n);
  if (props.DepthBias !== undefined)   n = depthBias(props.DepthBias)(n);
  if (props.DepthClamp !== undefined)  n = depthClamp(props.DepthClamp)(n);
  if (props.CullMode !== undefined)    n = cullMode(props.CullMode)(n);
  if (props.FrontFace !== undefined)   n = frontFace(props.FrontFace)(n);
  if (props.FillMode !== undefined)    n = fillMode(props.FillMode)(n);
  if (props.BlendConstant !== undefined) n = blendConstant(props.BlendConstant)(n);
  if (props.ColorMask !== undefined)   n = colorMask(props.ColorMask)(n);
  if (props.StencilMode !== undefined) n = stencilMode(props.StencilMode)(n);
  if (props.Pass !== undefined)        n = pass(props.Pass, n);
  if (props.Trafo !== undefined)       n = trafo(props.Trafo, n);
  return n;
}

function collectEventHandlers(props: SgScopeProps): EventHandlers | undefined {
  const bubble: Partial<Record<SceneEventKind, SceneEventHandler>> = {};
  const capture: Partial<Record<SceneEventKind, SceneEventHandler>> = {};
  let any = false;
  if (props.OnClick)        { bubble.OnClick = props.OnClick; any = true; }
  if (props.OnPointerEnter) { bubble.OnPointerEnter = props.OnPointerEnter; any = true; }
  if (props.OnPointerLeave) { bubble.OnPointerLeave = props.OnPointerLeave; any = true; }
  if (props.OnPointerDown)  { bubble.OnPointerDown = props.OnPointerDown; any = true; }
  if (props.OnPointerUp)    { bubble.OnPointerUp = props.OnPointerUp; any = true; }
  if (props.OnPointerMove)  { bubble.OnPointerMove = props.OnPointerMove; any = true; }
  if (props.OnTap)          { bubble.OnTap = props.OnTap; any = true; }
  if (props.OnDoubleTap)    { bubble.OnDoubleTap = props.OnDoubleTap; any = true; }
  if (props.OnLongPress)    { bubble.OnLongPress = props.OnLongPress; any = true; }
  if (props.OnCaptureClick)        { capture.OnClick = props.OnCaptureClick; any = true; }
  if (props.OnCapturePointerEnter) { capture.OnPointerEnter = props.OnCapturePointerEnter; any = true; }
  if (props.OnCapturePointerLeave) { capture.OnPointerLeave = props.OnCapturePointerLeave; any = true; }
  if (props.OnCapturePointerDown)  { capture.OnPointerDown = props.OnCapturePointerDown; any = true; }
  if (props.OnCapturePointerUp)    { capture.OnPointerUp = props.OnCapturePointerUp; any = true; }
  if (props.OnCapturePointerMove)  { capture.OnPointerMove = props.OnCapturePointerMove; any = true; }
  if (props.OnCaptureTap)          { capture.OnTap = props.OnCaptureTap; any = true; }
  if (props.OnCaptureDoubleTap)    { capture.OnDoubleTap = props.OnCaptureDoubleTap; any = true; }
  if (props.OnCaptureLongPress)    { capture.OnLongPress = props.OnCaptureLongPress; any = true; }
  if (props.OnWheel)        { bubble.OnWheel = props.OnWheel; any = true; }
  if (props.OnCaptureWheel) { capture.OnWheel = props.OnCaptureWheel; any = true; }
  if (props.OnFocus)        { bubble.OnFocus = props.OnFocus; any = true; }
  if (props.OnCaptureFocus) { capture.OnFocus = props.OnCaptureFocus; any = true; }
  if (props.OnBlur)         { bubble.OnBlur = props.OnBlur; any = true; }
  if (props.OnCaptureBlur)  { capture.OnBlur = props.OnCaptureBlur; any = true; }
  if (props.OnKeyDown)      { bubble.OnKeyDown = props.OnKeyDown; any = true; }
  if (props.OnCaptureKeyDown) { capture.OnKeyDown = props.OnCaptureKeyDown; any = true; }
  if (props.OnKeyUp)        { bubble.OnKeyUp = props.OnKeyUp; any = true; }
  if (props.OnCaptureKeyUp) { capture.OnKeyUp = props.OnCaptureKeyUp; any = true; }
  if (props.OnKeyPress)     { bubble.OnKeyPress = props.OnKeyPress; any = true; }
  if (props.OnCaptureKeyPress) { capture.OnKeyPress = props.OnCaptureKeyPress; any = true; }
  if (props.OnDragStart)    { bubble.OnDragStart = props.OnDragStart; any = true; }
  if (props.OnCaptureDragStart) { capture.OnDragStart = props.OnCaptureDragStart; any = true; }
  if (props.OnDrag)         { bubble.OnDrag = props.OnDrag; any = true; }
  if (props.OnCaptureDrag)  { capture.OnDrag = props.OnCaptureDrag; any = true; }
  if (props.OnDragEnd)      { bubble.OnDragEnd = props.OnDragEnd; any = true; }
  if (props.OnCaptureDragEnd) { capture.OnDragEnd = props.OnCaptureDragEnd; any = true; }
  if (!any) return undefined;
  const out: { capture?: typeof capture; bubble?: typeof bubble } = {};
  if (Object.keys(capture).length > 0) out.capture = capture;
  if (Object.keys(bubble).length > 0) out.bubble = bubble;
  return out;
}

function SgScope(props: SgScopeProps): SgNode {
  const childNode = collectSgChildren(props.children);
  return (applyScopeAttrs(childNode, props));
}

function SgUnordered(props: SgScopeProps): SgNode {
  const inner = collectSgChildren(props.children);
  const unorderedChildren: SgNode =
    inner.kind === "Empty" ? inner : unordered([inner]);
  return (applyScopeAttrs(unorderedChildren, props));
}

function SgAdaptive(props: { value: aval<SgNode> }): SgNode {
  return (adaptive(props.value));
}

// Leaf JSX components accept the BoxOptions/QuadOptions shape AND
// every SgScopeProps attribute (Trafo, Shader, OnClick, ...). The
// scope attrs are applied AROUND the primitive leaf, so
// `<Sg.Box Trafo={…} OnClick={…} size={…} />` is equivalent to
// `<Sg Trafo={…} OnClick={…}><Sg.Box size={…} /></Sg>`.
//
// `props.children` are ignored on leaves (a primitive has no scene-
// graph children); SgScope is the right component for that case.
type SgBoxProps  = BoxOptions  & { Color?: V4f | aval<V4f>; box?: Box3d | aval<Box3d> } & SgScopeProps;
type SgQuadProps = QuadOptions & { Color?: V4f | aval<V4f> } & SgScopeProps;

function SgBox(props: SgBoxProps = {}): SgNode {
  const { size, color: colorOpt, Color, box: boxArg, ...scope } = props;
  const colorFinal = (Color ?? colorOpt) as V4f | aval<V4f> | undefined;
  const color = colorFinal !== undefined ? { color: colorFinal } : {};
  // Every form draws the ONE shared `[0,1]³` cube and places it by a
  // trafo, so all boxes of a scene share their vertex data.
  //   box   → that Box3d (as Aardvark.Dom's `Primitives.Box(box, color)`)
  //   size  → centred on the origin, `size` being the full edge lengths
  //   none  → the unit cube `[0,1]³`
  if (boxArg !== undefined) {
    const fit = (b: Box3d): Trafo3d => Trafo3d.scaling(b.size()).mul(Trafo3d.translation(b.min));
    const trafoAval: aval<Trafo3d> = isAValRuntime(boxArg)
      ? (boxArg as aval<Box3d>).map(fit)
      : AVal.constant(fit(boxArg as Box3d));
    const inter: aval<IIntersectable> = isAValRuntime(boxArg)
      ? (boxArg as aval<Box3d>).map(b => Intersectable.box(b))
      : AVal.constant(Intersectable.box(boxArg as Box3d));
    return (applyScopeAttrs(trafo(trafoAval, boxLeaf(color)), {
      ...(scope as SgScopeProps),
      Intersectable: autoIntersectable(inter),
    }));
  }
  let augmentedScope: SgScopeProps = scope as SgScopeProps;
  const bounds = size !== undefined ? centredBox(size) : Box3d.fromMinMax(new V3d(0, 0, 0), new V3d(1, 1, 1));
  if (augmentedScope.Intersectable === undefined) {
    augmentedScope = { ...augmentedScope, Intersectable: autoIntersectable(Intersectable.box(bounds)) };
  }
  const leaf: SgNode = size !== undefined
    ? trafo(AVal.constant(centredTrafo(size)), boxLeaf(color))
    : boxLeaf(color);
  return (applyScopeAttrs(leaf, augmentedScope));
}

/** The box of full edge lengths `size`, centred on the origin. */
function centredBox(size: V3d): Box3d {
  return Box3d.fromMinMax(new V3d(-size.x / 2, -size.y / 2, -size.z / 2), new V3d(size.x / 2, size.y / 2, size.z / 2));
}
/** Takes the unit cube `[0,1]³` to `centredBox(size)`. */
function centredTrafo(size: V3d): Trafo3d {
  return Trafo3d.translation(new V3d(-0.5, -0.5, -0.5)).mul(Trafo3d.scaling(size));
}

function SgQuad(props: SgQuadProps = {}): SgNode {
  const { width, height, color: colorOpt, Color, ...scope } = props;
  const colorFinal = (Color ?? colorOpt) as V4f | aval<V4f> | undefined;
  const leaf = quadLeaf({
    ...(width  !== undefined ? { width }  : {}),
    ...(height !== undefined ? { height } : {}),
    ...(colorFinal !== undefined ? { color: colorFinal } : {}),
  });
  return (applyScopeAttrs(leaf, scope as SgScopeProps));
}

// ---------------------------------------------------------------------------
// Generic helpers for shared-geometry primitive leaves
// ---------------------------------------------------------------------------

function leafFromHandle(handle: GeometryHandle, color: V4f | aval<V4f> | undefined): SgLeaf {
  const colorView = colorAval(color ?? new V4f(1, 1, 1, 1));
  const vertexAttrs = handle.vertexAttrs.add("Colors", colorView);
  return {
    kind: "Leaf",
    vertexAttributes: vertexAttrs,
    indices: handle.indices,
    drawCall: handle.drawCall,
  };
}

interface PrimitiveColorProps { Color?: V4f | aval<V4f>; }

// ---- Tetrahedron / Octahedron ----

// Auto-Intersectable for tetra/oct: read the canonical local-space
// corner positions from the shared geometry builders so the
// intersectable matches the rendered geometry exactly.
const tetraIntersectable = (): IIntersectable => {
  const c = tetrahedronCornersV3();
  return Intersectable.tetrahedron(
    new V3d(c.p0[0], c.p0[1], c.p0[2]), new V3d(c.p1[0], c.p1[1], c.p1[2]),
    new V3d(c.p2[0], c.p2[1], c.p2[2]), new V3d(c.p3[0], c.p3[1], c.p3[2]),
  );
};
const octaIntersectable = (): IIntersectable => {
  const c = octahedronCornersV3();
  return Intersectable.octahedron(
    new V3d(c.p00[0], c.p00[1], c.p00[2]), new V3d(c.p10[0], c.p10[1], c.p10[2]),
    new V3d(c.p11[0], c.p11[1], c.p11[2]), new V3d(c.p01[0], c.p01[1], c.p01[2]),
    new V3d(c.top[0], c.top[1], c.top[2]), new V3d(c.bottom[0], c.bottom[1], c.bottom[2]),
  );
};

function SgTetrahedron(props: PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, ...scope } = props;
  const leaf = leafFromHandle(getTetrahedronGeometry(), Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(tetraIntersectable()) };
  return (applyScopeAttrs(leaf, scopeProps));
}
function SgWireTetrahedron(props: PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, ...scope } = props;
  const leaf = leafFromHandle(getWireTetrahedronGeometry(), Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(tetraIntersectable()) };
  return (applyScopeAttrs(modeWrap(leaf, "line-list"), scopeProps));
}
function SgOctahedron(props: PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, ...scope } = props;
  const leaf = leafFromHandle(getOctahedronGeometry(), Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(octaIntersectable()) };
  return (applyScopeAttrs(leaf, scopeProps));
}
function SgWireOctahedron(props: PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, ...scope } = props;
  const leaf = leafFromHandle(getWireOctahedronGeometry(), Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(octaIntersectable()) };
  return (applyScopeAttrs(modeWrap(leaf, "line-list"), scopeProps));
}

// ---- Wire Box ----

function SgWireBox(props: { size?: V3d; box?: Box3d | aval<Box3d> } & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, size, box: boxArg, ...scope } = props;
  const handle = getWireBoxGeometry();
  // The shared wire-box geometry spans `[0,1]³`; placement is as for
  // `Sg.Box`: `box` → that Box3d, `size` → centred with those edge
  // lengths, none → the unit cube.
  let scopeProps: SgScopeProps = scope as SgScopeProps;
  let preTrafo: aval<Trafo3d> | undefined;
  if (boxArg !== undefined) {
    const fit = (b: Box3d): Trafo3d => Trafo3d.scaling(b.size()).mul(Trafo3d.translation(b.min));
    preTrafo = isAValRuntime(boxArg)
      ? (boxArg as aval<Box3d>).map(fit)
      : AVal.constant(fit(boxArg as Box3d));
    const inter: aval<IIntersectable> = isAValRuntime(boxArg)
      ? (boxArg as aval<Box3d>).map(b => Intersectable.box(b))
      : AVal.constant(Intersectable.box(boxArg as Box3d));
    if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(inter) };
  } else {
    if (size !== undefined) preTrafo = AVal.constant(centredTrafo(size));
    if (scopeProps.Intersectable === undefined) {
      const b = size !== undefined ? centredBox(size) : Box3d.fromMinMax(new V3d(0, 0, 0), new V3d(1, 1, 1));
      scopeProps = { ...scopeProps, Intersectable: autoIntersectable(Intersectable.box(b)) };
    }
  }
  const leaf = leafFromHandle(handle, Color);
  let n: SgNode = modeWrap(leaf, "line-list");
  if (preTrafo !== undefined) n = trafo(preTrafo, n);
  return (applyScopeAttrs(n, scopeProps));
}

// ---- Sphere ----

interface SphereSizeProps {
  radius?: number | aval<number>;
  center?: V3d | aval<V3d>;
  sphere?: Sphere3d | aval<Sphere3d>;
  tessellation?: number;
}

function SgSphere(props: SphereSizeProps & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, radius, center, sphere, tessellation, ...scope } = props;
  const tess = tessellation ?? 32;
  const handle = getSphereGeometry(tess);
  const leaf = leafFromHandle(handle, Color);

  let scopeProps: SgScopeProps = scope as SgScopeProps;
  let preTrafo: aval<Trafo3d> | undefined;
  if (sphere !== undefined) {
    preTrafo = isAValRuntime(sphere)
      ? (sphere as aval<Sphere3d>).map(s => Trafo3d.scaling(s.radius).mul(Trafo3d.translation(s.center)))
      : AVal.constant((() => {
          const s = sphere as Sphere3d;
          return Trafo3d.scaling(s.radius).mul(Trafo3d.translation(s.center));
        })());
    const inter: aval<IIntersectable> = isAValRuntime(sphere)
      ? (sphere as aval<Sphere3d>).map(s => Intersectable.sphere(s))
      : AVal.constant(Intersectable.sphere(sphere as Sphere3d));
    if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(inter) };
  } else if (radius !== undefined || center !== undefined) {
    const r: aval<number> = liftAval(radius ?? 1);
    const c: aval<V3d> = liftAval(center ?? new V3d(0, 0, 0));
    preTrafo = AVal.zip(r, c).map((rv, cv) => Trafo3d.scaling(rv).mul(Trafo3d.translation(cv)));
    const interAval = AVal.zip(r, c).map((rv, cv) => Intersectable.sphere(new Sphere3d(cv, rv)));
    if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(interAval) };
  } else {
    if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(Intersectable.sphere(new Sphere3d(new V3d(0, 0, 0), 1))) };
  }

  let n: SgNode = leaf;
  if (preTrafo !== undefined) n = trafo(preTrafo, n);
  return (applyScopeAttrs(n, scopeProps));
}

function SgWireSphere(props: SphereSizeProps & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, radius, center, sphere, tessellation, ...scope } = props;
  const tess = tessellation ?? 32;
  const handle = getWireSphereGeometry(tess);
  const leaf = leafFromHandle(handle, Color);
  let scopeProps: SgScopeProps = scope as SgScopeProps;
  let preTrafo: aval<Trafo3d> | undefined;
  if (sphere !== undefined) {
    preTrafo = isAValRuntime(sphere)
      ? (sphere as aval<Sphere3d>).map(s => Trafo3d.scaling(s.radius).mul(Trafo3d.translation(s.center)))
      : AVal.constant((() => {
          const s = sphere as Sphere3d;
          return Trafo3d.scaling(s.radius).mul(Trafo3d.translation(s.center));
        })());
    const inter: aval<IIntersectable> = isAValRuntime(sphere)
      ? (sphere as aval<Sphere3d>).map(s => Intersectable.sphere(s))
      : AVal.constant(Intersectable.sphere(sphere as Sphere3d));
    if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(inter) };
  } else if (radius !== undefined || center !== undefined) {
    const r: aval<number> = liftAval(radius ?? 1);
    const c: aval<V3d> = liftAval(center ?? new V3d(0, 0, 0));
    preTrafo = AVal.zip(r, c).map((rv, cv) => Trafo3d.scaling(rv).mul(Trafo3d.translation(cv)));
    const interAval = AVal.zip(r, c).map((rv, cv) => Intersectable.sphere(new Sphere3d(cv, rv)));
    if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(interAval) };
  }
  let n: SgNode = modeWrap(leaf, "line-list");
  if (preTrafo !== undefined) n = trafo(preTrafo, n);
  return (applyScopeAttrs(n, scopeProps));
}

// ---- Cylinder / Cone ----
//
// Canonical local space (matches the shared geometry):
//   Cylinder: radius 1, axis from (0,0,0) to (0,0,1).
//   Cone:     apex at (0,0,0), base disc at z=1 of radius 1
//             (45° half-angle).
//
// Auto-Intersectable wires the matching shape. Callers that scale
// non-uniformly or replace the geometry can pass an explicit
// Intersectable scope prop to override.

interface TessProps { tessellation?: number }

const unitCylinderIntersectable = (): IIntersectable =>
  Intersectable.cylinder(new Cylinder3d(new V3d(0, 0, 0), new V3d(0, 0, 1), 1));
const unitConeIntersectable = (): IIntersectable =>
  Intersectable.cone(new Cone3d(new V3d(0, 0, 0), new V3d(0, 0, 1), Math.atan2(1, 1)));

function SgCylinder(props: TessProps & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, tessellation, ...scope } = props;
  const handle = getCylinderGeometry(tessellation ?? 32);
  const leaf = leafFromHandle(handle, Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(unitCylinderIntersectable()) };
  return (applyScopeAttrs(leaf, scopeProps));
}
function SgWireCylinder(props: TessProps & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, tessellation, ...scope } = props;
  const handle = getWireCylinderGeometry(tessellation ?? 32);
  const leaf = leafFromHandle(handle, Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(unitCylinderIntersectable()) };
  return (applyScopeAttrs(modeWrap(leaf, "line-list"), scopeProps));
}
function SgCone(props: TessProps & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, tessellation, ...scope } = props;
  const handle = getConeGeometry(tessellation ?? 32);
  const leaf = leafFromHandle(handle, Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(unitConeIntersectable()) };
  return (applyScopeAttrs(leaf, scopeProps));
}
function SgWireCone(props: TessProps & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, tessellation, ...scope } = props;
  const handle = getWireConeGeometry(tessellation ?? 32);
  const leaf = leafFromHandle(handle, Color);
  let scopeProps = scope as SgScopeProps;
  if (scopeProps.Intersectable === undefined) scopeProps = { ...scopeProps, Intersectable: autoIntersectable(unitConeIntersectable()) };
  return (applyScopeAttrs(modeWrap(leaf, "line-list"), scopeProps));
}

// ---- Fullscreen / Screen quads ----

// ---- Generic leaf with caller-supplied geometry ----

interface SgLeafJsxProps {
  vertexAttributes:   HashMap<string, BufferView>;
  instanceAttributes?: HashMap<string, BufferView>;
  indices?:           BufferView | BufferView | undefined;
  drawCall:           aval<DrawCall>;
}

/**
 * `<Sg.Leaf vertexAttributes={…} indices={…} drawCall={…} />`
 *
 * A leaf with caller-provided geometry — the equivalent of the
 * imperative `Sg.leaf({…})` factory but mountable as a JSX element so
 * it can carry scope props (`Trafo`, `Uniform`, `Shader`, render-state,
 * event handlers, …) and read like the rest of the Sg tree.
 *
 * `props.children` is ignored (a leaf has no scene-graph children).
 */
function SgLeafComponent(props: SgLeafJsxProps & SgScopeProps): SgNode {
  const { vertexAttributes, instanceAttributes, indices, drawCall, ...scope } = props;
  const node = leaf({
    vertexAttributes,
    ...(instanceAttributes !== undefined ? { instanceAttributes } : {}),
    ...(indices !== undefined ? { indices } : {}),
    drawCall,
  });
  return (applyScopeAttrs(node, scope as SgScopeProps));
}

function SgFullscreenQuad(props: PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, ...scope } = props;
  const leaf = leafFromHandle(getFullscreenQuadGeometry(), Color);
  return (applyScopeAttrs(leaf, scope as SgScopeProps));
}
function SgScreenQuad(props: { z?: number } & PrimitiveColorProps & SgScopeProps = {}): SgNode {
  const { Color, z, ...scope } = props;
  const leaf = leafFromHandle(getScreenQuadGeometry(z ?? 0), Color);
  return (applyScopeAttrs(leaf, scope as SgScopeProps));
}

function modeWrap(leaf: SgLeaf, m: "line-list" | "triangle-list"): SgNode {
  return mode(AVal.constant(m))(leaf);
}

// ---------------------------------------------------------------------------
// Children-walker — extract SgNodes from JSX children
// ---------------------------------------------------------------------------

/**
 * Walk a JSX-children value and produce a single `SgNode`.
 *
 *   - Tagged Fragment carriers (built by `sgVNode`) → unwrap.
 *   - Component VNodes → call type fn and recurse.
 *   - Plain Fragment VNodes → recurse on `props.children`.
 *   - Arrays → flatten + group.
 *   - aval<SgNode>  → SgAdaptiveGroup.
 *   - alist<SgNode> → SgGroup.
 *   - aset<SgNode>  → SgUnorderedGroup.
 *   - Raw `SgNode` (object with a known `kind`) → pass through.
 *   - Everything else → ignored.
 *
 * Multi-segment children (mixing leaves + alists + asets) preserve
 * each segment's container shape — see CLAUDE.md "heterogeneous
 * JSX children" rule.
 */
export function collectSgChildren(value: unknown): SgNode {
  const segments = collectImpl(value);
  if (segments.length === 0) return empty;
  if (segments.length === 1) return segments[0]!;
  return group(segments);
}

function collectImpl(value: unknown): SgNode[] {
  if (value === null || value === undefined || value === false || value === true) return [];
  if (Array.isArray(value)) {
    const out: SgNode[] = [];
    for (const v of value) out.push(...collectImpl(v));
    return out;
  }
  if (isVNode(value)) {
    const v: { _tag: string; type?: (p: unknown) => unknown; props: { children?: unknown } } = value as never;
    if (v._tag === "component") return collectImpl(v.type!(v.props));
    if (v._tag === "fragment")  return collectImpl(v.props.children);
    return []; // element VNode — HTML inside RenderControl has no surface
  }
  if (isRawSgNode(value)) return [value];
  // Function children act as `Sg.delay`: invoked once per traversal
  // with the fully-accumulated TraversalState. Lets callers read
  // viewport / view / proj / time / etc. inline without an explicit
  // `Sg.delay` wrapper.
  if (typeof value === "function") {
    return [delay(value as (state: import("./traversalState.js").TraversalState) => SgChild)];
  }
  // Adaptive containers — each entry can be anything `collectImpl`
  // accepts (raw SgNode, sgVNode, JSX `ComponentVNode`, Fragment,
  // function-form delay, …). We funnel every entry through
  // `collectSgChildren`, which returns a single SgNode (grouping
  // multi-segment results), and let the adaptive collection's own
  // `.map` propagate deltas — no eager materialisation.
  if (isAVal(value))  return [adaptive((value as aval<unknown>).map(v => collectSgChildren(v)))];
  if (isAList(value)) return [group((value as alist<unknown>).map(v => collectSgChildren(v)))];
  if (isASet(value))  return [unordered((value as aset<unknown>).map(v => collectSgChildren(v)))];
  return [];
}

function isRawSgNode(value: unknown): value is SgNode {
  if (value === null || typeof value !== "object") return false;
  const kind = (value as { kind?: unknown }).kind;
  return typeof kind === "string" && SG_KINDS.has(kind);
}

// ---------------------------------------------------------------------------
// Unified `Sg` namespace — JSX function + imperative + helpers + sub-components
// ---------------------------------------------------------------------------

export interface SgNamespace {
  // JSX call signature
  (props: SgScopeProps): SgNode;

  // Sub-components (JSX)
  Unordered: typeof SgUnordered;
  Adaptive:  typeof SgAdaptive;
  Box:       typeof SgBox;
  Quad:      typeof SgQuad;
  Tetrahedron: typeof SgTetrahedron;
  WireTetrahedron: typeof SgWireTetrahedron;
  Octahedron:  typeof SgOctahedron;
  WireOctahedron: typeof SgWireOctahedron;
  WireBox:     typeof SgWireBox;
  Sphere:      typeof SgSphere;
  WireSphere:  typeof SgWireSphere;
  Cylinder:    typeof SgCylinder;
  WireCylinder: typeof SgWireCylinder;
  Cone:        typeof SgCone;
  WireCone:    typeof SgWireCone;
  Leaf:        typeof SgLeafComponent;
  FullscreenQuad: typeof SgFullscreenQuad;
  ScreenQuad:  typeof SgScreenQuad;

  // Imperative builders — return SgNode / SgLeaf for code-
  // generated trees and inside `Sg.delay`.
  empty:       SgNode;
  leaf:        typeof leaf;
  group:       typeof group;
  unordered:   typeof unordered;
  adaptive:    typeof adaptive;
  trafo:       typeof trafo;
  shader:      typeof shader;
  uniform:     typeof uniform;
  blendMode:   typeof blendMode;
  cursor:      typeof cursor;
  pickThrough: typeof pickThrough;
  intersectable: typeof intersectable;
  pixelSnapRadius: typeof pixelSnapRadius;
  pickPriority:    typeof pickPriority;
  billboard:       typeof billboard;
  pixelScale:      typeof pixelScale;
  pickTag:         typeof pickTag;
  on:          typeof on;
  onClick:        typeof onClick;
  onPointerDown:  typeof onPointerDown;
  onPointerUp:    typeof onPointerUp;
  onPointerMove:  typeof onPointerMove;
  onPointerEnter: typeof onPointerEnter;
  onPointerLeave: typeof onPointerLeave;
  onTap:          typeof onTap;
  onDoubleTap:    typeof onDoubleTap;
  onLongPress:    typeof onLongPress;
  onWheel:        typeof onWheel;
  onFocus:        typeof onFocus;
  onBlur:         typeof onBlur;
  onKeyDown:      typeof onKeyDown;
  onKeyUp:        typeof onKeyUp;
  onKeyPress:     typeof onKeyPress;
  onDragStart:    typeof onDragStart;
  onDrag:         typeof onDrag;
  onDragEnd:      typeof onDragEnd;
  onDoubleClick:  typeof onDoubleClick;
  onKeyInput:     typeof onKeyInput;
  active:      typeof active;
  view:        typeof viewScope;
  proj:        typeof projScope;
  camera:      typeof camera;
  delay:       typeof delay;
  // Imperative primitives (lowercase) — same draws as `<Sg.Box/>`/
  // `<Sg.Quad/>` but as plain SgLeaf values, usable inside `delay`.
  box:         typeof boxLeaf;
  quad:        typeof quadLeaf;

  // Math helpers (return Trafo3d, plain or aval)
  identity:  Trafo3d;
  translate: typeof translate;
  scale:     typeof scale;
  rotate:    typeof rotate;
  trafoOf:   typeof trafoOf;

  // Phase 1 builders
  depthTest:    typeof depthTest;
  depthMask:    typeof depthMask;
  depthBias:    typeof depthBias;
  depthClamp:   typeof depthClamp;
  cullMode:     typeof cullMode;
  frontFace:    typeof frontFace;
  fillMode:     typeof fillMode;
  blendConstant: typeof blendConstant;
  colorMask:    typeof colorMask;
  stencilMode:  typeof stencilMode;
  pass:         typeof pass;
  linearPass:   typeof linearPass;
  transparent:  typeof transparent;
  opaque:       typeof opaque;
  RenderPass:   typeof RenderPass;

  // Phase 2 builders
  vertexAttributes:   typeof vertexAttributes;
  instanceAttributes: typeof instanceAttributes;
  index:              typeof index;
  mode:               typeof mode;

  // Phase 3 builders
  noEvents:          typeof noEvents;
  forcePixelPicking: typeof forcePixelPicking;
  canFocus:          typeof canFocus;
  pickContext:       typeof pickContext;

  // Auto-instancing
  instanced:         typeof instanced;
  instancedTrafos:   typeof instancedTrafos;
}

export const Sg: SgNamespace = (() => {
  const fn = SgScope as SgNamespace;
  fn.Unordered = SgUnordered;
  fn.Adaptive  = SgAdaptive;
  fn.Box       = SgBox;
  fn.Quad      = SgQuad;
  fn.Tetrahedron = SgTetrahedron;
  fn.WireTetrahedron = SgWireTetrahedron;
  fn.Octahedron = SgOctahedron;
  fn.WireOctahedron = SgWireOctahedron;
  fn.WireBox = SgWireBox;
  fn.Sphere = SgSphere;
  fn.WireSphere = SgWireSphere;
  fn.Cylinder = SgCylinder;
  fn.WireCylinder = SgWireCylinder;
  fn.Cone = SgCone;
  fn.WireCone = SgWireCone;
  fn.Leaf = SgLeafComponent;
  fn.FullscreenQuad = SgFullscreenQuad;
  fn.ScreenQuad = SgScreenQuad;
  fn.empty       = empty;
  fn.leaf        = leaf;
  fn.group       = group;
  fn.unordered   = unordered;
  fn.adaptive    = adaptive;
  fn.trafo       = trafo;
  fn.shader      = shader;
  fn.uniform     = uniform;
  fn.blendMode   = blendMode;
  fn.cursor      = cursor;
  fn.pickThrough = pickThrough;
  fn.intersectable = intersectable;
  fn.pixelSnapRadius = pixelSnapRadius;
  fn.pickPriority    = pickPriority;
  fn.billboard       = billboard;
  fn.pixelScale      = pixelScale;
  fn.pickTag         = pickTag;
  fn.on          = on;
  fn.onClick        = onClick;
  fn.onPointerDown  = onPointerDown;
  fn.onPointerUp    = onPointerUp;
  fn.onPointerMove  = onPointerMove;
  fn.onPointerEnter = onPointerEnter;
  fn.onPointerLeave = onPointerLeave;
  fn.onTap          = onTap;
  fn.onDoubleTap    = onDoubleTap;
  fn.onLongPress    = onLongPress;
  fn.onWheel        = onWheel;
  fn.onFocus        = onFocus;
  fn.onBlur         = onBlur;
  fn.onKeyDown      = onKeyDown;
  fn.onKeyUp        = onKeyUp;
  fn.onKeyPress     = onKeyPress;
  fn.onDragStart    = onDragStart;
  fn.onDrag         = onDrag;
  fn.onDragEnd      = onDragEnd;
  fn.onDoubleClick  = onDoubleClick;
  fn.onKeyInput     = onKeyInput;
  fn.active      = active;
  fn.view        = viewScope;
  fn.proj        = projScope;
  fn.camera      = camera;
  fn.delay       = delay;
  fn.box         = boxLeaf;
  fn.quad        = quadLeaf;
  fn.identity    = identity;
  fn.translate   = translate;
  fn.scale       = scale;
  fn.rotate      = rotate;
  fn.trafoOf     = trafoOf;
  fn.depthTest    = depthTest;
  fn.depthMask    = depthMask;
  fn.depthBias    = depthBias;
  fn.depthClamp   = depthClamp;
  fn.cullMode     = cullMode;
  fn.frontFace    = frontFace;
  fn.fillMode     = fillMode;
  fn.blendConstant = blendConstant;
  fn.colorMask    = colorMask;
  fn.stencilMode  = stencilMode;
  fn.pass         = pass;
  fn.linearPass   = linearPass;
  fn.transparent  = transparent;
  fn.opaque       = opaque;
  fn.RenderPass   = RenderPass;
  fn.vertexAttributes   = vertexAttributes;
  fn.instanceAttributes = instanceAttributes;
  fn.index              = index;
  fn.mode               = mode;
  fn.noEvents          = noEvents;
  fn.forcePixelPicking = forcePixelPicking;
  fn.canFocus          = canFocus;
  fn.pickContext       = pickContext;
  fn.instanced         = instanced;
  fn.instancedTrafos   = instancedTrafos;
  // Flag the JSX function-components so the jsx-runtime calls them
  // eagerly and returns their `SgNode` directly (no carrier VNode).
  // `fn` itself backs `<Sg ...>`; the rest back `<Sg.Box/>` etc.
  // Lowercase imperative builders are never used as JSX types and
  // stay unflagged.
  for (const c of [
    fn,
    fn.Unordered, fn.Adaptive,
    fn.Box, fn.Quad, fn.Tetrahedron, fn.WireTetrahedron,
    fn.Octahedron, fn.WireOctahedron, fn.WireBox,
    fn.Sphere, fn.WireSphere, fn.Cylinder, fn.WireCylinder,
    fn.Cone, fn.WireCone, fn.Leaf, fn.FullscreenQuad, fn.ScreenQuad,
  ]) {
    (c as { __isSg?: boolean }).__isSg = true;
  }
  return fn;
})();

void Shift3d;
