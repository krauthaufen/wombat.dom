// TraversalState — the immutable per-scope state walked from root
// to leaves during scene-graph evaluation.
//
// Every `with*` method returns a new `TraversalState`. The default
// values come from `TraversalState.empty`. The composition rules
// below mirror the per-attribute semantics declared in `sg.ts`.
//
// Why a class with `with*` methods rather than a record + free
// functions: with `readonly` fields + private constructor we can't
// accidentally mutate; static helpers stay easy to grep for; method
// chaining reads naturally on the call site.
//
// ---------------------------------------------------------------
// Composition rules (recap)
// ---------------------------------------------------------------
//
//   model:       composes  (Trafo3d.mul — see §matrix order below)
//   uniforms:    composes  (HashMap merge, inner-wins)
//   handlers:    composes  (append to chain — outer + inner fire)
//   shader:      overrides
//   blendMode:   overrides
//   cursor:      overrides
//   pickThrough: overrides
//   intersectable: overrides
//   pixelSnapRadius: overrides
//   active:      AND-composes
//
// ---------------------------------------------------------------
// Matrix-order convention
// ---------------------------------------------------------------
//
// `wombat.base`'s `Trafo3d.mul` reads `a.mul(b).transform(v) ===
// b.transform(a.transform(v))` — i.e. `a.mul(b)` "applies a, then
// b" to a point. This is the OPPOSITE of F# Aardvark.Base's `*`
// operator. Be careful when porting expressions.
//
// When entering a `<Sg Trafo={T}>` scope, the leaf's local point
// should be transformed first by T, then by the parent's
// accumulated model. So the new model is `T.mul(parentModel)`.
// (`pushTrafo`.)
//
// For an array `[A, B, C]` at one scope: index 0 (A) is outermost
// — applied last. Composed scope-trafo applied to a point: first
// C, then B, then A. Compute by forward iteration:
//
//   acc = identity;
//   for i in 0..n-1: acc = arr[i].mul(acc);
//
// (See `composeTrafoArray`.)

import {
  AVal,
  HashMap,
  type aval,
} from "@aardworx/wombat.adaptive";
import { Trafo3d, V2i, V3d, V3f, type IIntersectable } from "@aardworx/wombat.base";
import type { Effect } from "@aardworx/wombat.shader";
import type { BlendState, BufferView, PipelineState, IUniformProvider } from "@aardworx/wombat.rendering/core";
import type {
  BlendConstantValue,
  ColorMaskValue,
  CullValue,
  DepthBiasValue,
  DepthCompare,
  EventHandlers,
  FillModeValue,
  FrontFaceValue,
  ModeValue,
  StencilModeValue,
  TrafoValue,
} from "./sg.js";
import type { LeafPickEntry } from "./picking/registry.js";
import {
  anchoredTrafoRules, anchoredModelTrafo, ANCHOR_LEAF, ANCHOR_INNER_LEAF, ANCHOR_SCALE_LEAF,
  type AnchoredKind, type DerivedRule,
} from "@aardworx/wombat.rendering/runtime";

/**
 * A `Billboard` / `PixelScale` scope the state is under (see
 * `TraversalState.pushAnchor`). While set, the state's `_modelU` /
 * `modelChain` hold only the trafos INSIDE the scope.
 */
export interface AnchorState {
  readonly kind: AnchoredKind;
  /** The model trafo accumulated above the scope (lazy, like `model`). */
  readonly outer: () => aval<Trafo3d>;
  /** Framebuffer pixels per model unit, for the pixel kinds. */
  readonly pixel: aval<number> | undefined;
}

/** A model chain under a `Billboard` / `PixelScale` scope: the trafos inside the scope, and the scope. */
type AnchoredChain = readonly aval<Trafo3d>[] & { anchor?: AnchorState };
function anchoredChain(chain: aval<Trafo3d>[], anchor: AnchorState): readonly aval<Trafo3d>[] {
  (chain as aval<Trafo3d>[] & { anchor?: AnchorState }).anchor = anchor;
  return chain;
}

const IDENTITY_TRAFO: aval<Trafo3d> = AVal.constant(Trafo3d.identity);

/** The local-to-world trafo of an anchored subtree, in doubles (the renderer's rules through its interpreter). */
function anchoredWorld(kind: AnchoredKind, view: Trafo3d, proj: Trafo3d, outer: Trafo3d, inner: Trafo3d, scale: Trafo3d): Trafo3d {
  const m = anchoredModelTrafo(kind, (name) =>
    name === "View" ? view : name === "Proj" ? proj : name === ANCHOR_LEAF ? outer : name === ANCHOR_INNER_LEAF ? inner
    : name === ANCHOR_SCALE_LEAF ? scale : undefined);
  return Trafo3d.fromMatrices(m.forward, m.backward);
}

// `BillboardScale`: 2 * pixels / viewport height as a scaling trafo, one
// aval per (viewport, size) so every scope of one size under one viewport
// shares one constituent on the GPU.
const _anchorScaleByNumber = new WeakMap<object, Map<number, aval<Trafo3d>>>();
const _anchorScaleByAval = new WeakMap<object, WeakMap<object, aval<Trafo3d>>>();
function anchorScale(viewport: aval<{ width: number; height: number }>, pixel: aval<number>): aval<Trafo3d> {
  const scaling = (v: { height: number }, n: number): Trafo3d => Trafo3d.scaling(2 * n / Math.max(v.height, 1));
  if (pixel.isConstant) {
    // AVal.force OK: isConstant
    const n = pixel.force();
    let byN = _anchorScaleByNumber.get(viewport);
    if (byN === undefined) { byN = new Map(); _anchorScaleByNumber.set(viewport, byN); }
    let a = byN.get(n);
    if (a === undefined) { a = AVal.map(viewport, (v: { height: number }) => scaling(v, n)); byN.set(n, a); }
    return a;
  }
  let byA = _anchorScaleByAval.get(viewport);
  if (byA === undefined) { byA = new WeakMap(); _anchorScaleByAval.set(viewport, byA); }
  let a = byA.get(pixel);
  if (a === undefined) { a = AVal.zip(viewport, pixel).map((v, n) => scaling(v, n)); byA.set(pixel, a); }
  return a;
}

// ---------------------------------------------------------------------------
// Helpers — value-or-aval normalisation
// ---------------------------------------------------------------------------

const isAval = <T>(v: T | aval<T>): v is aval<T> =>
  typeof v === "object" && v !== null && "getValue" in (v as object);

const asAval = <T>(v: T | aval<T>): aval<T> =>
  isAval(v) ? v : AVal.constant(v);

// ---------------------------------------------------------------------------
// Compose a Trafo array into a single aval<Trafo3d>
// ---------------------------------------------------------------------------

/**
 * Reduce a {@link TrafoValue} (single, aval, or array) into one
 * `aval<Trafo3d>` honouring the array-composition rule. For a
 * static value this is a constant aval. Mixing static and aval
 * elements yields an aval that depends on the dynamic ones only.
 */
export function composeTrafoValue(value: TrafoValue): aval<Trafo3d> {
  if (Array.isArray(value)) {
    return composeTrafoArray(value);
  }
  return asAval(value as Trafo3d | aval<Trafo3d>);
}

function composeTrafoArray(arr: ReadonlyArray<Trafo3d | aval<Trafo3d>>): aval<Trafo3d> {
  if (arr.length === 0) return AVal.constant(Trafo3d.identity);
  if (arr.length === 1) return asAval(arr[0]!);
  // Lift each element to an aval, then zip and reduce by mul.
  const lifted = arr.map(asAval);
  // All-constant array → fold to one constant aval (same reduction order as the
  // map below) so it stays foldable in the modelChain constant-run pass instead
  // of being an opaque computed node.
  if (lifted.every((a) => a.isConstant)) {
    let acc: Trafo3d = Trafo3d.identity;
    for (const a of lifted) acc = a.force().mul(acc);
    return AVal.constant(acc);
  }
  return AVal.zip(...lifted).map((...vs: Trafo3d[]) => {
    let acc: Trafo3d = Trafo3d.identity;
    // Forward iteration: acc = arr[i].mul(acc) — see file header.
    for (let i = 0; i < vs.length; i++) {
      acc = vs[i]!.mul(acc);
    }
    return acc;
  });
}

/** Compose two `aval<Trafo3d>` per scope-descent rule: child applies first, parent last. */
export function composeModel(parent: aval<Trafo3d>, child: aval<Trafo3d>): aval<Trafo3d> {
  // child.mul(parent) === "first child, then parent" — see header.
  // One changing side over a constant other (a leaf's own trafo under a
  // static parent, per leaf): a plain map over the changing side — the
  // same value, without the argument plumbing `zip(...).map` builds
  // around a constant input (three arrays and two closures per aval).
  if (parent.isConstant && !child.isConstant) {
    // Why force here: constant — immutable by definition.
    const p = parent.force();
    return child.map((c) => c.mul(p));
  }
  if (child.isConstant && !parent.isConstant) {
    // Why force here: constant — immutable by definition.
    const c = child.force();
    return parent.map((p) => c.mul(p));
  }
  return AVal.zip(child, parent).map((c, p) => c.mul(p));
}

// ---------------------------------------------------------------------------
// TraversalState
// ---------------------------------------------------------------------------

/**
 * Names the auto-injected uniform resolver can produce — the standard
 * transforms + their composites + inverses + the normal matrix +
 * camera/light location + viewport. Listed so `names()` works for
 * diagnostics; each value's aval chain is built lazily on `tryGet`, so
 * a leaf only ever materialises the ~2-4 a shader actually references.
 * (Mirrors Aardvark.Rendering's `tryGetDerivedUniform` table.)
 */
export const AUTO_UNIFORM_NAMES: readonly string[] = [
  "ModelTrafo", "ViewTrafo", "ProjTrafo",
  "ModelViewTrafo", "ViewProjTrafo", "ModelViewProjTrafo",
  "ModelTrafoInv", "ViewTrafoInv", "ProjTrafoInv",
  "ModelViewTrafoInv", "ViewProjTrafoInv", "ModelViewProjTrafoInv",
  "NormalMatrix", "CameraLocation", "LightLocation", "ViewLightLocation", "ViewportSize",
];

/**
 * Per-scope state accumulated while walking the scene graph. All
 * fields are readonly; mutators return new instances. Avals are
 * persistent values themselves — composing into the state never
 * disturbs unrelated graph dependencies.
 *
 * `TraversalState` is itself an {@link IUniformProvider}: `tryGet`
 * resolves `<Sg Uniform={…}>` scope entries and the auto-injected
 * derived trafos (computed on the fly from `model`/`view`/`proj` —
 * `compose(view, proj)` etc. are memoised by the adaptive plugin on
 * (a,b) identity, so recomputing per call is idempotent and no
 * per-leaf cache is needed). `buildRenderObject` overlays only the
 * leaf-local `PickId` on top — so the per-leaf uniform plumbing is a
 * single small overlay map instead of a merge + texture-split + lazy-
 * provider closure + Map allocated for every leaf.
 *
 * @remarks `view`, `proj`, and `viewport` are populated by the
 * `<Sg.RenderControl>` shell that owns the canvas (M4) and by an
 * `<Sg.Camera>` attribute scope (M5). They start out as
 * `Trafo3d.identity` / `{ width: 1, height: 1 }` so that a leaf
 * accidentally evaluated outside a render control still gets a
 * sane (if useless) state to consume.
 */
/**
 * Uniform scopes as a parent-linked delta chain (scene-templates M2).
 * Each `<Sg.Uniform>` push is one node holding the scope's OWN entry
 * map (allocated by the constructor anyway); lookup walks own-first →
 * parent, which reproduces the old HashMap-merge inner-wins shadowing
 * exactly. `toMap()` materializes for the rare consumer that needs a
 * flat map (cached per node).
 */
export class UniformScopeChain {
  static readonly empty = new UniformScopeChain(undefined, HashMap.empty<string, aval<unknown>>());

  private _materialized: HashMap<string, aval<unknown>> | undefined;

  constructor(
    readonly parent: UniformScopeChain | undefined,
    readonly entries: HashMap<string, aval<unknown>>,
  ) {}

  tryFind(name: string): aval<unknown> | undefined {
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    let c: UniformScopeChain | undefined = this;
    while (c !== undefined) {
      const v = c.entries.tryFind(name);
      if (v !== undefined) return v;
      c = c.parent;
    }
    return undefined;
  }

  get isEmpty(): boolean {
    return this.entries.count === 0 && (this.parent === undefined || this.parent.isEmpty);
  }

  /** Flat inner-wins map — outer entries added first, inner overwrite. */
  toMap(): HashMap<string, aval<unknown>> {
    if (this._materialized !== undefined) return this._materialized;
    let m = this.parent !== undefined ? this.parent.toMap() : HashMap.empty<string, aval<unknown>>();
    for (const [k, v] of this.entries) m = m.add(k, v);
    this._materialized = m;
    return m;
  }
}

export class TraversalState implements IUniformProvider {
  /** Local-to-world model trafo. Starts at identity. */
  get model(): aval<Trafo3d> {
    if (this.anchor !== undefined) return this.modelLazy()();
    const u = this._modelU;
    return typeof u === "function" ? u() : u;
  }

  /** Thunk form of `model` — hand this to per-leaf registrations so
   *  the composite is only built on first actual use. Memoized. */
  modelLazy(): () => aval<Trafo3d> {
    if (this._modelLazyMemo === undefined) {
      const u = this._modelU;
      const anchor = this.anchor;
      if (anchor !== undefined) {
        // Under a Billboard / PixelScale scope the local-to-world trafo
        // depends on the camera. The renderer derives it on the GPU; this
        // CPU twin (the same rules, in doubles) is for what happens outside
        // it — event coordinates, a classic-path uniform — and is built
        // and evaluated only when one of those asks.
        const view = this.view, proj = this.proj, viewport = this.viewport;
        let cache: aval<Trafo3d> | undefined;
        this._modelLazyMemo = () => {
          if (cache === undefined) {
            const inner = typeof u === "function" ? u() : u;
            const scale = anchor.pixel !== undefined ? anchorScale(viewport, anchor.pixel) : IDENTITY_TRAFO;
            const kind = anchor.kind;
            cache = AVal.zip(view, proj, anchor.outer(), inner, scale).map((v, p, a, i, k) => anchoredWorld(kind, v, p, a, i, k));
          }
          return cache;
        };
      } else {
        this._modelLazyMemo = typeof u === "function" ? u : () => u;
      }
    }
    return this._modelLazyMemo;
  }
  /**
   * The `Billboard` / `PixelScale` scope this state is under, if any.
   * Kept on the model chain (which starts again at the scope and is
   * copied by every trafo scope below it) and not in a field of its own: a
   * state is retained per scope of every leaf of a scene, and a field
   * would cost every one of them for a scope few leaves are under.
   */
  get anchor(): AnchorState | undefined {
    return (this.modelChain as AnchoredChain).anchor;
  }
  /**
   * The accumulated `Model` ancestor trafo chain (root→leaf), one entry per
   * `<Sg Trafo>` scope. The heap path consumes this (`RenderObject.modelChain`)
   * and composes per-RO Model on the GPU — so a shared root trafo over N
   * descendants never fans out to N composed CPU avals. `model` (the eager
   * composite) is kept for the legacy/CPU path but stays UNOBSERVED on the heap
   * path (the heap reads the chain, not the composite). See
   * docs/gpu-transform-propagation.md in wombat.rendering.
   */
  readonly modelChain: readonly aval<Trafo3d>[];
  /** World-to-view trafo (camera). Starts at identity. */
  readonly view: aval<Trafo3d>;
  /** View-to-clip projection. Starts at identity. */
  readonly proj: aval<Trafo3d>;
  /** Pixel viewport size. Starts at (1, 1) — replaced by `<RenderControl>`. */
  readonly viewport: aval<{ width: number; height: number }>;
  /** Innermost shader-scope effect, or `undefined` if no Shader scope was entered. */
  readonly shader: Effect | undefined;
  /** Lazily-composed model: either a concrete aval (explicit sets,
   *  instancing reset, the root identity) or a memoizing thunk built
   *  by `pushTrafo` — the composite MapVal per Trafo scope is only
   *  created when something actually pulls `model` (classic-path
   *  uniforms, BVH registration, event dispatch). The heap path
   *  (modelChain + GPU recipes) never does, so rows never pay it. */
  private readonly _modelU: aval<Trafo3d> | (() => aval<Trafo3d>);
  private _modelLazyMemo: (() => aval<Trafo3d>) | undefined;

  /** Uniform scopes as a parent-linked delta chain; inner-wins on
   *  conflict (achieved by lookup order — own entries first, then the
   *  parent chain). A scope push is ONE small allocation reusing the
   *  bag's own entry map; nothing is merged or copied, so 10k sibling
   *  leaves share the whole ancestor chain (scene-templates M2). */
  readonly uniforms: UniformScopeChain;
  /** Innermost blend mode, or `undefined`. */
  readonly blendMode: BlendState | undefined;
  /** Innermost cursor; an aval is fine because Cursor is a CSS prop, not a pipeline state. */
  readonly cursor: aval<string> | undefined;
  /** Innermost pick-through value; defaults to `false`. */
  readonly pickThrough: boolean;
  /**
   * Innermost intersectable scope, or `undefined` if no
   * `<Sg Intersectable=...>` scope was entered. Consumed by the pick
   * dispatcher's BVH ray fall-through.
   */
  readonly intersectable: aval<IIntersectable> | undefined;
  /**
   * Innermost pixel-snap-radius (device pixels). Defaults to
   * `AVal.constant(1)`. The dispatcher clamps to `[0, 16]`.
   */
  readonly pixelSnapRadius: aval<number>;
  /** Pick priority (int, default 0, negatives allowed; clamp [-8,7]):
   *  highest priority within its own snap radius wins the pick. */
  readonly pickPriority: aval<number>;
  /** Innermost `<Sg PickTag>` value (opaque app row key), or undefined. */
  readonly pickTag: unknown;
  /** Active conjunction across all enclosing Active scopes. Defaults to `true`. */
  readonly active: aval<boolean>;
  /**
   * Event-handler chain, in capture order (outermost first). Empty
   * by default. Append-only — each new scope appends an entry; the
   * walker dispatches in order for capture phase, reversed for
   * bubble phase.
   *
   * Each entry carries both the scope's `EventHandlers` (the
   * identity carrier — same reference across sibling leaves under
   * the same On scope, used by the dispatcher's prefix diff) and a
   * snapshot of `state.model` taken when the scope was pushed (the
   * trafo accumulated UP TO AND INCLUDING this scope). The
   * dispatcher applies that local2World during capture/bubble so
   * each level's handlers see `e.position` etc. in their own local
   * frame. F# parity: `event.Transformed(model)` —
   * `Aardvark.Dom/SceneGraph/TraversalState.fs runCapture/runBubble`.
   */
  readonly handlers: ReadonlyArray<LeafPickEntry>;

  // ---------------- Phase 1 — render-state -----------------------------

  /** Innermost depth-test mode. Defaults to `"less"`. */
  readonly depthTest: aval<DepthCompare>;
  /** Innermost depth-write mask. Defaults to `true`. */
  readonly depthMask: aval<boolean>;
  /** Innermost depth-bias triple, or `undefined` for no bias. */
  readonly depthBias: aval<DepthBiasValue> | undefined;
  /** Unclipped depth (override). Defaults to `false`. */
  readonly depthClamp: aval<boolean>;
  /** Cull mode (override). Defaults to `"none"`. */
  readonly cullMode: aval<CullValue>;
  /**
   * Optional derived-mode rule for cull. When non-undefined, the
   * leaf's RO carries this rule on `RO.modeRules.cull` and it
   * overrides the static `cullMode` value at descriptor-snapshot
   * time. `<Sg CullMode={rule}>` populates this; an aval-shaped
   * `<Sg CullMode={cval}>` clears it.
   */
  readonly cullModeRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull"> | undefined;
  /** Optional derived-mode rule for depthCompare. */
  readonly depthTestRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare"> | undefined;
  /** Optional derived-mode rule for depthWrite. */
  readonly depthMaskRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite"> | undefined;
  /** Front-face winding (override). Defaults to `"ccw"`. */
  readonly frontFace: aval<FrontFaceValue>;
  /** Optional derived-mode rule for frontFace. */
  readonly frontFaceRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace"> | undefined;
  /** Fill mode (override). Defaults to `"fill"`. */
  readonly fillMode: aval<FillModeValue>;
  /** Per-pass blend constant, or `undefined` if unset. */
  readonly blendConstant: aval<BlendConstantValue> | undefined;
  /** Per-attachment color-write masks (innermost wins). */
  readonly colorMask: aval<HashMap<string, ColorMaskValue>>;
  /** Stencil mode, or `undefined` if disabled. */
  readonly stencilMode: aval<StencilModeValue> | undefined;
  /** Render-pass ordinal (innermost wins). Defaults to `RenderPass.main` (0). */
  readonly renderPass: number;

  // ---------------- Phase 2 — geometry attribute scopes ----------------

  readonly vertexAttributes: HashMap<string, BufferView>;
  readonly instanceAttributes: HashMap<string, BufferView>;
  readonly index: BufferView | undefined;
  readonly mode: aval<ModeValue>;
  /** Optional derived-mode rule for topology. */
  readonly modeRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology"> | undefined;

  // ---------------- Phase 3 — misc scopes ------------------------------

  /** When true, descendants skip pick-chain registration. */
  readonly noEvents: aval<boolean>;
  /** When true, descendants opt out of BVH ray fall-through. */
  readonly forcePixelPicking: aval<boolean>;
  /** When true, this scope is a focus target. */
  readonly canFocus: aval<boolean>;
  /** Pick recursion handle of the innermost offscreen ("portal")
   *  scope — set by `<Sg PickContext={…}>`. Leaves under it compose
   *  the portal pick-final and the resolver recurses `pickAt` into
   *  the referenced offscreen scene. */
  readonly pickSubContext: import("./picking/pickContext.js").IPickSubContext | undefined;
  /** Per-frame time clock (Phase 7). Defaults to a constant initial-load timestamp. */
  readonly time: aval<number>;

  // ---------------- Auto-instancing scope ------------------------------

  /**
   * Innermost `SgInstanced` scope, or `undefined` if none. Set by
   * `pushInstancing`. The leaf-lowering path inspects this to decide
   * whether to apply the `instanceUniforms` IR rewrite + bind the
   * per-instance attribute buffers. See `docs/auto-instancing.md`.
   */
  readonly instancing: import("./sg.js").SgInstanced | undefined;

  /**
   * Cumulative `ModelTrafo` from the scope OUTSIDE the innermost
   * `SgInstanced`. Mirrors Aardvark's `applyTrafos` pattern: the
   * parent scope's accumulated trafo becomes the leaf's `ModelTrafo`
   * uniform; trafos inside the instancing subtree get pre-merged
   * into each per-instance trafo. `pushInstancing` stashes
   * `this.model` here and resets the outer `model` to identity so
   * the in-subtree trafos accumulate cleanly.
   */
  readonly instancingParentModel: (() => aval<Trafo3d>) | undefined;

  /**
   * The `PipelineState` derived from the render-state scopes accumulated
   * so far (blend/depth/cull/fill/colour-mask/stencil/pass + the base
   * rasterizer). Computed **once per render-state scope** (and once for
   * the root), then inherited unchanged by descendants — `<Sg Trafo>`,
   * `<Sg Shader>`, geometry scopes etc. don't touch it. Leaves read it
   * directly instead of each rebuilding an identical `PipelineState`;
   * sharing the object also lets the heap path bucket sibling draws
   * together (it keys buckets by `PipelineState` content, cached per
   * object). `undefined` only before any pipeline-state context is set
   * (e.g. `TraversalState.empty` used directly in tests) — in that case
   * the leaf-lowering path derives one on the spot.
   */
  readonly pipelineState: PipelineState | undefined;

  private constructor(spec: TraversalSpec) {
    this._modelU = spec.model;
    this.modelChain = spec.modelChain;
    this.view = spec.view;
    this.proj = spec.proj;
    this.viewport = spec.viewport;
    this.shader = spec.shader;
    this.uniforms = spec.uniforms;
    this.blendMode = spec.blendMode;
    this.cursor = spec.cursor;
    this.pickThrough = spec.pickThrough;
    this.intersectable = spec.intersectable;
    this.pixelSnapRadius = spec.pixelSnapRadius;
    this.pickPriority = spec.pickPriority;
    this.pickTag = spec.pickTag;
    this.active = spec.active;
    this.handlers = spec.handlers;
    this.depthTest = spec.depthTest;
    this.depthMask = spec.depthMask;
    this.depthBias = spec.depthBias;
    this.depthClamp = spec.depthClamp;
    this.cullMode = spec.cullMode;
    this.cullModeRule = spec.cullModeRule;
    this.depthTestRule = spec.depthTestRule;
    this.depthMaskRule = spec.depthMaskRule;
    this.frontFace = spec.frontFace;
    this.frontFaceRule = spec.frontFaceRule;
    this.fillMode = spec.fillMode;
    this.blendConstant = spec.blendConstant;
    this.colorMask = spec.colorMask;
    this.stencilMode = spec.stencilMode;
    this.renderPass = spec.renderPass;
    this.vertexAttributes = spec.vertexAttributes;
    this.instanceAttributes = spec.instanceAttributes;
    this.index = spec.index;
    this.mode = spec.mode;
    this.modeRule = spec.modeRule;
    this.noEvents = spec.noEvents;
    this.forcePixelPicking = spec.forcePixelPicking;
    this.canFocus = spec.canFocus;
    this.pickSubContext = spec.pickSubContext;
    this.time = spec.time;
    this.instancing = spec.instancing;
    this.instancingParentModel = spec.instancingParentModel;
    this.pipelineState = spec.pipelineState;
  }

  /** Empty initial state — identity transforms, no shader, no uniforms, active=true. */
  static readonly empty: TraversalState = new TraversalState({
    model: AVal.constant(Trafo3d.identity),
    modelChain: [],
    view: AVal.constant(Trafo3d.identity),
    proj: AVal.constant(Trafo3d.identity),
    viewport: AVal.constant({ width: 1, height: 1 }),
    shader: undefined,
    uniforms: UniformScopeChain.empty,
    blendMode: undefined,
    cursor: undefined,
    pickThrough: false,
    intersectable: undefined,
    pixelSnapRadius: AVal.constant(0),
    pickPriority: AVal.constant(0),
    pickTag: undefined,
    active: AVal.constant(true),
    handlers: [],
    depthTest: AVal.constant<DepthCompare>("less"),
    depthMask: AVal.constant(true),
    depthBias: undefined,
    depthClamp: AVal.constant(false),
    cullMode: AVal.constant<CullValue>("none"),
    cullModeRule: undefined,
    depthTestRule: undefined,
    depthMaskRule: undefined,
    frontFace: AVal.constant<FrontFaceValue>("ccw"),
    frontFaceRule: undefined,
    fillMode: AVal.constant<FillModeValue>("fill"),
    blendConstant: undefined,
    colorMask: AVal.constant(HashMap.empty<string, ColorMaskValue>()),
    stencilMode: undefined,
    renderPass: 0,
    vertexAttributes: HashMap.empty<string, BufferView>(),
    instanceAttributes: HashMap.empty<string, BufferView>(),
    index: undefined,
    mode: AVal.constant<ModeValue>("triangle-list"),
    modeRule: undefined,
    noEvents: AVal.constant(false),
    forcePixelPicking: AVal.constant(false),
    canFocus: AVal.constant(false),
    pickSubContext: undefined,
    time: AVal.constant(0),
    instancing: undefined,
    instancingParentModel: undefined,
    pipelineState: undefined,
  });

  // ---------------------------------------------------------------------------
  // Scope-descent operations — each returns a new state.
  // ---------------------------------------------------------------------------

  /** `<Sg Trafo={t}>` scope: child point first goes through `t`, then parent.model. */
  pushTrafo(t: TrafoValue): TraversalState {
    const composed = composeTrafoValue(t);
    // PREPEND to the chain (heap GPU-composes it) AND keep the eager composite
    // (legacy/CPU). The composite is unobserved on the heap path, so a shared
    // root trafo here no longer fans out to every descendant RO.
    //
    // Order: composeModel is `child·parent`, so the eager model is
    // `leaf·…·root` (deepest leftmost). The GPU folds the chain in array order
    // (`chain[0]·chain[1]·…`), so the chain must be `[leaf, …, root]` to match —
    // i.e. each new (deeper) scope prepends its trafo.
    //
    // Constant-run folding: if both the new link and the current chain head are
    // constant (AVal.constant — immutable), pre-multiply them into ONE constant
    // link (`composed·head`, preserving the product). A deep stack of static
    // trafos then costs one constituent slot + one GPU multiply instead of N.
    // A dynamic link breaks the run, so constants on either side stay separate.
    const prev = this.modelChain;
    let modelChain: readonly aval<Trafo3d>[];
    if (composed.isConstant && prev.length > 0 && prev[0]!.isConstant) {
      const folded = AVal.constant(composed.force().mul(prev[0]!.force()));
      modelChain = [folded, ...prev.slice(1)];
    } else {
      modelChain = [composed, ...prev];
    }
    // (the chain carries the Billboard / PixelScale scope it is under)
    const anchor = (prev as AnchoredChain).anchor;
    if (anchor !== undefined) anchoredChain(modelChain as aval<Trafo3d>[], anchor);
    // Lazy composite: capture the PARENT's model union (not the state)
    // and memoize per level so repeated pulls share one aval identity.
    const parentU = this._modelU;
    let cache: aval<Trafo3d> | undefined;
    const lazyModel = (): aval<Trafo3d> => {
      if (cache === undefined) {
        const parent = typeof parentU === "function" ? parentU() : parentU;
        cache = composeModel(parent, composed);
      }
      return cache;
    };
    return this.with({
      model: lazyModel,
      modelChain,
    });
  }

  /**
   * `<Sg Billboard>` / `<Sg PixelScale={n}>` scope. The subtree is anchored
   * at the origin of the model trafo accumulated so far: that trafo becomes
   * the anchor, and `model` / `modelChain` start again at identity for the
   * trafos inside the scope. The leaves' model-dependent uniforms are then
   * derived-uniform RULES (`tryGetRule` / `tryGet`): the renderer computes
   *   ModelViewTrafo = F(View · anchor) · inner
   * and its relatives on the GPU, where F replaces the anchor's rotation
   * (`face`) and / or scale (`pixel`) as seen from the camera.
   *
   * Inside a scope that is already anchored the two only add up (a
   * `PixelScale` in a `Billboard` gives both): the anchor stays the outer
   * scope's, trafos between the two count as inside.
   */
  pushAnchor(face: boolean, pixel: aval<number> | undefined): TraversalState {
    const prev = this.anchor;
    const facing = face || (prev !== undefined && prev.kind !== "pixel");
    const px = pixel ?? prev?.pixel;
    const kind: AnchoredKind = px === undefined ? "face" : facing ? "facePixel" : "pixel";
    if (prev !== undefined) {
      return this.with({ model: this._modelU, modelChain: anchoredChain(this.modelChain.slice(), { kind, outer: prev.outer, pixel: px }) });
    }
    return this.with({
      model: IDENTITY_TRAFO,
      modelChain: anchoredChain([], { kind, outer: this.modelLazy(), pixel: px }),
    });
  }

  /** `<Sg Shader={e}>` scope: override. */
  pushShader(effect: Effect): TraversalState {
    return this.with({ shader: effect });
  }

  /**
   * `<Sg Uniform={…}>` scope: per-key merge with inner-wins. The
   * supplied `entries` are the new scope's entries — for each key,
   * the inner value replaces any outer one in the result map.
   */
  pushUniforms(entries: HashMap<string, aval<unknown>>): TraversalState {
    if (entries.count === 0) return this;
    return this.with({ uniforms: new UniformScopeChain(this.uniforms, entries) });
  }

  /** `<Sg BlendMode={m}>`: override. Clears `pipelineState` (changes a
   *  field `derivePipelineState` reads). */
  pushBlendMode(mode: BlendState): TraversalState {
    return this.with({ blendMode: mode, pipelineState: undefined });
  }

  /** `<Sg Cursor={c}>`: override. */
  pushCursor(cursor: string | aval<string>): TraversalState {
    return this.with({ cursor: asAval(cursor) });
  }

  /** `<Sg PickThrough={b}>`: override. */
  pushPickThrough(value: boolean): TraversalState {
    return this.with({ pickThrough: value });
  }

  /** `<Sg Intersectable={i}>`: override. */
  pushIntersectable(intersectable: aval<IIntersectable>): TraversalState {
    return this.with({ intersectable });
  }

  /** `<Sg PixelSnapRadius={r}>`: override. */
  pushPixelSnapRadius(radius: aval<number>): TraversalState {
    return this.with({ pixelSnapRadius: radius });
  }

  /** `<Sg PickPriority={p}>`: override. */
  pushPickPriority(value: aval<number>): TraversalState {
    return this.with({ pickPriority: value });
  }

  /** `<Sg PickTag={v}>`: override (innermost wins). */
  pushPickTag(value: unknown): TraversalState {
    return this.with({ pickTag: value });
  }

  /** `<Sg.Active value={a}>`: AND-compose across nesting. A constant side
   *  composes without a cell: under a constant `true` the child's aval is
   *  the scope's own (one Active per subtree adds no object), under a
   *  constant `false` nothing below is ever active. */
  pushActive(active: aval<boolean>): TraversalState {
    if (this.active.isConstant) {
      // AVal.force OK: constant, no dependency to lose.
      return this.active.force() ? this.with({ active }) : this;
    }
    if (active.isConstant) {
      // AVal.force OK: constant, no dependency to lose.
      return active.force() ? this : this.with({ active });
    }
    return this.with({
      active: AVal.zip(this.active, active).map((p, c) => p && c),
    });
  }

  /** `<Sg On={...}>`: append to chain. Snapshot the current model
   * trafo as the scope's local2World (model accumulated UP TO AND
   * INCLUDING this scope) — the dispatcher uses it to push each
   * handler-level into its own local frame. */
  pushHandlers(handlers: EventHandlers): TraversalState {
    const entry: LeafPickEntry = { handlers, local2World: this.modelLazy() };
    // (`concat`: a list of exactly this length — `[...xs, x]` grows one with spare room)
    return this.with({ handlers: this.handlers.concat(entry) });
  }

  /** `<Sg.Camera>` (M5): set view+proj at the same time. */
  withCamera(view: aval<Trafo3d>, proj: aval<Trafo3d>): TraversalState {
    return this.with({ view, proj });
  }

  /** `<Sg.RenderControl>` (M4): set viewport size; usually called once at root. */
  withViewport(viewport: aval<{ width: number; height: number }>): TraversalState {
    return this.with({ viewport });
  }

  // ---------------- Phase 1 — render-state pushers ---------------------
  //
  // Each clears `pipelineState` (it changes a field `derivePipelineState`
  // reads) so the leaf-lowering path re-derives one for the subtree; the
  // non-render-state pushers (`pushTrafo`, `pushShader`, …) leave it
  // intact so a whole subtree without a render-state scope shares one.

  pushDepthTest(
    mode:
      | aval<DepthCompare>
      | import("./sg.js").DepthCompareByProjection
      | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare">,
  ): TraversalState {
    const std = (mode as { depthByProjection?: DepthCompare }).depthByProjection;
    if (typeof std === "string") {
      return this.with({
        depthTest: depthTestByProjection(this.proj, std),
        depthTestRule: undefined,
        pipelineState: undefined,
      });
    }
    const isRule = typeof mode === "object" && mode !== null
                && (mode as { __derivedModeRule?: unknown }).__derivedModeRule === true;
    if (isRule) {
      const rule = mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare">;
      // Auto-fill `declared` from the parent SG-context value when
      // the user omitted it. The rule body's `declared` ambient
      // resolves to whatever the surrounding scope set for this axis.
      const wrapped = rule.declared === undefined ? { ...rule, declared: this.depthTest } : rule;
      return this.with({ depthTestRule: wrapped, pipelineState: undefined });
    }
    return this.with({
      depthTest: mode as aval<DepthCompare>,
      depthTestRule: undefined,
      pipelineState: undefined,
    });
  }
  pushDepthMask(
    write: aval<boolean> | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite">,
  ): TraversalState {
    const isRule = typeof write === "object" && write !== null
                && (write as { __derivedModeRule?: unknown }).__derivedModeRule === true;
    if (isRule) {
      const rule = write as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite">;
      const wrapped = rule.declared === undefined ? { ...rule, declared: this.depthMask } : rule;
      return this.with({ depthMaskRule: wrapped, pipelineState: undefined });
    }
    return this.with({
      depthMask: write as aval<boolean>,
      depthMaskRule: undefined,
      pipelineState: undefined,
    });
  }
  pushDepthBias(bias: aval<DepthBiasValue>): TraversalState { return this.with({ depthBias: bias, pipelineState: undefined }); }
  pushDepthClamp(clamp: aval<boolean>): TraversalState { return this.with({ depthClamp: clamp, pipelineState: undefined }); }
  pushCullMode(
    mode: aval<CullValue> | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull">,
  ): TraversalState {
    // Distinguish rule vs aval: rules carry the brand check
    // `__derivedModeRule === true`. A rule wraps an inner cullMode
    // value (its `gpu.declared`); the static aval cullMode is set
    // to that declared so PipelineState reflects the fallback /
    // bake-time value.
    const isRule = typeof mode === "object" && mode !== null
                && (mode as { __derivedModeRule?: unknown }).__derivedModeRule === true;
    if (isRule) {
      const rule = mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull">;
      // Auto-fill `declared` from the surrounding SG-context cullMode
      // when the user omitted it. The rule body's `declared` ambient
      // resolves to whatever the parent `<Sg CullMode={...}>` set.
      const wrapped = rule.declared === undefined ? { ...rule, declared: this.cullMode } : rule;
      // Static-PS path: keep cullMode pointing at the rule's
      // declared so PipelineState reflects the fallback / bake-time
      // value; the heap runtime reads rule.declared separately.
      const declaredSpec = wrapped.declared;
      const cullModeAval: aval<CullValue> = typeof declaredSpec === "string"
        ? AVal.constant<CullValue>(declaredSpec as CullValue)
        : declaredSpec as aval<CullValue>;
      return this.with({
        cullMode: cullModeAval,
        cullModeRule: wrapped,
        pipelineState: undefined,
      });
    }
    return this.with({
      cullMode: mode as aval<CullValue>,
      cullModeRule: undefined,
      pipelineState: undefined,
    });
  }
  pushFrontFace(
    mode: aval<FrontFaceValue> | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace">,
  ): TraversalState {
    const isRule = typeof mode === "object" && mode !== null
                && (mode as { __derivedModeRule?: unknown }).__derivedModeRule === true;
    if (isRule) {
      const rule = mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace">;
      const wrapped = rule.declared === undefined ? { ...rule, declared: this.frontFace } : rule;
      return this.with({ frontFaceRule: wrapped, pipelineState: undefined });
    }
    return this.with({
      frontFace: mode as aval<FrontFaceValue>,
      frontFaceRule: undefined,
      pipelineState: undefined,
    });
  }
  pushFillMode(mode: aval<FillModeValue>): TraversalState { return this.with({ fillMode: mode, pipelineState: undefined }); }
  pushBlendConstant(value: aval<BlendConstantValue>): TraversalState { return this.with({ blendConstant: value, pipelineState: undefined }); }
  pushColorMask(mask: aval<HashMap<string, ColorMaskValue>>): TraversalState { return this.with({ colorMask: mask, pipelineState: undefined }); }
  pushStencilMode(mode: aval<StencilModeValue>): TraversalState { return this.with({ stencilMode: mode, pipelineState: undefined }); }
  pushRenderPass(pass: number): TraversalState { return this.with({ renderPass: pass, pipelineState: undefined }); }

  // ---------------- Phase 2 — geometry attribute pushers ---------------

  /** `<Sg VertexAttributes={…}>`: COMPOSE per-key (inner-wins on conflict). */
  pushVertexAttributes(attrs: HashMap<string, BufferView>): TraversalState {
    let merged = this.vertexAttributes;
    for (const [k, v] of attrs) merged = merged.add(k, v);
    return this.with({ vertexAttributes: merged });
  }

  pushInstanceAttributes(attrs: HashMap<string, BufferView>): TraversalState {
    let merged = this.instanceAttributes;
    for (const [k, v] of attrs) merged = merged.add(k, v);
    return this.with({ instanceAttributes: merged });
  }

  pushIndex(index: BufferView | undefined): TraversalState { return this.with({ index }); }
  /** Clears `pipelineState` — `mode` feeds the topology in `derivePipelineState`. */
  pushMode(
    mode: aval<ModeValue> | import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology">,
  ): TraversalState {
    const isRule = typeof mode === "object" && mode !== null
                && (mode as { __derivedModeRule?: unknown }).__derivedModeRule === true;
    if (isRule) {
      const rule = mode as import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology">;
      const wrapped = rule.declared === undefined ? { ...rule, declared: this.mode } : rule;
      return this.with({ modeRule: wrapped, pipelineState: undefined });
    }
    return this.with({
      mode: mode as aval<ModeValue>,
      modeRule: undefined,
      pipelineState: undefined,
    });
  }

  // ---------------- Phase 3 — misc scope pushers -----------------------

  pushNoEvents(value: aval<boolean>): TraversalState { return this.with({ noEvents: value }); }
  pushForcePixelPicking(value: aval<boolean>): TraversalState { return this.with({ forcePixelPicking: value }); }
  pushCanFocus(value: aval<boolean>): TraversalState { return this.with({ canFocus: value }); }
  /** Push a portal pick context — see `picking/pickContext.ts`. */
  pushPickContext(value: import("./picking/pickContext.js").IPickSubContext): TraversalState { return this.with({ pickSubContext: value }); }
  /** Push an `Sg.Instanced` scope. Validation is the caller's job —
   *  `compile.ts` runs `validateInstancingSubtree` before pushing.
   *  With per-instance trafos, stashes the current `model` as
   *  `instancingParentModel` and resets `model` to identity inside the
   *  subtree (Aardvark semantics: trafos inside the subtree pre-merge
   *  into each per-instance trafo; the stashed parent becomes the
   *  leaf's `ModelTrafo` uniform). Without them nothing pre-merges, so
   *  `model` is kept and the subtree's trafos compose onto the
   *  parent's as anywhere else. */
  pushInstancing(node: import("./sg.js").SgInstanced): TraversalState {
    if (node.trafos === undefined) return this.with({ instancing: node });
    return this.with({
      instancing: node,
      instancingParentModel: this.modelLazy(),
      model: AVal.constant(Trafo3d.identity),
    });
  }
  /** `<RenderControl>` populates this with the global frame clock. */
  withTime(time: aval<number>): TraversalState { return this.with({ time }); }

  // ---------------------------------------------------------------------------
  // Internal helper — copy with patched fields.
  // ---------------------------------------------------------------------------

  private with(patch: Partial<TraversalSpec>): TraversalState {
    return new TraversalState({
      model: patch.model ?? this._modelU,
      modelChain: patch.modelChain ?? this.modelChain,
      view: patch.view ?? this.view,
      proj: patch.proj ?? this.proj,
      viewport: patch.viewport ?? this.viewport,
      shader: "shader" in patch ? patch.shader : this.shader,
      uniforms: patch.uniforms ?? this.uniforms,
      blendMode: "blendMode" in patch ? patch.blendMode : this.blendMode,
      cursor: "cursor" in patch ? patch.cursor : this.cursor,
      pickThrough: patch.pickThrough ?? this.pickThrough,
      intersectable: "intersectable" in patch ? patch.intersectable : this.intersectable,
      pixelSnapRadius: patch.pixelSnapRadius ?? this.pixelSnapRadius,
      pickPriority: patch.pickPriority ?? this.pickPriority,
      pickTag: "pickTag" in patch ? patch.pickTag : this.pickTag,
      active: patch.active ?? this.active,
      handlers: patch.handlers ?? this.handlers,
      depthTest: patch.depthTest ?? this.depthTest,
      depthMask: patch.depthMask ?? this.depthMask,
      depthBias: "depthBias" in patch ? patch.depthBias : this.depthBias,
      depthClamp: patch.depthClamp ?? this.depthClamp,
      cullMode: patch.cullMode ?? this.cullMode,
      cullModeRule: patch.cullModeRule !== undefined
        ? patch.cullModeRule
        : (Object.prototype.hasOwnProperty.call(patch, "cullModeRule") ? undefined : this.cullModeRule),
      depthTestRule: patch.depthTestRule !== undefined
        ? patch.depthTestRule
        : (Object.prototype.hasOwnProperty.call(patch, "depthTestRule") ? undefined : this.depthTestRule),
      depthMaskRule: patch.depthMaskRule !== undefined
        ? patch.depthMaskRule
        : (Object.prototype.hasOwnProperty.call(patch, "depthMaskRule") ? undefined : this.depthMaskRule),
      frontFace: patch.frontFace ?? this.frontFace,
      frontFaceRule: patch.frontFaceRule !== undefined
        ? patch.frontFaceRule
        : (Object.prototype.hasOwnProperty.call(patch, "frontFaceRule") ? undefined : this.frontFaceRule),
      fillMode: patch.fillMode ?? this.fillMode,
      blendConstant: "blendConstant" in patch ? patch.blendConstant : this.blendConstant,
      colorMask: patch.colorMask ?? this.colorMask,
      stencilMode: "stencilMode" in patch ? patch.stencilMode : this.stencilMode,
      renderPass: patch.renderPass ?? this.renderPass,
      vertexAttributes: patch.vertexAttributes ?? this.vertexAttributes,
      instanceAttributes: patch.instanceAttributes ?? this.instanceAttributes,
      index: patch.index ?? this.index,
      mode: patch.mode ?? this.mode,
      modeRule: patch.modeRule !== undefined
        ? patch.modeRule
        : (Object.prototype.hasOwnProperty.call(patch, "modeRule") ? undefined : this.modeRule),
      noEvents: patch.noEvents ?? this.noEvents,
      forcePixelPicking: patch.forcePixelPicking ?? this.forcePixelPicking,
      canFocus: patch.canFocus ?? this.canFocus,
      pickSubContext: "pickSubContext" in patch ? patch.pickSubContext : this.pickSubContext,
      time: patch.time ?? this.time,
      instancing: "instancing" in patch ? patch.instancing : this.instancing,
      instancingParentModel: "instancingParentModel" in patch ? patch.instancingParentModel : this.instancingParentModel,
      pipelineState: "pipelineState" in patch ? patch.pipelineState : this.pipelineState,
    });
  }

  /** Attach a derived `PipelineState` — inherited unchanged by
   *  descendants until the next render-state scope re-derives it. */
  withPipelineState(ps: PipelineState | undefined): TraversalState {
    return this.with({ pipelineState: ps });
  }

  // -------------------------------------------------------------------------
  // IUniformProvider — `<Sg Uniform={…}>` scope entries + auto-injected
  // derived trafos. The render backend `tryGet`s only names declared by an
  // effect's program interface, so the over-broad auto set costs nothing
  // for shaders that don't reference it. `<Sg.Uniform>` entries take
  // precedence (user-wins). Texture-valued `<Sg.Uniform>` entries also
  // appear here as raw avals, but the backend never `tryGet`s them via the
  // uniform path (textures/samplers are separate interface bindings, split
  // out into `RenderObject.textures`/`samplers` by `splitTexturesFromUniforms`).
  // -------------------------------------------------------------------------

  /**
   * The derived-uniform rule for `name`, without building anything: under a
   * `Billboard` / `PixelScale` scope the model-dependent trafos are rules
   * (shared objects, one set per kind). The heap asks here for the standard
   * trafo names instead of pulling a CPU value through `tryGet`.
   */
  tryGetRule(name: string): DerivedRule | undefined {
    const anchor = this.anchor;
    if (anchor === undefined) return undefined;
    const rule = anchoredTrafoRules(anchor.kind).get(name);
    // (a uniform scope's own entry for the name stays what the leaf gets)
    return rule !== undefined && this.uniforms.tryFind(name) === undefined ? rule : undefined;
  }

  tryGet(name: string): aval<unknown> | undefined {
    const u = this.uniforms.tryFind(name);
    if (u !== undefined) return u;
    const anchor = this.anchor;
    if (anchor !== undefined) {
      const rule = anchoredTrafoRules(anchor.kind).get(name);
      if (rule !== undefined) return rule as unknown as aval<unknown>;
      // the rules' leaves
      if (name === ANCHOR_LEAF) return anchor.outer();
      if (name === ANCHOR_INNER_LEAF) { const i = this._modelU; return typeof i === "function" ? i() : i; }
      if (name === ANCHOR_SCALE_LEAF) return anchor.pixel !== undefined ? anchorScale(this.viewport, anchor.pixel) : undefined;
    }
    if (name === "ViewLightLocation") return viewLightLocation(this.uniforms.tryFind("LightLocation"), this.view);
    return this.tryGetAutoUniform(name);
  }

  // Deliberately does NOT enumerate the `<Sg.Uniform>` scope entries: a
  // scope can hold arbitrarily many uniforms, almost none of which a
  // given shader reads, and nothing should ever "bind everything `names()`
  // returns" — the render backend pulls exactly what an effect's program
  // interface declares, via `tryGet`. So `names()` here is just the
  // (small, fixed) auto-injected set, for diagnostics. Scope uniforms
  // remain resolvable on demand through `tryGet`.
  names(): Iterable<string> {
    return AUTO_UNIFORM_NAMES;
  }

  /**
   * Resolve an auto-injected derived uniform. Composition follows
   * Aardvark's `Trafo3d` `<*>`: `a <*> b` = "apply a first, then b"
   * (forward = `b.fw · a.fw`, column-vector math; `Trafo3d.mul` matches).
   * `AVal.{zip,map}` namespace form so the adaptive-memo plugin
   * recognises the combinators — leaves sharing `view`/`proj` collapse
   * to one `viewProj`; the per-leaf `model` gets its own `modelView`,
   * but only if a shader reads it.
   */
  private tryGetAutoUniform(name: string): aval<unknown> | undefined {
    return deriveAutoUniform(name, this.model, this.view, this.proj, this.viewport);
  }
}

const _depthByProj = new WeakMap<aval<Trafo3d>, Map<DepthCompare, aval<DepthCompare>>>();
const _flipped: { readonly [K in DepthCompare]?: DepthCompare } = {
  "less": "greater", "less-equal": "greater-equal",
  "greater": "less", "greater-equal": "less-equal",
};
/**
 * Whether `proj` is a reversed-Z projection (nearer = greater depth): its
 * depth grows with view-space z (M22 >= 0; the infinite-far reversed
 * perspective has M22 = 0). The identity (no projection set) is standard.
 */
export function isReversedZ(proj: Trafo3d): boolean {
  const m = proj.forward;
  if (m.M22 === 1 && m.M23 === 0 && m.M32 === 0 && m.M33 === 1) return false;
  return m.M22 >= 0;
}
/**
 * `standard` (a test for nearer = smaller depth) under `proj`: flipped
 * while `proj` is reversed-Z. One aval per projection and test: every
 * scope under one projection shares it (and so its pipeline state).
 */
export function depthTestByProjection(proj: aval<Trafo3d>, standard: DepthCompare): aval<DepthCompare> {
  let byTest = _depthByProj.get(proj);
  if (byTest === undefined) { byTest = new Map(); _depthByProj.set(proj, byTest); }
  let t = byTest.get(standard);
  if (t === undefined) {
    const flipped = _flipped[standard] ?? standard;
    t = flipped === standard || proj.isConstant
      // AVal.force OK: isConstant
      ? AVal.constant<DepthCompare>(flipped !== standard && isReversedZ(AVal.force(proj)) ? flipped : standard)
      : AVal.map(proj, (p: Trafo3d) => (isReversedZ(p) ? flipped : standard));
    byTest.set(standard, t);
  }
  return t;
}

const HEADLIGHT: aval<V3f> = AVal.constant(new V3f(0, 0, 0));

/**
 * `ViewLightLocation`: where the light is in VIEW space, which is where the
 * default surfaces light. `light` is the scope's `LightLocation` (world
 * space), if one is set; without one the light is the camera itself (the
 * headlight default), which in view space is the origin EXACTLY — not the
 * f32 camera location pushed through the view matrix, which is off by up
 * to half a metre at geodetic coordinates. The transform runs CPU-side in
 * doubles for the same reason.
 */
export function viewLightLocation(light: aval<unknown> | undefined, view: aval<Trafo3d>): aval<V3f> {
  if (light === undefined) return HEADLIGHT;
  return AVal.zip(light as aval<{ x: number; y: number; z: number }>, view).map((l, v) => {
    const p = v.forward.transformPos(new V3d(l.x, l.y, l.z));
    return new V3f(p.x, p.y, p.z);
  });
}

/**
 * Standalone auto-uniform derivation over explicit trafo sources —
 * shared by `TraversalState` (classic per-leaf lowering) and the
 * instance-table `RowProvider` (rows retain only the slim `model`
 * aval, not the state; see docs/instance-tables.md). Extracted so the
 * two paths CANNOT drift.
 */
export function deriveAutoUniform(
  name: string,
  model: aval<Trafo3d>,
  view: aval<Trafo3d>,
  proj: aval<Trafo3d>,
  viewport: aval<{ width: number; height: number }>,
): aval<unknown> | undefined {
  {
    const compose = (a: aval<Trafo3d>, b: aval<Trafo3d>): aval<Trafo3d> =>
      AVal.zip(a, b).map((aT, bT) => aT.mul(bT));
    const inv = (t: aval<Trafo3d>): aval<Trafo3d> =>
      AVal.map(t, (x: Trafo3d) => x.inverse());
    const modelView     = (): aval<Trafo3d> => compose(model, view);
    const viewProj      = (): aval<Trafo3d> => compose(view, proj);
    const modelViewProj = (): aval<Trafo3d> => compose(model, viewProj());
    switch (name) {
      case "ModelTrafo": return model;
      case "ViewTrafo":  return view;
      case "ProjTrafo":  return proj;
      case "ModelViewTrafo":     return modelView();
      case "ViewProjTrafo":      return viewProj();
      case "ModelViewProjTrafo": return modelViewProj();
      case "ModelTrafoInv":         return inv(model);
      case "ViewTrafoInv":          return inv(view);
      case "ProjTrafoInv":          return inv(proj);
      case "ModelViewTrafoInv":     return inv(modelView());
      case "ViewProjTrafoInv":      return inv(viewProj());
      case "ModelViewProjTrafoInv": return inv(modelViewProj());
      // NormalMatrix = ModelTrafo.Backward.Transposed (inverse-transpose;
      // non-uniform-scale-correct normals). Full M44; shaders pad V3f
      // normals to V4f(n, 0) so the translation column is ignored.
      case "NormalMatrix":
        return AVal.map(model, (t: Trafo3d) => {
          const iT = t.backward.transpose();
          return Trafo3d.fromMatrices(iT, iT.transpose());
        });
      // CameraLocation = ViewTrafoInv · origin (view.backward's
      // translation). LightLocation defaults to it (headlight).
      case "CameraLocation":
      case "LightLocation":
        return AVal.map(view, (v: Trafo3d) => {
          const o = v.backward.transformPos(V3d.zero);
          return new V3f(o.x, o.y, o.z);
        });
      // The render target's size in pixels as a V2i (Aardvark's type):
      // the uniform packers read `.x`/`.y`, so the raw `{width, height}`
      // the render control supplies packed as NaN.
      case "ViewportSize":
        return AVal.map(viewport, (v: { width: number; height: number }) => new V2i(v.width, v.height));
      default: return undefined;
    }
  }
}

interface TraversalSpec {
  modelChain: readonly aval<Trafo3d>[];
  instancing: import("./sg.js").SgInstanced | undefined;
  instancingParentModel: (() => aval<Trafo3d>) | undefined;
  pipelineState: PipelineState | undefined;
  model: aval<Trafo3d> | (() => aval<Trafo3d>);
  view: aval<Trafo3d>;
  proj: aval<Trafo3d>;
  viewport: aval<{ width: number; height: number }>;
  shader: Effect | undefined;
  uniforms: UniformScopeChain;
  blendMode: BlendState | undefined;
  cursor: aval<string> | undefined;
  pickThrough: boolean;
  intersectable: aval<IIntersectable> | undefined;
  pixelSnapRadius: aval<number>;
  pickPriority: aval<number>;
  pickTag: unknown;
  active: aval<boolean>;
  handlers: ReadonlyArray<LeafPickEntry>;
  depthTest: aval<DepthCompare>;
  depthMask: aval<boolean>;
  depthBias: aval<DepthBiasValue> | undefined;
  depthClamp: aval<boolean>;
  cullMode: aval<CullValue>;
  cullModeRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"cull"> | undefined;
  depthTestRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthCompare"> | undefined;
  depthMaskRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"depthWrite"> | undefined;
  frontFace: aval<FrontFaceValue>;
  frontFaceRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"frontFace"> | undefined;
  fillMode: aval<FillModeValue>;
  blendConstant: aval<BlendConstantValue> | undefined;
  colorMask: aval<HashMap<string, ColorMaskValue>>;
  stencilMode: aval<StencilModeValue> | undefined;
  renderPass: number;
  vertexAttributes: HashMap<string, BufferView>;
  instanceAttributes: HashMap<string, BufferView>;
  index: BufferView | undefined;
  mode: aval<ModeValue>;
  modeRule: import("@aardworx/wombat.rendering/runtime").DerivedModeRule<"topology"> | undefined;
  noEvents: aval<boolean>;
  forcePixelPicking: aval<boolean>;
  canFocus: aval<boolean>;
  pickSubContext: import("./picking/pickContext.js").IPickSubContext | undefined;
  time: aval<number>;
}
