// compileScene — turn a `SgNode` tree into an `alist<Command>` that
// `wombat.rendering`'s `Runtime.compile` consumes. Walks the tree
// under a `TraversalState`, producing a `RenderTree` in which:
//
//   - every `SgLeaf` becomes a `RenderTree.leaf` carrying a
//     `RenderObject` built from the leaf + accumulated state;
//   - `SgGroup` / `SgUnorderedGroup` / `SgAdaptiveGroup` map onto
//     `RenderTree.orderedFromList` / `unorderedFromSet` / `adaptive`
//     so structural changes in the SG flow through as deltas;
//   - attribute-scope nodes (`Trafo`, `Shader`, `Uniform`, ...) push
//     their attribute onto the state and recurse into the child.
//
// The returned `alist<Command>` has a single `Render` command. M9+
// will add multi-output scenes (post-processing chains) that emit
// more than one command from a single SG by introducing
// `<Sg.RenderTo>`-style attribute scopes.
//
// **Trafo / matrix-order convention reminder.** All Trafo
// composition uses `Trafo3d.mul`, which is `a.mul(b)` =
// "apply a, then b" (i.e. `(a.mul(b)).forward = b.forward ·
// a.forward`). M44d.mul, in contrast, is plain matrix-on-vector
// math (`a · b · v` applies b first, a last). Don't mix the two
// conventions in this file or you'll trip yourself up.
//
// AVal.force policy (this file): `force` is permitted ONLY at sites
// that are either (a) provably structural one-shots run at
// compile-scene time, or (b) `isConstant`-guarded reads of avals
// known to never tick. Every surviving call site carries an
// `AVal.force OK:` (or `Why force here:`) comment naming the
// category. Anything else MUST go through reactive plumbing
// (AVal.custom / map / bind / RenderTree.adaptive). The
// `tests/scene-no-force.test.ts` audit allowlists each line by
// substring — adding a new force requires both an explanatory
// comment and an allowlist entry.

import { enqueueIdle, idleRegistration } from "./idleRegistration.js";
import {
  AList, ASet, AVal, AdaptiveObject,
  HashMap,
  AbstractReader, IndexListDelta, ElementSet, ElementRemove,
  Cache, HashSetDelta, SetOperation,
  type alist, type aset, type aval,
  AdaptiveToken, type Index, type IOpReader,
} from "@aardworx/wombat.adaptive";
import { M44f, Trafo3d, V3d, V3f } from "@aardworx/wombat.base";
import { RenderTree, UniformProvider, AttributeProvider } from "@aardworx/wombat.rendering/core";
import type { RenderRow, RenderRowSet } from "@aardworx/wombat.rendering/core";
import { materializeRow } from "@aardworx/wombat.rendering/core";
import { isDerivedRule } from "@aardworx/wombat.rendering/runtime";
import * as RenderingRuntime from "@aardworx/wombat.rendering/runtime";
import type {
  BlendState, BufferView,
  Command, PassesCommand, RenderCommand, ClearValues, DepthBiasState, DepthState, DrawCall,
  IAttributeProvider, IBuffer, IFramebuffer, ISampler, ITexture, IUniformProvider,
  PipelineState, PlainRasterizerState, RasterizerState, RenderObject,
  StencilState, Topology,
} from "@aardworx/wombat.rendering/core";
import type { Effect } from "@aardworx/wombat.shader";

import type {
  ColorMaskValue,
  ModeValue,
  SgLeaf, SgNode, TrafoValue,
} from "./sg.js";
import { materializeRowSg, isAutoIntersectable } from "./sg.js";
import { LiveSet, LoweringScope, NOOP_DISPOSE, collect, own, probeDelay } from "./lifetime.js";
import { TraversalState, UniformScopeChain, composeTrafoValue } from "./traversalState.js";
import { applyInstancing, validateInstancingSubtree } from "./instancing.js";
import { isITexture, resolveTextureAval } from "./textureResolver.js";
import { ISampler as ISamplerImpl } from "@aardworx/wombat.rendering/core";
import { composePickChainWithChoiceCached } from "./picking/pickChain.js";
import type { PickRegistry } from "./picking/registry.js";
import {
  recordRowBail, recordRowLowered, sgSourceOf, stageNode, warnUnresolvedUniforms, leafDebugName,
  type StagedNode,
} from "./template.js";
import { getPlan, RowProvider, type TemplatePlan } from "./templatePlan.js";

// ---------------------------------------------------------------------------
// Options + entry point
// ---------------------------------------------------------------------------

export interface CompileSceneOptions {
  /**
   * The compiled scene's lifetime. When given, everything the lowering
   * acquired (pick ids, `Sg.delay` scopes, at any depth) is released when
   * it ends. Without it those live as long as the process, as before.
   */
  readonly lifetime?: { onDispose(fn: () => void): void };
  /** Initial state — mostly for tests. Defaults to `TraversalState.empty`. */
  readonly initialState?: TraversalState;
  /**
   * Default effect used when no enclosing `<Sg Shader=...>` scope
   * has been entered. If both this and the scope shader are absent,
   * leaves are silently dropped (no draw possible without an
   * effect). M9 ships a default lit effect to plug in here.
   */
  readonly defaultEffect?: Effect;
  /** Optional clear pass before the render. */
  readonly clear?: ClearValues;
  /** Default rasterizer state. */
  /** Default rasterizer state (plain values). Wraps to avals at compile time. */
  readonly rasterizer?: PlainRasterizerState;
  /** Whether to inject `ModelTrafo` / `ViewTrafo` / `ProjTrafo` / `ViewProjTrafo` uniforms. Default `true`. */
  readonly autoUniforms?: boolean;
  /**
   * If present, every leaf is wrapped with the pick chain (see
   * `picking/pickChain.ts`) and registered with `picking.registry`.
   * Absent ⇒ zero pick overhead, identical output to before.
   */
  readonly picking?: PickingOptions;
  /**
   * Optional per-leaf filter by render-pass ordinal (`state.renderPass`,
   * set by `Sg.pass` / `Sg.transparent` / `Sg.opaque`). When it returns
   * false the leaf is dropped (`RenderTree.empty`). Used by the OIT
   * `transparencyTask` to lower the same scene into separate opaque and
   * transparent sub-trees. Absent ⇒ all leaves kept (unchanged).
   */
  readonly passFilter?: (renderPass: number) => boolean;
  /**
   * Optional transform applied to each kept leaf's final effect (after
   * any pick-chain composition). Used by the OIT path to append the
   * weighted-blend / A-buffer fragment writer onto transparent leaves
   * (mirrors aardvark's `composeSurface`). Absent ⇒ effect unchanged.
   */
  readonly composeEffect?: (effect: Effect) => Effect;
  /**
   * Optional transform applied to each kept leaf's derived
   * `PipelineState`. The OIT path uses this to force depth-write-off +
   * the accum/reveal blend modes on the transparent (WBOIT) pass without
   * the scene objects having to declare them. Absent ⇒ unchanged.
   */
  readonly pipelineOverride?: (ps: PipelineState, renderPass: number) => PipelineState;
  /**
   * Optional storage buffers merged into every kept leaf's
   * `storageBuffers` (leaf entries win on key conflict). The A-buffer
   * OIT path uses this to bind its node-pool / head / counter buffers
   * onto the transparent build pass without the scene declaring them.
   */
  readonly injectStorage?: HashMap<string, aval<IBuffer>>;
  /**
   * Optional uniforms merged into every kept leaf's uniform set (leaf
   * entries win on key conflict). The A-buffer path uses this to bind
   * the framebuffer width onto the transparent build pass.
   */
  readonly injectUniforms?: HashMap<string, aval<unknown>>;
}

export interface PickingOptions {
  readonly registry: PickRegistry;
  /**
   * Predicate over geometry semantics, called per leaf. When omitted
   * we fall back to a per-leaf set built from the leaf's vertex- /
   * instance-attribute keys (see `defaultGeomHas`).
   */
  readonly geomHas?: (semantic: string) => boolean;
  /**
   * Optional cache key for `geomHas`. When supplied alongside
   * `geomHas`, `composePickChainWithChoice` results are memoised
   * across leaves sharing the same `(userEffect, geomKey)`. Required
   * if you want caching on the user-supplied predicate path —
   * otherwise the call falls back to a sentinel key, defeating the
   * cache when the predicate semantically varies across leaves.
   */
  readonly geomKey?: string;
  /**
   * Notification hook called once per `registry.acquire()` performed
   * during `lower` (i.e. once per leaf with `pickPath !== "none"`).
   * Releases don't depend on it: every acquired pickId is owned by
   * the enclosing lowering (see `lifetime.ts`) and released when that
   * lowering leaves the render tree.
   */
  readonly onAcquire?: (pickId: number) => void;
}

/**
 * Compile a scene-graph tree into the `alist<Command>` that
 * `Runtime.compile` consumes. Returns one `Passes` command, which gives one
 * `Render` command per render pass in use, in pass order (and optionally
 * one `Clear` ahead of it). The framebuffer is no longer
 * part of the Command — it's supplied at `task.run(framebuffer, token)`.
 */
export function compileScene(
  sg: SgNode,
  opts: CompileSceneOptions = {},
): alist<Command> {
  const base = opts.initialState ?? TraversalState.empty;
  // Derive the root `PipelineState` once and stash it on the state.
  // Descendants inherit it unchanged until a render-state scope clears
  // it (then the leaf path re-derives for that subtree). For a scene
  // with no render-state scopes — the common case, and the heap-demo —
  // every leaf shares this one object, so the heap path's bucket-key
  // cache computes the pipeline-state content key just once instead of
  // once per leaf, and `derivePipelineState` runs once instead of N×.
  const initial = base.withPipelineState(derivePipelineState(base, opts));
  // Passes are found while lowering, not by a pre-walk: see `PassSplit`.
  const { value: passes, dispose } = collect(opts.picking?.registry, () =>
    new PassSplit(sg, initial, opts).build());
  opts.lifetime?.onDispose(dispose);
  // ONE `Render` COMMAND PER PASS, in pass order, inside one `Passes`
  // command. Inside a Render command the renderer draws a SET of objects:
  // it promises no order between them (its batched objects are drawn before
  // the others, whatever their place in the tree), so an order that matters
  // — one pass after another — is an order of commands. With all passes in
  // one command an overlay pass of batched lines was drawn BEFORE the base
  // pass's fullscreen composite.
  if (opts.clear === undefined) return AList.ofArray<Command>([passes]);
  return AList.ofArray<Command>([{ kind: "Clear", values: opts.clear }, passes]);
}

/** Does a staged template's key contain a `Pass` scope? Kinds are
 *  encoded verbatim as `Kind(` parts joined by NUL. */
function rowKeyHasPass(key: string): boolean {
  return key.startsWith("Pass(") || key.includes("\u0000Pass(");
}

/** Lowering options as `lower` sees them: the public options plus the
 *  pass sink of the base lowering (see `PassSplit`). */
interface LowerOptions extends CompileSceneOptions {
  readonly passSink?: PassSplit;
}

/**
 * Render passes (`Sg.pass`, `Sg.transparent`, …) — REACTIVE, no pre-walk.
 *
 * Lower passes draw before higher ones; within a pass, scene-graph
 * order. The tree is lowered once per pass in use, each time through
 * the ordinary reactive `lower` with a leaf filter for that pass, and
 * the per-pass trees sit in a list ordered by pass. Everything inside a
 * pass keeps its reactivity (adaptive groups, streamed leaves, `Active`).
 *
 * Which passes are in use is found while lowering instead of by an eager
 * walk of the whole scene (that walk forced every adaptive container of
 * a large scene a second time — half its load). The lowering of the
 * BASE pass (the initial state's, `RenderPass.main` by default), which
 * always exists, reports every `Pass` scope it lowers; a pass gets its
 * own lowering while some lowered `Pass` scope names it and loses it
 * when the last one leaves the render tree (removed, swapped out). So a
 * pass that first appears at runtime — inside an adaptive subtree, or
 * because the model changed a subtree's pass — is drawn, in order.
 *
 * Which passes exist is no adaptive value of its own: it follows from the
 * base lowering's evaluation. The scene compiles to ONE `Passes` command.
 * The render task brings the base pass's scene up to date first (that is
 * the evaluation that lowers adaptive subtrees and so reports their
 * `Pass` scopes), then asks `passes()`: there the lowerings are brought
 * in line with the reports (a new pass lowered, one nobody names any more
 * released) and the `Render` commands come back in pass order. So a pass
 * first met in a frame is drawn in that frame, in order, and nothing is
 * marked or deferred. `Pass` scopes reachable from the root through
 * CONSTANT structure only are known at compile time.
 */
class PassSplit {
  private readonly _base: number;
  /** Lowered `Pass` scopes per pass (base lowering only). */
  private readonly _counts = new Map<number, number>();
  /** Passes with a lowering: their command (one object for the lowering's
   *  life: the task keeps its scene by it) and its release. */
  private readonly _lowered = new Map<number, { cmd: RenderCommand; dispose: () => void }>();
  /** Passes a scope declared linear (`Sg.linearPass`) before they were lowered. */
  private readonly _linear = new Set<number>();
  /** The commands in pass order, as last given; undefined: to be listed again. */
  private _ordered: readonly RenderCommand[] | undefined = undefined;
  private _disposed = false;

  constructor(
    private readonly _sg: SgNode,
    private readonly _state: TraversalState,
    private readonly _opts: CompileSceneOptions,
  ) {
    this._base = _state.renderPass;
  }

  /** Lowers the base pass and the passes known at compile time; returns
   *  their `Passes` command. Runs inside compileScene's root `collect`. */
  build(): PassesCommand {
    const user = this._opts.passFilter;
    const passes = new Set<number>();
    seedConstantPasses(this._sg, passes, this._linear);
    // Constant structure never changes: these stay for the scene's life.
    for (const p of passes) if (this._wanted(p)) this._counts.set(p, (this._counts.get(p) ?? 0) + 1);
    const base = this._base;
    const baseTree = lower(this._sg, this._state, {
      ...this._opts,
      passFilter: user === undefined ? (rp) => rp === base : (rp) => rp === base && user(rp),
      passSink: this,
    } as LowerOptions);
    // Released first (releases run in reverse): later reports are moot.
    own(() => this._dispose());
    const baseCmd: RenderCommand = { kind: "Render", tree: baseTree };
    this._lowered.set(base, { cmd: baseCmd, dispose: NOOP_DISPOSE });
    return { kind: "Passes", base: baseCmd, passes: () => this._passes() };
  }

  /** A lowered `Pass` scope of the base lowering; held until the
   *  enclosing owner releases it. */
  report(pass: number, linear: boolean): void {
    if (!this._wanted(pass)) return;
    if (linear) this._linear.add(pass);
    const n = (this._counts.get(pass) ?? 0) + 1;
    this._counts.set(pass, n);
    if (n === 1) this._ordered = undefined;
    own(() => {
      const left = this._counts.get(pass)! - 1;
      this._counts.set(pass, left);
      if (left === 0) this._ordered = undefined;
    });
  }

  /** The base pass is always lowered; a pass the user filter rejects
   *  would lower to nothing. */
  private _wanted(pass: number): boolean {
    if (pass === this._base) return false;
    const user = this._opts.passFilter;
    return user === undefined || user(pass);
  }

  private _lowerPass(pass: number): { cmd: RenderCommand; dispose: () => void } {
    const user = this._opts.passFilter;
    const passFilter = user === undefined ? (rp: number) => rp === pass : (rp: number) => rp === pass && user(rp);
    const { value: tree, dispose } = collect(this._opts.picking?.registry, () =>
      lower(this._sg, this._state, { ...this._opts, passFilter }));
    return { cmd: this._linear.has(pass) ? { kind: "Render", tree, linear: true } : { kind: "Render", tree }, dispose };
  }

  /** The `Render` commands in pass order, the lowerings brought in line
   *  with the reports first. The task asks right after the base pass's
   *  scene is up to date, so the reports of this frame are in. */
  private _passes(): readonly RenderCommand[] {
    if (this._ordered !== undefined) return this._ordered;
    if (this._disposed) return (this._ordered = []);
    for (const [p, e] of [...this._lowered]) {
      if (p === this._base || (this._counts.get(p) ?? 0) > 0) continue;
      this._lowered.delete(p);
      e.dispose();
    }
    for (const [p, n] of [...this._counts]) {
      if (n <= 0) { this._counts.delete(p); continue; }
      if (!this._lowered.has(p)) this._lowered.set(p, this._lowerPass(p));
    }
    const ordinals = [...this._lowered.keys()].sort((a, b) => a - b);
    return (this._ordered = ordinals.map((p) => this._lowered.get(p)!.cmd));
  }

  private _dispose(): void {
    this._disposed = true;
    this._ordered = undefined;
    for (const [p, e] of this._lowered) if (p !== this._base) e.dispose();
    this._lowered.clear();
  }
}

const _passRoots = new WeakMap<RenderTree, RenderTree>();

/** TEST-ONLY: the `Render` commands of a compiled scene as the task draws
 *  them now: a `Passes` command's, in pass order. (The task evaluates the
 *  base pass first; a test of a pass that appears at runtime does too.) */
export function __renderCommands(cmds: Iterable<Command>): RenderCommand[] {
  const out: RenderCommand[] = [];
  for (const c of cmds) {
    if (c.kind === "Render") out.push(c);
    else if (c.kind === "Passes") out.push(...c.passes());
  }
  return out;
}

/** TEST-ONLY: the base pass's lowering inside a compiled scene's
 *  pass-ordered root (the root itself for any other tree). */
export function __basePassTree(tree: RenderTree): RenderTree {
  return _passRoots.get(tree) ?? tree;
}

/**
 * The passes named by `Pass` scopes reachable from `node` through
 * constant structure only: scopes, groups whose children are constant,
 * adaptive groups whose value is. Adaptive containers and `Sg.delay`
 * creators are not entered — their passes are reported while lowering.
 */
function seedConstantPasses(node: SgNode, out: Set<number>, linear: Set<number>): void {
  switch (node.kind) {
    case "Empty": case "Leaf": case "Delay": return;
    case "Pass":
      out.add(node.pass);
      if (node.linear === true) linear.add(node.pass);
      seedConstantPasses(node.child, out, linear);
      return;
    case "Group": case "UnorderedGroup":
      if (!node.children.isConstant) return;
      // AVal.force OK: isConstant guard — a constant collection's content.
      for (const c of node.children.content.force()) seedConstantPasses(c, out, linear);
      return;
    case "AdaptiveGroup":
      if (!node.child.isConstant) return;
      // AVal.force OK: isConstant guard — a constant value.
      seedConstantPasses(node.child.force(), out, linear);
      return;
    case "Row":
      // The staged key records every node kind on the spine.
      if (rowKeyHasPass(node.staged.template.key)) seedConstantPasses(materializeRowSg(node), out, linear);
      return;
    default: {
      // every remaining node kind is a single-child scope
      const child = (node as { child?: SgNode }).child;
      if (child !== undefined) seedConstantPasses(child, out, linear);
    }
  }
}

function lower(
  node: SgNode,
  state: TraversalState,
  opts: CompileSceneOptions,
): RenderTree {
  switch (node.kind) {
    case "Empty":
      return RenderTree.empty;

    case "Leaf":
      return lowerLeaf(node, state, opts);

    case "Row":
      // A row outside its fast path (ordered context, adaptive slot,
      // …) is just its lazily-materialized subtree.
      return lower(materializeRowSg(node), state, opts);

    case "Group": {
      // alist<SgNode> → alist<RenderTree>; outer is OrderedFromList.
      // Each child's lowering owns what it acquired: released when the
      // child is removed or replaced, or when this group is released.
      // Re-validates the new subtree inside an `Sg.Instanced` scope.
      const live = new LiveSet();
      own(() => live.releaseAll());
      return RenderTree.orderedFromList(mapOwned(node.children, live, (child) => lowerWithCleanup(child, state, opts)));
    }

    case "UnorderedGroup": {
      // aset<SgNode> → aset<RenderTree>; outer is UnorderedFromSet.
      // `mapUse` (rather than `map`) ties the lowering's acquired
      // pickIds to the source entry's lifetime: when a child is
      // removed from the underlying aset, the cleanup callback
      // releases every `pickId` registered while lowering that
      // child. Without this, every `cset.remove` leaked pickIds in
      // `PickRegistry` (and a corresponding `_pickObjects` slot for
      // BVH-path scopes).
      // Fused single reader layer (instance-tables 4b): the mapping
      // produces the RenderTree directly and cleanup rides a side
      // WeakMap — the old `.map(wc => wc.tree)` added a SECOND
      // refcounting reader (per-element CountingHashSet state) for
      // nothing. Trees are identity-unique per lowering EXCEPT the
      // shared `RenderTree.empty` constant, which never has cleanup
      // (a child collapsing to empty acquired no pickIds).
      // Row store (instance-tables M2 proper): children that lower to
      // heap-asserted rows against ONE shared plan become THIN
      // `RenderRow`s in a `RenderRowSet` the hybrid renderer consumes
      // directly; everything else stays a classic subtree. Entries
      // carry their dispose so removals release pickIds either way.
      const primary: RowAnchor = {
        plan: undefined,
        set: undefined as unknown as RenderRowSet,
        fast: undefined,
        dc0: undefined,
      };
      const anchors: RowAnchors = { primary, byPlan: new Map() };
      // Releasing this group releases the children it still holds (a
      // constant set never removes, and a dropped reader never says so).
      const live = new LiveSet();
      own(() => live.releaseAll());
      const lowerChild = (child: SgNode): GroupEntry => {
        const { value, dispose } = collect(opts.picking?.registry, () =>
          _rowLowering && needsSplit(child)
            ? splitChild(child, state, opts, anchors)
            : lowerGroupEntry(child, state, opts, anchors));
        const e: GroupEntry = { ...value, dispose: both(value.dispose, dispose) };
        live.add(e.dispose);
        return e;
      };
      const releaseChild = (e: GroupEntry): void => { live.release(e.dispose); };
      // A changeable set of children is read ONCE: a router lowers each
      // child as it arrives and hands the result straight to the set it
      // belongs in (a plan's rows, the classic subtrees). The chain of
      // set operators below did the same in stages, each stage holding
      // the whole set again (its content and an entry per child).
      if (_fusedGroups && !node.children.isConstant) {
        const router = new GroupRouter(node.children, lowerChild, releaseChild, primary);
        anchors.rowsOf = (a) => router.rows(a);
        primary.set = { template: undefined, rows: router.rows(primary) };
        return RenderTree.unordered(
          RenderTree.rows(primary.set),
          RenderTree.unorderedFromSet(router.trees()));
      }
      const direct: aset<GroupEntry> = ASet.mapUse(lowerChild, releaseChild, node.children);
      // A split child's leaves join the group's own entries (only split
      // children pay for the flattening).
      const entries: aset<GroupEntry> = ASet.union(
        direct.filter((e) => e.sub === undefined),
        direct.choose((e) => e.sub).collect((sub) => sub));
      anchors.rowsOf = (a) => entries.choose((e) => rowOf(e, a));
      primary.set = { template: undefined, rows: entries.choose((e) => rowOf(e, primary)) };
      const classicTrees = entries.choose((e) => e.tree);
      // further plans' sets, each once
      const moreSets = entries.choose((e) => planTreeOf(e, primary));
      return RenderTree.unordered(
        RenderTree.rows(primary.set),
        RenderTree.unorderedFromSet(ASet.union(classicTrees, moreSets)));
    }

    case "AdaptiveGroup":
      // single-slot subtree swap: aval<SgNode> → aval<RenderTree>. A swap
      // releases the previous lowering (after the new one is built).
      return RenderTree.adaptive(swapOwned(node.child, (child) => lowerWithCleanup(child, state, opts)));

    case "Trafo":
      return lower(node.child, state.pushTrafo(node.value), opts);

    case "Shader":
      return lower(node.child, state.pushShader(node.effect), opts);

    case "Uniform": {
      const entries =
        node.bag.kind === "Static"
          ? AVal.constant(node.bag.entries)
          : node.bag.entries.content;
      // Static path: known map at compile time → push once.
      // Dynamic path: amap.content gives us aval<HashMap>; lift.
      if (node.bag.kind === "Static") {
        return lower(node.child, state.pushUniforms(node.bag.entries), opts);
      }
      // Dynamic uniform set — re-evaluate the whole child each time
      // the uniform-key set changes. Per-key avals already update
      // independently inside the leaf.
      return RenderTree.adaptive(swapOwned(entries, (map) => {
        const { value, dispose } = collect(opts.picking?.registry, () => lower(node.child, state.pushUniforms(map), opts));
        return { tree: value, dispose };
      }));
    }

    case "BlendMode":
      return lower(node.child, state.pushBlendMode(node.mode), opts);

    case "Cursor":
      return lower(node.child, state.pushCursor(node.cursor), opts);

    case "PickThrough":
      return lower(node.child, state.pushPickThrough(node.value), opts);

    case "Intersectable":
      return lower(node.child, state.pushIntersectable(node.intersectable), opts);

    case "PixelSnapRadius":
      return lower(node.child, state.pushPixelSnapRadius(node.radius), opts);

    case "PickPriority":
      return lower(node.child, state.pushPickPriority(node.value), opts);
    case "Anchor":
      return lower(node.child, state.pushAnchor(node.face, node.pixel), opts);

    case "PickTag":
      return lower(node.child, state.pushPickTag(node.value), opts);

    case "On":
      return lower(node.child, state.pushHandlers(node.handlers), opts);

    case "Active": {
      // An on/off subtree. Constant: decided now (pushActive; a constant
      // false scope drops its leaves in lowerLeaf). Reactive: the subtree
      // is lowered the first time it is active and kept from then on:
      // its leaves carry the scope's aval, so the renderer skips their
      // draws and picking ignores them while it is false (one flag per
      // draw, no re-registration). Until then nothing below is built or
      // read, so a subtree valid only while active (a branch reading
      // what its guard checked) is never evaluated before it is shown.
      // Eager (valid while off): lowered now, its draws registered
      // inactive, so the first show is a flag flip too. Guarded: lowered
      // when the renderer first reads it, under its guard (a raise while
      // off leaves it until shown, read again then).
      const inner = state.pushActive(node.active);
      if (inner.active.isConstant) return lower(node.child, inner, opts);
      // Eager, in idle time (`idleRegistration`): released after the load in
      // the order lowered, a few ms at a time; its first show before that
      // builds it at once. Lowered once, by whichever comes first.
      if ((node.eager === true || node.eager === "guarded") && node.idle !== false && idleRegistration.enabled) {
        let tree: RenderTree | undefined;
        let dispose: (() => void) | undefined;
        own(() => { const d = dispose; dispose = undefined; tree = undefined; d?.(); ticket.cancelled = true; });
        const active = inner.active;
        const built = AVal.custom((tok): RenderTree => {
          if (tree !== undefined) return tree;
          // (`active` first: once shown, the ticket is no dependency)
          if (!active.getValue(tok) && !ticket.ready.getValue(tok)) return RenderTree.empty;
          const c = lowerWithCleanup(node.child, inner, opts);
          tree = c.tree;
          dispose = c.dispose;
          return tree;
        });
        const ticket = enqueueIdle();
        ticket.target = built;
        const guarded = (RenderTree as { guarded?: (a: aval<boolean>, t: RenderTree) => RenderTree }).guarded;
        return node.eager === "guarded" && guarded !== undefined
          ? guarded(active, RenderTree.adaptive(built))
          : RenderTree.adaptive(built);
      }
      if (node.eager === true) return lower(node.child, inner, opts);
      // (a renderer without the guard, before wombat.rendering 0.25.6:
      // lowered on first show as without `eager`)
      const guarded = (RenderTree as { guarded?: (a: aval<boolean>, t: RenderTree) => RenderTree }).guarded;
      if (node.eager === "guarded" && guarded !== undefined) {
        let current: (() => void) | undefined;
        own(() => { const c = current; current = undefined; c?.(); });
        const lowered = AVal.custom((): RenderTree => {
          const c = lowerWithCleanup(node.child, inner, opts);
          current = c.dispose;
          return c.tree;
        });
        return guarded(inner.active, RenderTree.adaptive(lowered));
      }
      return RenderTree.adaptive(swapOwned(shownOnce(inner.active), (shown) =>
        shown ? lowerWithCleanup(node.child, inner, opts) : { tree: RenderTree.empty, dispose: NOOP_DISPOSE }));
    }

    case "View":
      return lower(node.child, state.withCamera(node.view, state.proj), opts);

    case "Proj":
      return lower(node.child, state.withCamera(state.view, node.proj), opts);

    case "Delay": {
      // Run the creator with the accumulated state. The returned
      // sub-tree is lowered with the SAME state — Delay isn't a
      // scope that pushes anything; it just builds the child from
      // what it sees. Its scope belongs to the enclosing owner: it
      // ends when this lowering leaves the render tree.
      const scope = new LoweringScope();
      own(() => scope.dispose());
      return lower(node.create(state, scope), state, opts);
    }

    case "DepthTest":   return lower(node.child, state.pushDepthTest(node.mode), opts);
    case "DepthMask":   return lower(node.child, state.pushDepthMask(node.write), opts);
    case "DepthBias":   return lower(node.child, state.pushDepthBias(node.bias), opts);
    case "DepthClamp":  return lower(node.child, state.pushDepthClamp(node.clamp), opts);
    case "CullMode":    return lower(node.child, state.pushCullMode(node.mode), opts);
    case "FrontFace":   return lower(node.child, state.pushFrontFace(node.mode), opts);
    case "FillMode":    return lower(node.child, state.pushFillMode(node.mode), opts);
    case "BlendConstant": return lower(node.child, state.pushBlendConstant(node.value), opts);
    case "ColorMask":   return lower(node.child, state.pushColorMask(node.mask), opts);
    case "StencilMode": return lower(node.child, state.pushStencilMode(node.mode), opts);
    case "Pass": {
      // The base pass's lowering reports the pass (see `PassSplit`); the
      // leaves below are kept or dropped by the lowering's pass filter.
      (opts as LowerOptions).passSink?.report(node.pass, node.linear === true);
      return lower(node.child, state.pushRenderPass(node.pass), opts);
    }
    case "VertexAttributes":
      return lower(node.child, state.pushVertexAttributes(node.attributes), opts);
    case "InstanceAttributes":
      return lower(node.child, state.pushInstanceAttributes(node.attributes), opts);
    case "Index":
      return lower(node.child, state.pushIndex(node.index), opts);
    case "Mode":
      return lower(node.child, state.pushMode(node.mode), opts);

    case "NoEvents":
      return lower(node.child, state.pushNoEvents(node.value), opts);
    case "ForcePixelPicking":
      return lower(node.child, state.pushForcePixelPicking(node.value), opts);
    case "CanFocus":
      return lower(node.child, state.pushCanFocus(node.value), opts);
    case "PickContext":
      return lower(node.child, state.pushPickContext(node.value), opts);
    case "Instanced":
      // Validate the subtree once at scene-compile (no nested
      // SgInstanced, no leaves with `instanceCount > 1`, no indirect
      // draws), then push the scope. `lowerLeaf` consults the
      // accumulated `state.instancing` and applies the rewrite.
      validateInstancingSubtree(node.child);
      if (state.anchor !== undefined) {
        // The instancing rewrite composes the instances' trafos with the
        // scope's model on the CPU; under an anchored scope that model
        // depends on the camera.
        throw new Error(
          "Sg.Instanced inside a Billboard / PixelScale scope is not supported. " +
          "Put plain leaves under the scope (they batch by themselves), or the scope inside each instance's subtree.",
        );
      }
      return lower(node.child, state.pushInstancing(node), opts);
  }
}

/**
 * `lower` wrapper that re-validates the subtree if we're inside an
 * `Sg.Instanced` scope. Called from the adaptive-boundary cases of
 * `lower` (`Group` / `UnorderedGroup` / `AdaptiveGroup`'s `.map(...)`)
 * so that a child swapped in *after* scene-compile gets the same
 * invariant check the eager scene-compile pass ran. A violator
 * (nested `Sg.Instanced` or a leaf with `drawCall.instanceCount > 1`)
 * renders as `RenderTree.empty` plus a `console.error` — louder than
 * the original silent-wrong-pixels behaviour, less disruptive than
 * throwing inside a render-tick.
 *
 * Outside an instancing scope this is a thin pass-through to `lower`.
 */
/**
 * Recurse into a child SgNode while collecting every pickId
 * `lowerLeaf` acquires under it. Returns the lowered `RenderTree`
 * plus a `dispose` closure that releases all collected pickIds —
 * called by the adaptive-collection cleanup (see `mapUse` in the
 * UnorderedGroup case of `lower`) when the source entry is removed.
 *
 * Re-validates `Sg.Instanced` invariants on swap-in via
 * `lowerInsideInstancing` to preserve the existing behaviour.
 */
interface LoweredChild {
  readonly tree: RenderTree;
  readonly dispose: () => void;
}
const _NOOP_DISPOSE = NOOP_DISPOSE;
// Instance-tables step 2 (docs/instance-tables.md): unordered-group
// children that lower to a SINGLE leaf and stage to a row-eligible
// template get their uniform provider swapped for the shared-plan
// `RowProvider` — per-row retention drops from (leaf state + split
// result + provider union) to (plan ref + holes). Trafo-family names
// reconstruct the row model from the template's trafo holes through
// the same `deriveAutoUniform` code path the state uses. Anything
// ineligible keeps the classic result untouched — correctness never
// depends on staging.
let _warnedAnchoredIntersectable = false;
/**
 * An `Intersectable` under a Billboard / PixelScale scope is not handed to
 * the BVH: its trafo follows the camera, and keeping a BVH entry right
 * would mean recomputing it on the CPU for every such leaf on every camera
 * move. The leaf is still picked by pixel, where it is drawn. Says so once.
 */
function anchoredIntersectable(state: TraversalState): boolean {
  if (state.anchor === undefined) return false;
  // (one a primitive attached by itself is dropped quietly)
  if (!_warnedAnchoredIntersectable && state.intersectable !== undefined && !isAutoIntersectable(state.intersectable)) {
    _warnedAnchoredIntersectable = true;
    console.warn(
      "[wombat.dom] Sg.Intersectable inside a Billboard / PixelScale scope is ignored: the subtree's trafo follows " +
      "the camera, so it is picked by pixel (where it is drawn) and not by ray cast. Ray queries (sceneQuery) do not see it.",
    );
  }
  return true;
}

let _rowLowering = true;
/** TEST-ONLY: toggle row lowering to compare against the classic path. */
export function __setRowLowering(enabled: boolean): void {
  _rowLowering = enabled;
}

/** Distinct-by-identity aval count (the compile layer over-binds each
 *  texture under `name` and `${name}_view`, so name count ≠ aval count). */
function distinctAvalCount(m: { iter(f: (n: string, av: unknown) => void): void }): number {
  let first: unknown, second: unknown, n = 0;
  m.iter((_k, av) => {
    if (av === first || av === second) return;
    if (first === undefined) { first = av; n = 1; }
    else if (second === undefined) { second = av; n = 2; }
    else n++;
  });
  return n;
}

/**
 * Producer-asserted heap eligibility (rendering ≥ 0.21.4). After a
 * successful row lowering the RO's heap answer can be PROVEN at build
 * time — asserting it lets the hybrid partition share two SCENE-level
 * toggle avals instead of building a live per-row predicate (custom
 * aval + negation aval + their subscriptions, retained for the
 * scene's lifetime; the dominant remaining per-row rendering cost).
 *
 * Evidence rules (locked-in — never violate): knowledge about an
 * aval's future values comes ONLY from
 *   1. its runtime `isConstant` property (then forcing is legal), or
 *   2. a construction-level proof — a marker set at the one site
 *      whose code pins the property for every producible value
 *      (`__sgHeapSafeDraw` from the instancing layer's count-map over
 *      a constant drawCall; `markHostBufferAVal` where the mapping
 *      function itself constructs `IBuffer.fromHost`).
 * A one-shot force of a changeable aval is NEVER evidence. Anything
 * not provable by 1 or 2 keeps the fully reactive predicate —
 * correctness never depends on the assertion.
 */
function assertHeapIfSafe(ro: RenderObject): void {
  try {
    if (ro.storageBuffers !== undefined && ro.storageBuffers.count > 0) return;
    // Texture VALUES decide heap servability reactively (host kind,
    // dims) — textured rows keep the reactive predicate. Samplers are
    // never value-inspected by the heap; distinct ≤ 1 suffices.
    if (ro.textures.count > 0) return;
    if (distinctAvalCount(ro.samplers) > 1) return;
    if (ro.indices !== undefined) {
      const fmt = ro.indices.elementType.indexFormat;
      if (fmt !== "uint32" && fmt !== "uint16") return;
    }
    const dcAv = ro.drawCall as aval<DrawCall> &
      { __sgHeapSafeDraw?: { kind: DrawCall["kind"] } };
    let dcKind: DrawCall["kind"];
    if (dcAv.isConstant) {
      // Why force here: constant — immutable by definition.
      const dc = dcAv.force();
      if (dc.firstInstance !== 0) return;
      if (dc.kind === "non-indexed" && dc.firstVertex !== 0) return;
      dcKind = dc.kind;
    } else if (dcAv.__sgHeapSafeDraw !== undefined) {
      dcKind = dcAv.__sgHeapSafeDraw.kind;
    } else {
      return;
    }
    if (dcKind === "indexed" ? ro.indices === undefined : ro.indices !== undefined) return;
    const hostView = (v: BufferView): boolean => {
      const b = v.buffer as aval<IBuffer> & { __sgHostBuffer?: true };
      if (b.__sgHostBuffer === true) return true;   // construction proof
      if (!b.isConstant) return false;
      // Why force here: constant — immutable by definition.
      return b.force().kind === "host";
    };
    const provider = (p: IAttributeProvider): boolean => {
      for (const n of p.names()) {
        const v = p.tryGet(n);
        if (v !== undefined && !hostView(v)) return false;
      }
      return true;
    };
    if (!provider(ro.vertexAttributes)) return;
    if (ro.instanceAttributes !== undefined && !provider(ro.instanceAttributes)) return;
    if (ro.indices !== undefined && !hostView(ro.indices)) return;
    (ro as { heapAsserted?: boolean }).heapAsserted = true;
  } catch {
    // best-effort: an unexpected provider shape just keeps the
    // reactive predicate.
  }
}

/** One lowered child of an unordered group: either a THIN row for the
 *  group's RowSet (plan-matched, heap-asserted) or a classic subtree.
 *  `dispose` releases the child's acquired pickIds either way. */
interface GroupEntry {
  readonly tree?: RenderTree;
  readonly row?: RenderRow;
  /** The row set `row` belongs to (one per plan in a group). */
  readonly anchor?: RowAnchor;
  /** A split child (docs/split-rows.md): its leaves' entries. */
  readonly sub?: aset<GroupEntry>;
  readonly dispose: () => void;
}

/** Captured pick context from the FIRST row's classic lowering —
 *  everything the fast constructor needs to register subsequent rows
 *  without walking them (a plan-shared scope prototype + the pick
 *  chain's mode). `portal` disables the fast path (portal scopes
 *  carry per-leaf sub-context). */
interface FastPickCapture {
  noPick: boolean;
  portal?: boolean;
  proto?: object;
  mode?: "A" | "B";
}
let _fastCapture: FastPickCapture | undefined;

/** Per-group row-store anchor: the FIRST successful row fixes the
 *  plan, seeds the RowSet's prototype template (that first RO — its
 *  per-row fields act as defaults every row overrides) and captures
 *  the fast-construction context. `fast === null` means the group's
 *  shape can't fast-construct (rows still lower classically). */
interface RowAnchor {
  plan: TemplatePlan | undefined;
  set: RenderRowSet;
  fast: FastPickCapture | null | undefined;
  /** Cached constant leaf drawCall shape for the instancing rebuild. */
  dc0: DrawCall | undefined;
  /** This set as a tree (a further plan's set sits in the group's
   *  classic set; the first one where the group's single set always was). */
  tree?: RenderTree;
}

/** A group's row sets: one per plan (template × parent × effect). The
 *  primary is the set the group's tree holds directly; it takes the
 *  first plan. */
interface RowAnchors {
  readonly primary: RowAnchor;
  /** By plan, or by plan and scope values for a template with scope
   *  holes (anchorKeyOf). */
  readonly byPlan: Map<TemplatePlan | string, RowAnchor>;
  /** The rows of a further plan's set (from the group's entries). */
  rowsOf?: (a: RowAnchor) => aset<RenderRow>;
}

// A row draws with its set's template RenderObject: its pipeline state and
// every other generic scope value come from the set's first child. A child's
// own generic scope holding an aval (a reactive DepthTest, BlendMode, …) is a
// hole of its template, not part of its key, so the set is chosen by the plan
// AND the identity of those values: children holding the same avals share it.
const _anchorIds = new WeakMap<object, number>();
let _nextAnchorId = 1;
function anchorIdOf(v: unknown): string {
  if ((typeof v !== "object" && typeof v !== "function") || v === null) return `v:${String(v)}`;
  let id = _anchorIds.get(v);
  if (id === undefined) { id = _nextAnchorId++; _anchorIds.set(v, id); }
  return String(id);
}
function anchorKeyOf(plan: TemplatePlan, staged: StagedNode): TemplatePlan | string {
  const holes = staged.template.scopeHoles;
  if (holes.length === 0) return plan;
  let key = anchorIdOf(plan);
  for (const i of holes) key += "|" + anchorIdOf(staged.holes[i]);
  return key;
}

/** `pushActive`'s composition for a flag outside a TraversalState. */
function andActive(outer: aval<boolean>, inner: aval<boolean>): aval<boolean> {
  if (outer.isConstant) {
    // Why force here: constant — immutable by definition (pushActive's fold).
    return outer.force() ? inner : outer;
  }
  if (inner.isConstant) {
    // Why force here: constant — immutable by definition (pushActive's fold).
    return inner.force() ? outer : inner;
  }
  return AVal.zip(outer, inner).map((p, c) => p && c);
}

/**
 * The runtime half of M3: construct a row for a plan-matched child
 * WITHOUT the classic lowering walk — everything comes from
 * (template roles, holes, the group state, the captured pick
 * context). Returns undefined when any per-row evidence is missing
 * (unproven adaptive buffer, unexpected drawCall shape, …): the
 * caller falls back to the classic walk, which remains authoritative.
 */
function constructFastRow(
  anchor: RowAnchor,
  staged: StagedNode,
  state: TraversalState,
  opts: CompileSceneOptions,
): GroupEntry | undefined {
  const t = staged.template;
  const fr = t.fastRow;
  const fast = anchor.fast;
  if (fr === undefined || fast === null || fast === undefined) return undefined;
  const plan = anchor.plan!;
  const holes = staged.holes;

  // Host-provable view (same evidence rules as assertHeapIfSafe:
  // isConstant may be forced, adaptive needs the construction proof).
  const hostOk = (v: BufferView | undefined): boolean => {
    if (v === undefined) return false;
    const b = v.buffer as aval<IBuffer> & { __sgHostBuffer?: true };
    if (b.__sgHostBuffer === true) return true;
    if (!b.isConstant) return false;
    // Why force here: constant — immutable by definition.
    return b.force().kind === "host";
  };
  for (const { hole } of fr.vertexAttrHoles) {
    if (!hostOk(holes[hole] as BufferView)) return undefined;
  }
  for (const { hole } of fr.instanceAttrHoles) {
    if (!hostOk(holes[hole] as BufferView)) return undefined;
  }
  if (fr.indexHole !== undefined) {
    const v = holes[fr.indexHole] as BufferView;
    if (!hostOk(v)) return undefined;
    const fmt = v.elementType.indexFormat;
    if (fmt !== "uint32" && fmt !== "uint16") return undefined;
  }

  const dcAval = holes[fr.drawCallHole!] as aval<DrawCall>;
  let drawCall: aval<DrawCall>;
  let instanceAttributes: IAttributeProvider | undefined;
  if (t.hasInstancing) {
    if (fr.countHole === undefined || !dcAval.isConstant) return undefined;
    if (anchor.dc0 === undefined) {
      // Why force here: constant — immutable by definition.
      anchor.dc0 = dcAval.force();
    }
    const dc0 = anchor.dc0;
    if (dc0.firstInstance !== 0) return undefined;
    if (dc0.kind === "indexed" ? fr.indexHole === undefined : fr.indexHole !== undefined || dc0.firstVertex !== 0) return undefined;
    const countAval = holes[fr.countHole] as aval<number>;
    drawCall = countAval.map((n) => ({ ...dc0, instanceCount: n }));
    // Construction proof — identical to the instancing layer's marker.
    (drawCall as { __sgHeapSafeDraw?: { kind: DrawCall["kind"]; count: aval<number> } })
      .__sgHeapSafeDraw = { kind: dc0.kind, count: countAval };
    const bag: Record<string, BufferView> = {};
    for (const { name, hole } of fr.instanceAttrHoles) bag[name] = holes[hole] as BufferView;
    instanceAttributes = AttributeProvider.ofObject(bag);
  } else {
    if (!dcAval.isConstant) {
      // an adaptive draw call qualifies by its construction proof alone
      // (markHeapSafeDrawAVal: kind pinned, firstInstance/firstVertex 0)
      const proof = (dcAval as { __sgHeapSafeDraw?: { kind: DrawCall["kind"] } }).__sgHeapSafeDraw;
      if (proof === undefined) return undefined;
      if (proof.kind === "indexed" ? fr.indexHole === undefined : fr.indexHole !== undefined) return undefined;
    } else {
      // Why force here: constant — immutable by definition.
      const dc = dcAval.force();
      if (dc.firstInstance !== 0) return undefined;
      if (dc.kind === "indexed" ? fr.indexHole === undefined : fr.indexHole !== undefined || dc.firstVertex !== 0) return undefined;
    }
    drawCall = dcAval;
  }

  const rp = new RowProvider(plan, holes);

  // Model chain — mirror pushTrafo's prepend + constant-run folding
  // over the GROUP's chain, per spine trafo hole in outer→inner order
  // (pushInstancing does not touch the chain).
  let chain: readonly aval<Trafo3d>[] = state.modelChain;
  const prependTrafo = (holeIdx: number): void => {
    const composed = composeTrafoValue(holes[holeIdx] as TrafoValue);
    const head = chain[0];
    if (composed.isConstant && head !== undefined && head.isConstant) {
      // Why force here: constant — immutable by definition (the same
      // fold pushTrafo performs).
      chain = [AVal.constant(composed.force().mul(head.force())), ...chain.slice(1)];
    } else {
      chain = [composed, ...chain];
    }
  };
  for (const i of t.preTrafoHoles) prependTrafo(i);
  for (const i of t.postTrafoHoles) prependTrafo(i);

  // The row's own on/off flag: the spine's Active holes over the group's
  // (a split row's item switch). A constant false row draws nothing.
  let active: aval<boolean> | undefined;
  if (fr.activeHoles.length > 0) {
    let a = state.active;
    for (const h of fr.activeHoles) a = andActive(a, holes[h] as aval<boolean>);
    // Why force here: constant — immutable by definition.
    if (a.isConstant && !a.force()) return undefined;
    active = a;
  }

  // Pick registration — plan-shared prototype + per-row own fields.
  let pickId: number | undefined;
  let dispose: () => void = _NOOP_DISPOSE;
  if (!fast.noPick && opts.picking !== undefined) {
    const scope = Object.create(fast.proto as object) as Record<string, unknown>;
    scope["model"] = () => rp.model();
    if (active !== undefined) scope["active"] = active;
    if (fr.tagHole !== undefined) scope["tag"] = holes[fr.tagHole];
    const registry = opts.picking.registry;
    const pid = registry.acquire(scope as never, fast.mode);
    pickId = pid;
    dispose = () => { registry.release(pid); };
  }

  recordRowLowered();
  // Per-row geometry from the template's vertex-attr/index holes — the
  // template only DEFAULTS these; LOD-style rows carry distinct buffers.
  const vbag: Record<string, BufferView> = {};
  for (const { name, hole } of fr.vertexAttrHoles) vbag[name] = holes[hole] as BufferView;
  const row: RenderRow = {
    uniforms: rp,
    drawCall,
    ...(instanceAttributes !== undefined ? { instanceAttributes } : {}),
    ...(pickId !== undefined ? { pickId } : {}),
    ...(chain.length > 0 ? { modelChain: chain } : {}),
    ...(active !== undefined ? { active } : {}),
    vertexAttributes: AttributeProvider.ofObject(vbag),
    ...(fr.indexHole !== undefined ? { indices: holes[fr.indexHole] as BufferView } : {}),
  };
  return { row, dispose };
}

function lowerGroupEntry(
  child: SgNode,
  state: TraversalState,
  opts: CompileSceneOptions,
  anchors: RowAnchors,
): GroupEntry {
  // Pre-staged rows in a PASS-FILTERED compile: the leaf's render pass
  // is the state's (the template carries no Pass scope — key check),
  // so the filter decision needs no tree. Without this, a pass that
  // excludes the rows (the OIT opaque compile, another pass's lowering)
  // would materialize EVERY row just to lower it to Empty — and the
  // cached trees would resurrect the retention rowWrap exists to kill.
  if (
    child.kind === "Row"
    && opts.passFilter !== undefined
    && !rowKeyHasPass(child.staged.template.key)
    && !opts.passFilter(state.renderPass)
  ) {
    return { tree: RenderTree.empty, dispose: _NOOP_DISPOSE };
  }
  // Fast path (the runtime half of M3): once a plan's set is established
  // and its pick context captured, plan-matched children are
  // constructed straight from (template, holes) — no classic walk, no
  // per-row scope literals, no discarded RenderObject.
  // (Rows read their trafos from the plan's shared parent and their own
  // trafo holes: a row under, or holding, a Billboard / PixelScale scope is
  // lowered classically.)
  if (_rowLowering && anchors.primary.plan !== undefined && state.anchor === undefined) {
    try {
      // Pre-staged rows (rowWrap / the M3 construction bypass) carry
      // their (template, holes) — no tree exists and no restage runs.
      const staged = child.kind === "Row" ? child.staged : stageNode(child);
      if (staged.template.fastRow !== undefined && !staged.template.hasDynamicUniforms) {
        // The set whose plan this child shares: same template, and the
        // plan recomputed over this group with that set's effect is it.
        const inj = opts.injectUniforms !== undefined ? getInjectedProvider(opts.injectUniforms) : undefined;
        let a: RowAnchor | undefined;
        for (const b of anchors.byPlan.values()) {
          if (b.plan!.template !== staged.template) continue;
          if (getPlan(staged.template, state, b.plan!.effect, inj) === b.plan) { a = b; break; }
        }
        if (a !== undefined && a.fast !== null && a.fast !== undefined) {
          const fastEntry = constructFastRow(a, staged, state, opts);
          if (fastEntry !== undefined) return { ...fastEntry, anchor: a };
        }
      }
    } catch {
      // fall through to the authoritative classic walk
    }
  }
  // Classic path — a Row materializes its real subtree here (cached);
  // it is re-staged below so the lowered RO and its RowProvider holes
  // come from the SAME tree (never mixed with the construction-time
  // staging, whose avals belong to the dropped first build).
  const real = child.kind === "Row" ? materializeRowSg(child) : child;
  // Capture the pick context, for a row that starts a plan's set.
  const capturing = _rowLowering;
  const savedCapture = _fastCapture;
  if (capturing) _fastCapture = { noPick: true };
  const wc = lowerWithCleanup(real, state, opts);
  const captured = capturing ? _fastCapture : undefined;
  _fastCapture = savedCapture;
  const classic = (): GroupEntry => ({ tree: wc.tree, dispose: wc.dispose });
  if (!_rowLowering) return classic();
  const src = sgSourceOf(child);
  const t = wc.tree;
  if (t.kind !== "Leaf") {
    if (t.kind !== "Empty") recordRowBail("multi-leaf-subtree", undefined, src);
    // A Row that lowered to Empty retains nothing — release the
    // materialized tree instead of caching it (rebuilt if ever needed).
    if (child.kind === "Row" && t.kind === "Empty") child.tree = undefined;
    return classic();
  }
  // autoUniforms:false disables the auto derivation rows assume —
  // rare, pass-level. (Pass-level INJECTED uniforms are plan state:
  // the OIT build's rows lower like any others.)
  if (opts.autoUniforms === false) { recordRowBail("auto-uniforms-off", undefined, src); return classic(); }
  if (state.anchor !== undefined) { recordRowBail("anchored-scope", undefined, src); return classic(); }
  try {
    const staged = stageNode(real);
    if (staged.template.hasDynamicUniforms) { recordRowBail("dynamic-uniform-bag", undefined, src); return classic(); }
    // A camera scope inside the shape: the classic RO already has that
    // camera's trafos; a row would read its parent's.
    if (staged.template.hasCamera) { recordRowBail("camera-scope-in-row", undefined, src); return classic(); }
    // A Billboard / PixelScale scope inside the shape: its leaf's trafos are
    // rules over the anchor, which a row's provider does not know.
    if (staged.template.key.includes("Anchor(")) { recordRowBail("anchored-scope", undefined, src); return classic(); }
    const obj = t.object as RenderObject & { uniforms: IUniformProvider };
    const plan = getPlan(
      staged.template, state, obj.effect,
      opts.injectUniforms !== undefined ? getInjectedProvider(opts.injectUniforms) : undefined);
    (obj as { uniforms: IUniformProvider }).uniforms = new RowProvider(plan, staged.holes);
    assertHeapIfSafe(obj);
    recordRowLowered();
    // ─── Row-store admission ────────────────────────────────────────
    // THIN rows only for children the producer can assert heap-safe;
    // a row set per plan (the first plan takes the primary set). The
    // classic result stays authoritative for everything else —
    // correctness never depends on admission.
    if (obj.heapAsserted !== true) return classic();
    const anchorKey = anchorKeyOf(plan, staged);
    let anchor = anchors.byPlan.get(anchorKey);
    if (anchor === undefined) {
      const fast = captured !== undefined && captured.portal !== true ? captured : null;
      if (anchors.primary.plan === undefined) {
        anchor = anchors.primary;
        anchor.plan = plan;
        // The first row's RO IS the prototype template: shared fields
        // (effect, pipeline, vertex attrs, textures, injectedStorage,
        // heapAsserted) are identical across the plan by construction;
        // its per-row fields are defaults that every row (including
        // this one) overrides via Object.create.
        anchor.set.template = obj;
        anchor.fast = fast;
      } else {
        const rowsOf = anchors.rowsOf!;
        const a: RowAnchor = { plan, set: undefined as unknown as RenderRowSet, fast, dc0: undefined };
        a.set = { template: obj, rows: rowsOf(a) };
        a.tree = RenderTree.rows(a.set);
        anchor = a;
      }
      anchors.byPlan.set(anchorKey, anchor);
    }
    const template = anchor.set.template;
    // A row's flag always overrides the prototype's (a first row with a
    // flag must not lend it to rows without one).
    const active = obj.active ?? (template !== undefined && template.active !== undefined ? _ALWAYS : undefined);
    const row: RenderRow = {
      uniforms: obj.uniforms,
      drawCall: obj.drawCall,
      ...(obj.instanceAttributes !== undefined ? { instanceAttributes: obj.instanceAttributes } : {}),
      ...(obj.pickId !== undefined ? { pickId: obj.pickId } : {}),
      ...(obj.modelChain !== undefined ? { modelChain: obj.modelChain } : {}),
      ...(active !== undefined ? { active } : {}),
      // Per-row geometry: rows that intern into one template (same call
      // site/shape) can still hold DISTINCT buffers (LOD leaves). The
      // template's vertex attrs are only a default — carry the row's own
      // so materializeRow doesn't render every row with row #1's data.
      vertexAttributes: obj.vertexAttributes,
      ...(obj.indices !== undefined ? { indices: obj.indices } : {}),
    };
    return { row, anchor, dispose: wc.dispose };
  } catch {
    recordRowBail("staging-failed", undefined, src);
    // staging must never break lowering — keep the classic result
    return classic();
  }
}

const _ALWAYS: aval<boolean> = AVal.constant(true);

/** The entry's row, when it belongs to the set of `a`. */
function rowOf(e: GroupEntry, a: RowAnchor): RenderRow | undefined {
  return e.anchor === a ? e.row : undefined;
}

/** The tree of the (further) plan's set the entry's row belongs to: every
 *  row of such a set names it, the set counts as one. */
function planTreeOf(e: GroupEntry, primary: RowAnchor): RenderTree | undefined {
  return e.anchor !== undefined && e.anchor !== primary ? e.anchor.tree : undefined;
}

let _fusedGroups = true;
/** TEST-ONLY: lower changeable unordered groups through the chain of set
 *  operators (the path constant groups take) instead of the router. */
export function __setFusedGroups(enabled: boolean): void {
  _fusedGroups = enabled;
}

const _NO_ROWS: HashSetDelta<RenderRow> = HashSetDelta.empty<RenderRow>();
const _NO_TREES: HashSetDelta<RenderTree> = HashSetDelta.empty<RenderTree>();
const _NO_SUBS: HashSetDelta<aset<GroupEntry>> = HashSetDelta.empty<aset<GroupEntry>>();

/**
 * A changeable unordered group's children, read once and routed. Each
 * child is lowered when it arrives (`lowerChild`, kept while the child
 * is in the set, released by `release` when it leaves) and its entry is
 * told to the one set that takes it: the rows of its plan's set, the
 * classic subtrees (with the trees of further plans' sets), or — a split
 * child — the sets of its leaves' entries, which go through the same
 * three questions as a set of their own.
 *
 * The sets handed out (`rows`, `trees`) are ordinary asets: each has one
 * reader on the router that asks it to catch up and takes what was put
 * aside for it. The router does its work when the children changed,
 * whichever set asks first; a change marks every set that has asked
 * before (they are its outputs), and a set that never asked starts out
 * of date.
 */
class GroupRouter extends AdaptiveObject {
  private readonly _reader: IOpReader<HashSetDelta<SgNode>>;
  private readonly _cache: Cache<SgNode, GroupEntry>;
  private readonly _rowOps = new Map<RowAnchor, SetOperation<RenderRow>[]>();
  private _treeOps: SetOperation<RenderTree>[] = [];
  private _subOps: SetOperation<aset<GroupEntry>>[] = [];
  private _split: aset<GroupEntry> | undefined;
  private _trees: aset<RenderTree> | undefined;

  constructor(
    children: aset<SgNode>,
    lowerChild: (child: SgNode) => GroupEntry,
    private readonly _release: (e: GroupEntry) => void,
    private readonly _primary: RowAnchor,
  ) {
    super();
    this._reader = children.getReader();
    this._cache = new Cache<SgNode, GroupEntry>(lowerChild);
  }

  /** Catch up with the children; `token` is the asking set's (so a change marks it). */
  sync(token: AdaptiveToken): void {
    this.evaluateAlways(token, (tok) => {
      if (!this.outOfDate) return;
      this._reader.getChanges(tok).iter((op) => {
        if (op.count === 1) {
          this._route(this._cache.invoke(op.value), 1);
        } else if (op.count === -1) {
          const r = this._cache.revokeAndGetDeletedUnsafe(op.value);
          if (r.deleted) this._release(r.value);
          this._route(r.value, -1);
        } else {
          throw new Error("[Sg] unexpected delta count");
        }
      });
    });
  }

  private _route(e: GroupEntry, count: number): void {
    if (e.sub !== undefined) {
      this._subOps.push(new SetOperation(e.sub, count));
      return;
    }
    if (e.anchor !== undefined && e.row !== undefined) {
      let ops = this._rowOps.get(e.anchor);
      if (ops === undefined) { ops = []; this._rowOps.set(e.anchor, ops); }
      ops.push(new SetOperation(e.row, count));
    }
    if (e.tree !== undefined) this._treeOps.push(new SetOperation(e.tree, count));
    const planTree = planTreeOf(e, this._primary);
    if (planTree !== undefined) this._treeOps.push(new SetOperation(planTree, count));
  }

  takeRows(a: RowAnchor): HashSetDelta<RenderRow> {
    const ops = this._rowOps.get(a);
    if (ops === undefined) return _NO_ROWS;
    this._rowOps.delete(a);
    return HashSetDelta.ofArray(ops);
  }
  takeTrees(): HashSetDelta<RenderTree> {
    const ops = this._treeOps;
    if (ops.length === 0) return _NO_TREES;
    this._treeOps = [];
    return HashSetDelta.ofArray(ops);
  }
  takeSubs(): HashSetDelta<aset<GroupEntry>> {
    const ops = this._subOps;
    if (ops.length === 0) return _NO_SUBS;
    this._subOps = [];
    return HashSetDelta.ofArray(ops);
  }

  /** The entries of split children's leaves (empty without split children). */
  split(): aset<GroupEntry> {
    return this._split ??= ASet.ofReader(() => new RouterSubsReader(this)).collect((sub) => sub);
  }
  /** The rows of the set of `a`: the group's own and its split children's. */
  rows(a: RowAnchor): aset<RenderRow> {
    return ASet.ofReader(() => new RouterRowsReader(this, a));
  }
  /** The classic subtrees and the further plans' sets. */
  trees(): aset<RenderTree> {
    return this._trees ??= ASet.ofReader(() => new RouterTreesReader(this, this._primary));
  }
}

class RouterSubsReader extends AbstractReader<HashSetDelta<aset<GroupEntry>>> {
  constructor(private readonly _router: GroupRouter) { super(HashSetDelta.empty<aset<GroupEntry>>()); }
  override compute(tok: AdaptiveToken): HashSetDelta<aset<GroupEntry>> {
    this._router.sync(tok);
    return this._router.takeSubs();
  }
}

class RouterRowsReader extends AbstractReader<HashSetDelta<RenderRow>> {
  private readonly _splitRows: IOpReader<HashSetDelta<RenderRow>>;
  constructor(private readonly _router: GroupRouter, private readonly _anchor: RowAnchor) {
    super(HashSetDelta.empty<RenderRow>());
    this._splitRows = _router.split().choose((e) => rowOf(e, _anchor)).getReader();
  }
  override compute(tok: AdaptiveToken): HashSetDelta<RenderRow> {
    this._router.sync(tok);
    return this._router.takeRows(this._anchor).combine(this._splitRows.getChanges(tok));
  }
}

class RouterTreesReader extends AbstractReader<HashSetDelta<RenderTree>> {
  private readonly _splitTrees: IOpReader<HashSetDelta<RenderTree>>;
  constructor(private readonly _router: GroupRouter, primary: RowAnchor) {
    super(HashSetDelta.empty<RenderTree>());
    const split = _router.split();
    this._splitTrees = ASet.union(
      split.choose((e) => e.tree),
      split.choose((e) => planTreeOf(e, primary))).getReader();
  }
  override compute(tok: AdaptiveToken): HashSetDelta<RenderTree> {
    this._router.sync(tok);
    return this._router.takeTrees().combine(this._splitTrees.getChanges(tok));
  }
}

// ─── Split rows (docs/split-rows.md) ─────────────────────────────────
// A child of a collection that is row-safe scopes over groups of leaves
// contributes each leaf as a row of the collection (a row set per plan);
// an on/off switch on the way becomes the row's flag, its eager / idle /
// guarded behaviour the row's membership. Decided once per child, at
// lowering.

const _NO_ENTRIES: aset<GroupEntry> = ASet.empty();

/** Nodes that end the split walk: what is below is one classic part. */
function endsSplit(kind: SgNode["kind"]): boolean {
  return kind === "AdaptiveGroup" || kind === "Delay" || kind === "Instanced" || kind === "Pass";
}

/** Whether the child's spine reaches a group or a reactive switch before
 *  a leaf (otherwise it is lowered as it always was). */
function needsSplit(node: SgNode): boolean {
  let n: SgNode | undefined = node;
  while (n !== undefined) {
    switch (n.kind) {
      case "Leaf": case "Empty": return false;
      case "Group": case "UnorderedGroup": return true;
      case "Row": return false; // pre-staged: a single fast row already
      case "Active":
        if (!n.active.isConstant) return true;
        n = n.child;
        continue;
      default:
        if (endsSplit(n.kind)) return false;
        n = (n as { child?: SgNode }).child;
    }
  }
  return false;
}

type SgActiveNode = Extract<SgNode, { kind: "Active" }>;

/** The renderer's guard read (wombat.rendering ≥ 0.25.12): without it a
 *  guarded switch is not split. */
const _valuesRaise: ((ro: RenderObject) => boolean) | undefined =
  (RenderingRuntime as { heapValuesRaise?: (ro: RenderObject) => boolean }).heapValuesRaise;

interface SplitCtx {
  readonly state: TraversalState;
  readonly opts: CompileSceneOptions;
  readonly anchors: RowAnchors;
  readonly live: LiveSet;
}

/** The scopes on the way down (outer → inner) over `end`; a switch is
 *  kept as it is (`keep`) or as a plain on/off scope (a row's flag). */
function rebuildChain(prefix: readonly SgNode[], end: SgNode, keep: boolean): SgNode {
  let n = end;
  for (let i = prefix.length - 1; i >= 0; i--) {
    const p = prefix[i]!;
    n = p.kind === "Active" && !keep && !p.active.isConstant
      ? ({ kind: "Active", active: p.active, eager: true, idle: false, child: n } as SgNode)
      : ({ ...p, child: n } as SgNode);
  }
  return n;
}

function splitChild(child: SgNode, state: TraversalState, opts: CompileSceneOptions, anchors: RowAnchors): GroupEntry {
  const live = new LiveSet();
  const sub = splitNode(child, [], [], { state, opts, anchors, live });
  return { sub, dispose: () => live.releaseAll() };
}

function splitNode(node: SgNode, prefix: readonly SgNode[], gates: readonly SgActiveNode[], ctx: SplitCtx): aset<GroupEntry> {
  switch (node.kind) {
    case "Empty":
      return ASet.empty<GroupEntry>();
    case "Leaf":
      return gatedLeaf(node, prefix, gates, ctx);
    case "Row":
      // a pre-staged part (a collection's mapping inside the child): its
      // real subtree under the prefix (its staging held no prefix)
      return splitNode(materializeRowSg(node), prefix, gates, ctx);
    case "Group":
    case "UnorderedGroup": {
      const children = node.children as unknown as { isConstant: boolean; content: aval<Iterable<SgNode>> };
      if (children.isConstant) {
        // Why force here: constant — immutable by definition.
        const arr = [...children.content.force()];
        if (arr.length === 1) return splitNode(arr[0]!, prefix, gates, ctx);
        return ASet.unionMany(ASet.ofArray(arr.map((c) => splitNode(c, prefix, gates, ctx))));
      }
      if (node.kind === "Group") return remainder(node, prefix, ctx);
      // A dynamic group: its elements come and go; one leaving releases
      // what its leaves acquired (rows, pick ids, idle tickets).
      return ASet.mapUse(
        (c: SgNode) => {
          const live = new LiveSet();
          const set = splitNode(c, prefix, gates, { ...ctx, live });
          const dispose = (): void => live.releaseAll();
          ctx.live.add(dispose);
          return { set, dispose };
        },
        (h) => { ctx.live.release(h.dispose); },
        node.children as aset<SgNode>,
      ).collect((h) => h.set);
    }
    case "Active": {
      if (node.active.isConstant) return splitNode(node.child, [...prefix, node], gates, ctx);
      if (node.eager === "guarded" && _valuesRaise === undefined) return remainder(node, prefix, ctx);
      const below = (): aset<GroupEntry> => splitNode(node.child, [...prefix, node], [...gates, node], ctx);
      const eager = node.eager === true || node.eager === "guarded";
      // Eager without idle time: below now, registered hidden.
      if (eager && (node.idle === false || !idleRegistration.enabled)) return below();
      // Otherwise nothing below is read before it may be built: in idle
      // time (eager), once released or shown; at its first show (no
      // eager). Then kept.
      const active = node.active;
      const ticket = eager ? enqueueIdle() : undefined;
      let open = false;
      const ready = AVal.custom((tok): boolean => {
        if (open) return true;
        // (`active` first: once shown, the ticket is no dependency)
        open = active.getValue(tok) || (ticket !== undefined && ticket.ready.getValue(tok));
        return open;
      });
      let sub: aset<GroupEntry> | undefined;
      const open_ = (r: boolean): aset<GroupEntry> => (r ? (sub ??= below()) : _NO_ENTRIES);
      const set = ASet.bind(open_, ready);
      if (ticket !== undefined) {
        // built in the slice: the walk and its leaves' lowering (no reader
        // of its own: the group's reads the rows when the frame comes)
        ticket.target = AVal.custom((): boolean => { sub ??= below(); return true; });
        ctx.live.add(() => { ticket.cancelled = true; });
      }
      return set;
    }
    default: {
      if (endsSplit(node.kind)) return remainder(node, prefix, ctx);
      const c = (node as { child?: SgNode }).child;
      if (c === undefined) return remainder(node, prefix, ctx);
      return splitNode(c, [...prefix, node], gates, ctx);
    }
  }
}

/** A part that is not split: its chain with the switches as they are,
 *  lowered as a child of the collection (classic, or a row if it is one). */
function remainder(node: SgNode, prefix: readonly SgNode[], ctx: SplitCtx): aset<GroupEntry> {
  const e = lowerPart(rebuildChain(prefix, node, true), ctx);
  return ASet.single(e);
}

function lowerPart(chain: SgNode, ctx: SplitCtx): GroupEntry {
  const { value, dispose } = collect(ctx.opts.picking?.registry, () => lowerGroupEntry(chain, ctx.state, ctx.opts, ctx.anchors));
  const e: GroupEntry = { ...value, dispose: both(value.dispose, dispose) };
  ctx.live.add(e.dispose);
  return e;
}

/** Whether the heap values an entry's draw is built from raise. */
function entryRaises(e: GroupEntry): boolean {
  if (_valuesRaise === undefined) return false;
  let ro: RenderObject | undefined;
  if (e.row !== undefined && e.anchor !== undefined && e.anchor.set.template !== undefined) ro = materializeRow(e.anchor.set, e.row);
  else if (e.tree !== undefined && e.tree.kind === "Leaf") ro = e.tree.object;
  return ro !== undefined && _valuesRaise(ro);
}

/** A leaf below switches: a row whose flag is theirs and whose
 *  membership follows their modes — at once (eager, no idle time), once
 *  shown or released in idle time (eager), from the first show (no
 *  eager); guarded: while hidden, left out if its values raise, tried
 *  again when shown. Built once and kept. */
function gatedLeaf(leaf: SgNode, prefix: readonly SgNode[], gates: readonly SgActiveNode[], ctx: SplitCtx): aset<GroupEntry> {
  let chain: SgNode | undefined = rebuildChain(prefix, leaf, false);
  const guarded = gates.some((g) => g.eager === "guarded");
  if (!guarded) return ASet.single(lowerPart(chain, ctx));
  // Guarded: while any switch above is off, the row is read under the
  // renderer's guard — left out if its values (or its lowering) raise,
  // tried again when a switch changes; once taken in, an ordinary row.
  const shown = (tok: AdaptiveToken): boolean => gates.every((g) => g.active.getValue(tok));
  // lowered with the walk (in the idle slice when the switch waits for one)
  // and read under the guard there: one whose values do not raise is taken
  // in at once — a constant member, nothing to re-evaluate when shown.
  let entry: GroupEntry | undefined;
  try { entry = lowerPart(chain, ctx); chain = undefined; } catch { /* tried again when a switch changes */ }
  // (shown now: an ordinary row, as the renderer's guard takes a shown
  // subtree in — read untracked, no edge on the switch; hidden: read
  // under the guard)
  if (entry !== undefined && (gates.every((g) => g.active.getValue(AdaptiveToken.top)) || !entryRaises(entry))) return ASet.single(entry);
  // A raising one waits for its switches: left out while hidden, tried
  // again when one changes; taken in when shown (a raise then is real).
  let takenIn = false;
  const member = AVal.custom((tok): GroupEntry[] => {
    if (takenIn) return [entry!];
    const on = shown(tok);
    if (entry === undefined) {
      try {
        entry = lowerPart(chain!, ctx);
        chain = undefined;
      } catch (err) {
        if (!on) return [];
        throw err;
      }
    }
    if (!on && entryRaises(entry)) return [];
    takenIn = true;
    return [entry];
  });
  return ASet.ofAVal(member);
}

function lowerWithCleanup(
  child: SgNode,
  state: TraversalState,
  opts: CompileSceneOptions,
): LoweredChild {
  const { value: tree, dispose } = collect(opts.picking?.registry, () => lowerInsideInstancing(child, state, opts));
  return { tree, dispose };
}

/** Both disposers, once each. */
function both(a: () => void, b: () => void): () => void {
  if (a === NOOP_DISPOSE) return b;
  if (b === NOOP_DISPOSE) return a;
  return () => { a(); b(); };
}

/**
 * `alist.map` whose results own a lifetime: a removed or replaced
 * element's lowering is released (per reader: each reader lowers its own
 * copy, as `map` does). Every live lowering is also in `live`, which the
 * enclosing owner releases.
 */
function mapOwned<A>(list: alist<A>, live: LiveSet, lowering: (a: A) => LoweredChild): alist<RenderTree> {
  return AList.ofReader(() => new OwnedMapReader(list, live, lowering));
}

class OwnedMapReader<A> extends AbstractReader<IndexListDelta<RenderTree>> {
  private readonly _reader: IOpReader<IndexListDelta<A>>;
  private readonly _owned = new Map<Index, () => void>();
  constructor(list: alist<A>, private readonly _live: LiveSet, private readonly _lowering: (a: A) => LoweredChild) {
    super(IndexListDelta.empty<RenderTree>());
    this._reader = list.getReader();
  }
  override compute(tok: AdaptiveToken): IndexListDelta<RenderTree> {
    return this._reader.getChanges(tok).map((i, op) => {
      const old = this._owned.get(i);
      if (op.tag === "Set") {
        const c = this._lowering(op.value);
        if (c.dispose !== NOOP_DISPOSE) { this._owned.set(i, c.dispose); this._live.add(c.dispose); }
        else this._owned.delete(i);
        if (old !== undefined) this._live.release(old);
        return ElementSet(c.tree);
      }
      this._owned.delete(i);
      if (old !== undefined) this._live.release(old);
      return ElementRemove;
    });
  }
}

/**
 * False until `active` is first true, then true for good. Once latched it
 * no longer reads `active`, so later toggles do not reach it (only the
 * draws' own gates).
 */
function shownOnce(active: aval<boolean>): aval<boolean> {
  let shown = false;
  return AVal.custom((tok) => {
    if (!shown && active.getValue(tok)) shown = true;
    return shown;
  });
}

/**
 * `aval.map` to a lowered subtree that owns a lifetime: on a swap the new
 * subtree is built first, then the previous one released; releasing the
 * enclosing owner releases the current one.
 */
function swapOwned<A>(value: aval<A>, lowering: (a: A) => LoweredChild): aval<RenderTree> {
  let current: (() => void) | undefined;
  own(() => { const c = current; current = undefined; c?.(); });
  return value.map((a) => {
    const c = lowering(a);
    const previous = current;
    current = c.dispose;
    previous?.();
    return c.tree;
  });
}

function lowerInsideInstancing(
  child: SgNode,
  state: TraversalState,
  opts: CompileSceneOptions,
): RenderTree {
  if (state.instancing !== undefined) {
    try {
      validateInstancingSubtree(child);
    } catch (e) {
      console.error(
        "Sg.Instanced: a sub-graph swap brought in a child that violates " +
        "the instancing invariants — rendering as Empty. " +
        "(Compile-time validator is one-shot; this is the per-swap re-check.)",
        e,
      );
      return RenderTree.empty;
    }
  }
  return lower(child, state, opts);
}

// ---------------------------------------------------------------------------
// Leaf lowering — build a RenderObject from leaf + TraversalState.
// ---------------------------------------------------------------------------

function lowerLeaf(
  leaf: SgLeaf,
  state: TraversalState,
  opts: CompileSceneOptions,
): RenderTree {
  const userEffect = state.shader ?? opts.defaultEffect;
  if (userEffect === undefined) {
    // No shader at scope and no default — nothing to draw. Silent
    // drop matches Aardvark.Dom's "DirectDrawNode requires a
    // surface" rule: explicit setup failures rather than implicit
    // garbage on screen.
    return RenderTree.empty;
  }

  // OIT pass split: drop leaves not selected by the pass filter.
  if (opts.passFilter !== undefined && !opts.passFilter(state.renderPass)) {
    return RenderTree.empty;
  }

  // Merge geometry-attribute scopes into the leaf — leaf-supplied
  // values win on per-key conflict. This is the Phase-2 contract:
  // VertexAttributes/InstanceAttributes/Index/Mode scope nodes flow
  // through state, and the leaf's own (more specific) entries take
  // precedence. The attribute key sets are structural (plain HashMap
  // merge); per-attribute BufferView avals stay reactive. Index
  // remains aval<BufferView | undefined>.
  const merged = mergeLeafGeometry(leaf, state);

  let effect: Effect = userEffect;
  let pickId: number | undefined;
  // Pick-registration policy:
  //   - state.noEvents is a CONSTANT aval (the common case — `<Sg
  //     NoEvents={true}>` with a static boolean): force-collapse at
  //     compile time. The force is on a constant aval (no upstream
  //     dep, never ticks) — analogous to the state.active.isConstant
  //     fast-path below.
  //   - state.noEvents is dynamic: register unconditionally and carry
  //     `noEvents` on the scope. The dispatcher consults it per-event
  //     (its forces run in event-handler context, where "now" is the
  //     user's tick and AVal.force is permitted by the policy).
  // Pick path selection — chosen at compile-scene time from constant
  // snapshots of `noEvents` and `forcePixelPicking`. Pixel and BVH
  // ray-cast are mutually exclusive: every registered leaf takes one
  // of three paths.
  //
  //   noEvents=const true     → "none"  — not registered. Invisible to
  //                                       picking.
  //   forcePixelPicking       → "pixel" — pick-chain in FS (writes
  //   =const true                         pickId), NOT in BVH.
  //   otherwise (default)     → "bvh"   — pick-chain in FS AND
  //                                       intersectable in BVH (when
  //                                       provided). Ray-cast queries
  //                                       (sceneQuery, fall-through)
  //                                       work as today.
  //
  // The flags must resolve to constants here. Reactive avals are
  // accepted but only the constant branch counts — a non-constant
  // aval defaults to BVH path.
  // AVal.force OK: constant-aval one-shot reads at compile-scene time.
  const noEventsConst = state.noEvents.isConstant && state.noEvents.force();
  const fppConst = state.forcePixelPicking.isConstant && state.forcePixelPicking.force();
  const pickPath: "none" | "pixel" | "bvh" =
    noEventsConst ? "none" :
    fppConst      ? "pixel" :
                    "bvh";
  if (opts.picking !== undefined && pickPath !== "none") {
    const geom = opts.picking.geomHas !== undefined
      ? { has: opts.picking.geomHas, key: opts.picking.geomKey ?? "__user" }
      : defaultGeomHas(merged);
    // Portal leaves (under `<Sg PickContext=…>`) compose the portal
    // final — pick slots carry the sampled source-uv so the resolver
    // can recurse into the offscreen scene. Only attach the sub-
    // context to the scope when the portal final was actually chosen
    // (fallback finals write normal/depth in slots 1-2, which must
    // NOT be decoded as uv).
    const portal = state.pickSubContext !== undefined;
    const composed = composePickChainWithChoiceCached(userEffect, geom.key, geom.has, portal);
    effect = composed.effect;
    const mode = composed.choice.final === "FinalB" ? "B" : "A";
    // The SHARED part of the scope (everything except model/tag) —
    // identical for every row of a whitelisted template, so the fast-
    // row path captures it once as a prototype.
    const sharedScope = {
      handlers: state.handlers,
      cursor: state.cursor,
      pickThrough: state.pickThrough,
      active: state.active,
      view: state.view,
      proj: state.proj,
      pixelSnapRadius: state.pixelSnapRadius,
      pickPriority: state.pickPriority,
      canFocus: state.canFocus,
      pickPath,
      ...(state.intersectable !== undefined && !anchoredIntersectable(state) ? { intersectable: state.intersectable } : {}),
      ...(composed.choice.final === "FinalPortal" && state.pickSubContext !== undefined
        ? { pickSubContext: state.pickSubContext } : {}),
    };
    if (_fastCapture !== undefined) {
      if (composed.choice.final === "FinalPortal") {
        _fastCapture.portal = true;
      } else {
        _fastCapture.noPick = false;
        _fastCapture.proto = sharedScope;
        _fastCapture.mode = mode;
      }
    }
    const pid = opts.picking.registry.acquire({
      ...sharedScope,
      model: state.modelLazy(),
      ...(state.pickTag !== undefined ? { tag: state.pickTag } : {}),
    }, mode);
    pickId = pid;
    own(pid);
    if (opts.picking.onAcquire !== undefined) opts.picking.onAcquire(pid);
  }

  // OIT: append the weighted-blend / A-buffer fragment writer onto the
  // (transparent) leaf's effect. Mirrors aardvark's composeSurface.
  if (opts.composeEffect !== undefined) {
    effect = composeEffectCached(opts.composeEffect, effect);
  }

  // If an `Sg.Instanced` scope is in effect, rewrite the effect via
  // `instanceUniforms` and patch the leaf with per-instance attributes
  // + identity-trafo uniform overrides + an instance-counted draw call.
  let leafForBuild = merged;
  let stateForBuild = state;
  if (state.instancing !== undefined) {
    const parentModel = state.instancingParentModel ?? state.modelLazy();
    const applied = applyInstancing(
      state.instancing, state.modelLazy(), parentModel,
      state.view, state.proj, effect, merged,
    );
    effect = applied.effect;
    leafForBuild = {
      ...merged,
      instanceAttributes: applied.instanceAttributes,
      drawCall: applied.drawCall,
    };
    if (!applied.uniformOverrides.isEmpty) {
      stateForBuild = stateForBuild.pushUniforms(applied.uniformOverrides);
    }
  }
  // Active gating: when state.active is structurally CONSTANT we can
  // collapse at compile time. `false` ⇒ skip the leaf entirely (no
  // RO ever built). `true` ⇒ behave as if there was no Active scope.
  // (This force is not on the live path — `isConstant` avals never
  // re-fire.)
  if (state.active.isConstant) {
    // AVal.force OK: isConstant guard — value is by definition immutable.
    if (!state.active.force()) return RenderTree.empty;
    const obj: RenderObject = buildRenderObject(leafForBuild, stateForBuild, effect, opts, pickId, sgSourceOf(leaf));
    return RenderTree.leaf(obj);
  }

  // Reactive Active: attach the aval to the RO so the runtime gates
  // it in place (heap path skips the draw, legacy path returns 0
  // vertices) WITHOUT removing the RO from the scene. This avoids
  // the pool-churn cycle the old `RenderTree.adaptive(empty/baseTree)`
  // approach caused when a tile's visibility flipped many times per
  // camera move.
  const baseObj: RenderObject = buildRenderObject(leafForBuild, stateForBuild, effect, opts, pickId, sgSourceOf(leaf));
  const obj: RenderObject = { ...baseObj, active: state.active };
  return RenderTree.leaf(obj);
}

// Applicator hoists (scene-templates M2): anything built from a
// SHARED input collapses to one instance via identity memos. A scene
// with 10k leaves referencing one geometry node gets ONE attribute
// provider, one composed OIT effect per user effect, one overridden
// PipelineState per (state, pass) — not 10k of each.
const _attrProviderMemo = new WeakMap<object, IAttributeProvider>();
function attrProviderOf(m: HashMap<string, BufferView>): IAttributeProvider {
  let p = _attrProviderMemo.get(m);
  if (p === undefined) {
    p = AttributeProvider.ofMap(m);
    _attrProviderMemo.set(m, p);
  }
  return p;
}

const _composeEffectMemo = new WeakMap<object, WeakMap<Effect, Effect>>();
function composeEffectCached(fn: (e: Effect) => Effect, e: Effect): Effect {
  let byEffect = _composeEffectMemo.get(fn);
  if (byEffect === undefined) {
    byEffect = new WeakMap();
    _composeEffectMemo.set(fn, byEffect);
  }
  let r = byEffect.get(e);
  if (r === undefined) {
    r = fn(e);
    byEffect.set(e, r);
  }
  return r;
}

const _psOverrideMemo = new WeakMap<object, WeakMap<PipelineState, Map<number, PipelineState>>>();
function pipelineOverrideCached(
  fn: (ps: PipelineState, renderPass: number) => PipelineState,
  ps: PipelineState,
  renderPass: number,
): PipelineState {
  let byPs = _psOverrideMemo.get(fn);
  if (byPs === undefined) {
    byPs = new WeakMap();
    _psOverrideMemo.set(fn, byPs);
  }
  let byPass = byPs.get(ps);
  if (byPass === undefined) {
    byPass = new Map();
    byPs.set(ps, byPass);
  }
  let r = byPass.get(renderPass);
  if (r === undefined) {
    r = fn(ps, renderPass);
    byPass.set(renderPass, r);
  }
  return r;
}

// Provider over `opts.injectUniforms` — memoised per map so every
// leaf shares one instance.
const _injectedProviderMemo = new WeakMap<object, IUniformProvider>();
function getInjectedProvider(m: HashMap<string, aval<unknown>>): IUniformProvider {
  let p = _injectedProviderMemo.get(m);
  if (p === undefined) {
    p = UniformProvider.ofMap(m);
    _injectedProviderMemo.set(m, p);
  }
  return p;
}

// Names supplied via `opts.injectUniforms` — memoised per map so the
// M1 uniform check doesn't rebuild the set for every leaf.
const injectedNamesMemo = new WeakMap<object, ReadonlySet<string>>();
function injectedNames(opts: CompileSceneOptions): ReadonlySet<string> | undefined {
  const m = opts.injectUniforms;
  if (m === undefined) return undefined;
  let s = injectedNamesMemo.get(m);
  if (s === undefined) {
    const names = new Set<string>();
    for (const [k] of m) names.add(k);
    injectedNamesMemo.set(m, names);
    s = names;
  }
  return s;
}

function buildRenderObject(
  leaf: SgLeaf,
  state: TraversalState,
  effect: Effect,
  opts: CompileSceneOptions,
  pickId: number | undefined,
  /** The leaf's stamped call site (the merged leaf above has none). */
  srcLoc: string | undefined,
): RenderObject {
  // M1 (docs/scene-templates.md): name effect uniforms nothing in scope
  // resolves — today they silently read zero at draw time. Deduped per
  // (effect, missing-set); per-leaf cost is a few Set probes.
  warnUnresolvedUniforms(effect, state.uniforms, injectedNames(opts), leaf.instanceAttributes, srcLoc, leaf.storageBuffers);
  // `<Sg Uniform={…}>` scope entries, split into scalars vs textures/
  // samplers — memoised PER CHAIN NODE, extending the parent's cached
  // split (scene-templates M2): leaves reuse ancestor texture/sampler
  // maps + scalar providers by reference; a per-leaf uniform scope
  // costs one provider node reusing the bag's own entry map, never a
  // merged HashMap.
  const { textures, samplers, scalarProvider, scalarCount } = getSplitScopeUniforms(state.uniforms);
  // PickId is a FIRST-CLASS RenderObject field (`ro.pickId`) — the
  // heap writes it inline into the drawHeader, the classic path
  // synthesizes the uniform. It must NOT ride the uniform provider: a
  // unique per-leaf aval/provider measured ~6.5 KB of JS heap PER LEAF
  // at scale (see ~/claude/pickid-inline-plan.md).
  //
  // Provider shadowing order (same as the old overlay-union): scope
  // scalars (inner-most first via the chain) → injected uniforms →
  // state-derived autos. `injectUniforms` must not override scope
  // entries (old code only added missing keys) but MUST shadow the
  // auto-derived names — placing it between chain and state does both.
  const injectedP = opts.injectUniforms !== undefined
    ? getInjectedProvider(opts.injectUniforms)
    : undefined;
  let uniforms: IUniformProvider;
  if (opts.autoUniforms ?? true) {
    let tail: IUniformProvider = state;
    if (injectedP !== undefined) tail = new UnionOf2(injectedP, state);
    uniforms = scalarCount === 0 || scalarProvider === undefined
      ? tail
      : new UnionOf2(scalarProvider, tail);
  } else {
    const scopeOnly = scalarProvider ?? UniformProvider.empty;
    uniforms = injectedP !== undefined ? new UnionOf2(scopeOnly, injectedP) : scopeOnly;
  }
  // Use the `PipelineState` the traversal already derived for this
  // subtree (shared across all leaves under the same render-state
  // scopes); only fall back to deriving here when there isn't one
  // (e.g. `TraversalState.empty` used directly, or a render-state
  // scope cleared it — descendants of such a scope re-derive once
  // each, same as before).
  let pipelineState = state.pipelineState ?? derivePipelineState(state, opts);
  if (opts.pipelineOverride !== undefined) {
    pipelineState = pipelineOverrideCached(opts.pipelineOverride, pipelineState, state.renderPass);
  }

  // RenderObject.indices is `aval<BufferView>` (no undefined). The
  // leaf carries `aval<BufferView | undefined>`; lift to a
  // possibly-absent indices field here. We treat
  // "constantly undefined" as no indices; everything else stays
  // reactive (an aval that flips between undefined and a real view
  // is not yet supported by RenderObject — the runtime would have to
  // re-prepare for index format changes; we narrow by mapping the
  // undefined case to a "draw nothing"-style sentinel only if needed).
  // (`debugName` is RenderObject's from the wombat.rendering after 0.25.18;
  // an older one, still in this package's range, ignores it)
  const obj: RenderObject & { readonly debugName?: string } = {
    effect,
    // named by wombat.rendering when the leaf cannot be drawn (e.g. its
    // shader reads an attribute it does not have)
    debugName: leafDebugName(srcLoc, effect),
    ...(pickId !== undefined ? { pickId } : {}),
    pipelineState,
    vertexAttributes: attrProviderOf(leaf.vertexAttributes),
    ...(leaf.instanceAttributes !== undefined
      ? { instanceAttributes: attrProviderOf(leaf.instanceAttributes) }
      : {}),
    uniforms,
    textures,
    samplers,
    // Leaf-own storage stays `storageBuffers` (heap-disqualifying);
    // scene-level injections (the OIT node pool) ride `injectedStorage`,
    // which the heap binds at bucket level instead.
    ...(leaf.storageBuffers !== undefined ? { storageBuffers: leaf.storageBuffers } : {}),
    ...(opts.injectStorage !== undefined ? { injectedStorage: opts.injectStorage } : {}),
    ...(leaf.indices !== undefined ? { indices: leaf.indices } : {}),
    drawCall: leaf.drawCall,
    // GPU transform propagation: hand the heap the Model ancestor chain so it
    // composes per-RO Model on the GPU (a shared root trafo over N descendants
    // stays O(1) on the CPU). The legacy path ignores this and uses the eager
    // `ModelTrafo` uniform instead.
    // (Under a Billboard / PixelScale scope the chain holds only the trafos
    // inside the scope, and the leaf's trafos are rules over their product:
    // no chain for the heap to compose into a `Model` nobody reads.)
    ...(state.modelChain.length > 0 && state.anchor === undefined ? { modelChain: state.modelChain } : {}),
    // Route any derived-mode rule the traversal accumulated onto the
    // RO so the heap path picks it up. The heap runtime evaluates the
    // rule's CPU closure (or runs the GPU kernel if the rule carries
    // a `gpu` spec) per RO each frame the rule's inputs are dirty.
    ...((state.cullModeRule !== undefined
      || state.frontFaceRule !== undefined
      || state.modeRule !== undefined
      || state.depthTestRule !== undefined
      || state.depthMaskRule !== undefined)
      ? {
          modeRules: {
            ...(state.cullModeRule  !== undefined ? { cull:          state.cullModeRule  } : {}),
            ...(state.frontFaceRule !== undefined ? { frontFace:     state.frontFaceRule } : {}),
            ...(state.modeRule      !== undefined ? { topology:      state.modeRule      } : {}),
            ...(state.depthTestRule !== undefined ? { depthCompare:  state.depthTestRule } : {}),
            ...(state.depthMaskRule !== undefined ? { depthWrite:    state.depthMaskRule } : {}),
          },
        }
      : {}),
  };
  return obj;
}

/**
 * Merge state's geometry-attribute scopes into the leaf — leaf-
 * supplied values win on per-key conflict for vertex / instance
 * attributes, and on whole-value override for index. The attribute
 * key sets are structural (plain HashMap merge); inner per-attribute
 * BufferView avals stay reactive. Index remains aval<BufferView |
 * undefined>.
 */
function mergeLeafGeometry(leaf: SgLeaf, state: TraversalState): SgLeaf {
  // Hoist: when no geometry scope contributes anything, the leaf passes
  // through UNCHANGED — preserving its identity so every downstream
  // per-map memo (attribute providers, pick geometry keys) collapses
  // across all occurrences of a shared leaf (one provider for all
  // cylinders, not one per cylinder).
  if (state.vertexAttributes.count === 0
    && state.instanceAttributes.count === 0
    && (leaf.indices !== undefined || state.index === undefined)) {
    return leaf;
  }
  const vertex: HashMap<string, BufferView> = (() => {
    if (state.vertexAttributes.count === 0) return leaf.vertexAttributes;
    let m = state.vertexAttributes;
    for (const [k, v] of leaf.vertexAttributes) m = m.add(k, v);
    return m;
  })();

  let instance: HashMap<string, BufferView> | undefined;
  if (leaf.instanceAttributes !== undefined) {
    if (state.instanceAttributes.count === 0) {
      instance = leaf.instanceAttributes;
    } else {
      let m = state.instanceAttributes;
      for (const [k, v] of leaf.instanceAttributes) m = m.add(k, v);
      instance = m;
    }
  } else if (state.instanceAttributes.count > 0) {
    instance = state.instanceAttributes;
  }

  // Index: leaf-supplied wins; otherwise use scope.
  const indices: BufferView | undefined =
    leaf.indices !== undefined ? leaf.indices : state.index;

  return {
    kind: "Leaf",
    vertexAttributes: vertex,
    ...(instance !== undefined ? { instanceAttributes: instance } : {}),
    indices,
    drawCall: leaf.drawCall,
    ...(leaf.storageBuffers !== undefined ? { storageBuffers: leaf.storageBuffers } : {}),
  };
}

// Default sampler — linear/linear/mip-linear/repeat. Shared across
// every Sg leaf that doesn't declare its own samplers. Cached so the
// runtime's value-equality keyed sampler cache collapses to one
// GPUSampler.
const _defaultSampler = ISamplerImpl.fromDescriptor({
  magFilter: "linear", minFilter: "linear", mipmapFilter: "linear",
  addressModeU: "repeat", addressModeV: "repeat",
});
const _defaultSamplerAval = AVal.constant(_defaultSampler);

/**
 * Split texture-valued uniforms out of the merged uniform map. The
 * Sg API treats textures as ordinary uniforms whose value happens to
 * be an `ITexture`; the rendering runtime needs them on separate
 * `textures` / `samplers` maps (paired by name per the
 * `legaliseTypes` IR pass — `Sampler X` binding + `Texture X_view`).
 *
 * We bind the texture aval under both `name` and `${name}_view` so
 * `prepareRenderObject` finds the binding whichever name the iface
 * uses, and supply a shared default sampler under `name`. URL-deferred
 * `ITexture` values pass through `resolveTextureAval` so they start
 * out as a checker placeholder until the fetch completes.
 *
 * Why force here: a structural one-shot read at compile-scene time —
 * we need to know each uniform's *shape* (texture vs scalar) to lay
 * out the RenderObject. The force fires once per leaf during
 * lowering; the render walk never reaches it. Same category as the
 * pass-bucketing static forces above.
 */
function splitTexturesFromUniforms(
  merged: HashMap<string, aval<unknown>>,
): {
  uniforms: HashMap<string, aval<unknown>>;
  textures: HashMap<string, aval<ITexture>>;
  samplers: HashMap<string, aval<ISampler>>;
} {
  let outU = HashMap.empty<string, aval<unknown>>();
  let outT = HashMap.empty<string, aval<ITexture>>();
  let outS = HashMap.empty<string, aval<ISampler>>();
  for (const [k, v] of merged) {
    // §7 derived-uniform rules pass straight through (they're not avals — no `.force()`);
    // the heap renderer routes them to the compute pre-pass.
    if (isDerivedRule(v)) { outU = outU.add(k, v as unknown as aval<unknown>); continue; }
    // Why force here: structural classification at compile-scene time.
    const current = v.force();
    if (isITexture(current)) {
      const texAval = resolveTextureAval(v as aval<ITexture>);
      outT = outT.add(k, texAval).add(`${k}_view`, texAval);
      outS = outS.add(k, _defaultSamplerAval);
    } else {
      outU = outU.add(k, v);
    }
  }
  return { uniforms: outU, textures: outT, samplers: outS };
}

// Memoise the texture/sampler/scalar classification PER CHAIN NODE and
// extend the parent's cached result incrementally (scene-templates M2):
// a leaf-level `<Sg.Uniform>` scope with two scalar entries reuses the
// parent's texture/sampler maps by REFERENCE (no per-leaf empty maps)
// and composes its scalar provider as `own → parent` without ever
// materializing a merged HashMap. Classification forces each entry
// once per SCOPE, not once per leaf.
interface SplitUniforms {
  readonly textures: HashMap<string, aval<ITexture>>;
  readonly samplers: HashMap<string, aval<ISampler>>;
  /** Chain-shaped scalar provider (own-first shadowing), or undefined
   *  when no scalars exist anywhere on the chain. */
  readonly scalarProvider?: IUniformProvider | undefined;
  /** Total scalar entries on the chain (fast emptiness check). */
  readonly scalarCount: number;
}
const _emptySplit: SplitUniforms = {
  textures: HashMap.empty<string, aval<ITexture>>(),
  samplers: HashMap.empty<string, aval<ISampler>>(),
  scalarCount: 0,
};
const _splitScopeUniformsCache = new WeakMap<UniformScopeChain, SplitUniforms>();
function getSplitScopeUniforms(chain: UniformScopeChain): SplitUniforms {
  const cached = _splitScopeUniformsCache.get(chain);
  if (cached !== undefined) return cached;
  let r: SplitUniforms;
  const parent = chain.parent !== undefined ? getSplitScopeUniforms(chain.parent) : _emptySplit;
  if (chain.entries.count === 0) {
    r = parent;
  } else {
    const own = splitTexturesFromUniforms(chain.entries);
    const textures = own.textures.count === 0
      ? parent.textures
      : mergeMaps(parent.textures, own.textures);
    const samplers = own.samplers.count === 0
      ? parent.samplers
      : mergeMaps(parent.samplers, own.samplers);
    let scalarProvider: IUniformProvider | undefined;
    if (own.uniforms.count === 0) scalarProvider = parent.scalarProvider;
    else {
      const ownP = UniformProvider.ofMap(own.uniforms);
      scalarProvider = parent.scalarProvider === undefined ? ownP : new UnionOf2(ownP, parent.scalarProvider);
    }
    r = { textures, samplers, scalarProvider, scalarCount: parent.scalarCount + own.uniforms.count };
  }
  _splitScopeUniformsCache.set(chain, r);
  return r;
}

function mergeMaps<V>(outer: HashMap<string, V>, inner: HashMap<string, V>): HashMap<string, V> {
  if (outer.count === 0) return inner;
  let m = outer;
  for (const [k, v] of inner) m = m.add(k, v);
  return m;
}

/** Two-provider union without the general variadic machinery. */
class UnionOf2 implements IUniformProvider {
  constructor(
    private readonly a: IUniformProvider,
    private readonly b: IUniformProvider,
  ) {}
  tryGet(name: string): aval<unknown> | undefined {
    return this.a.tryGet(name) ?? this.b.tryGet(name);
  }
  /** A rule either side has for the name (see `TraversalState.tryGetRule`). */
  tryGetRule(name: string): unknown {
    return this.a.tryGetRule?.(name) ?? this.b.tryGetRule?.(name);
  }
  *names(): Iterable<string> {
    yield* this.a.names();
    yield* this.b.names();
  }
}

// ---------------------------------------------------------------------------
// Pipeline state — derived from TraversalState's render-state scopes.
//
// All Phase-1 scopes (DepthTest/Mask/Bias/Clamp, CullMode, FrontFace,
// FillMode, Multisample, BlendConstant, ColorMask, StencilMode) are
// declared as `aval<…>` for parity with Aardvark.Dom. PipelineState
// itself is a static value on RenderObject — the runtime caches
// pipelines by it. We `force` the avals once at compile time. For
// dynamic state changes, swap the subtree via `Sg.adaptive` so a new
// RenderObject (with fresh PipelineState) is produced. (See
// docs/FUTURE.md: "reactive PipelineState".)
// ---------------------------------------------------------------------------

const defaultRasterizer: PlainRasterizerState = {
  topology: "triangle-list",
  cullMode: "none",
  frontFace: "ccw",
};

function fillModeWarning(): void { /* no-op stub; logged-once below */ }
let warnedNonFillFillMode = false;
let warnedDepthClamp = false;
let warnedBlendConstant = false;

function topologyForMode(mode: ModeValue, fill: "fill" | "line" | "point"): Topology {
  // FillMode "fill" leaves topology to the leaf-supplied Mode scope.
  // FillMode "line" / "point" overrides topology to a wireframe-ish
  // approximation (WebGPU has no real polygonMode). DOC: limitation.
  if (fill === "line") {
    if (!warnedNonFillFillMode) {
      console.warn("[wombat.dom] FillMode='line' approximated by topology='line-list' — true polygon-mode wireframe is not exposed by WebGPU.");
      warnedNonFillFillMode = true; fillModeWarning();
    }
    return "line-list";
  }
  if (fill === "point") {
    if (!warnedNonFillFillMode) {
      console.warn("[wombat.dom] FillMode='point' approximated by topology='point-list'.");
      warnedNonFillFillMode = true;
    }
    return "point-list";
  }
  return mode;
}

function maskBits(mask: ColorMaskValue): number {
  let bits = 0;
  if (mask.r) bits |= 1;
  if (mask.g) bits |= 2;
  if (mask.b) bits |= 4;
  if (mask.a) bits |= 8;
  return bits;
}

function blendStateWithMask(b: BlendState, mask: ColorMaskValue | undefined): BlendState {
  if (mask === undefined) return b;
  return {
    ...(b.color !== undefined ? { color: b.color } : {}),
    ...(b.alpha !== undefined ? { alpha: b.alpha } : {}),
    writeMask: AVal.constant(maskBits(mask)),
  };
}

function defaultBlendForMask(mask: ColorMaskValue): BlendState {
  // No blending, just channel mask. Mirrors WebGPU's "passthrough".
  return {
    color: {
      operation: AVal.constant<GPUBlendOperation>("add"),
      srcFactor: AVal.constant<GPUBlendFactor>("one"),
      dstFactor: AVal.constant<GPUBlendFactor>("zero"),
    },
    alpha: {
      operation: AVal.constant<GPUBlendOperation>("add"),
      srcFactor: AVal.constant<GPUBlendFactor>("one"),
      dstFactor: AVal.constant<GPUBlendFactor>("zero"),
    },
    writeMask: AVal.constant(maskBits(mask)),
  };
}

function derivePipelineState(state: TraversalState, opts: CompileSceneOptions): PipelineState {
  const baseRast = opts.rasterizer ?? defaultRasterizer;

  // Topology = mode + fillMode (combine reactively). Calls
  // `topologyForMode` per evaluation so the FillMode warning still
  // triggers, but only as a side effect of the aval map.
  const topology: aval<Topology> = AVal.zip(state.mode, state.fillMode).map((m, f) =>
    topologyForMode(m, f),
  );

  // depthBias: state.depthBias (if present) is the source of truth;
  // otherwise fall back to the static base rasterizer's depthBias.
  // Use the namespace form `AVal.map(fn, src)` so the adaptive memo
  // plugin recognises this as a combinator call (it can't infer kind
  // from `state.depthBias` — that's a property access, opaque to the
  // plugin's lightweight scanner — but it does know `AVal.map`).
  const baseDepthBias = baseRast.depthBias;
  const _depthBiasSrc = state.depthBias;
  const depthBiasAval = _depthBiasSrc !== undefined
    ? AVal.map(_depthBiasSrc, (b: DepthBiasState | undefined) => b)
    : (baseDepthBias !== undefined ? AVal.constant<DepthBiasState | undefined>(baseDepthBias) : undefined);

  const rasterizer: RasterizerState = {
    topology,
    cullMode: state.cullMode,
    frontFace: state.frontFace,
    ...(depthBiasAval !== undefined ? { depthBias: depthBiasAval } : {}),
  };

  // ColorMask + BlendMode → blends aval. We construct the entire
  // blends HashMap reactively from state.colorMask (and the static
  // state.blendMode if present); per-entry BlendState fields stay
  // aval-typed.
  let blends: aval<HashMap<string, BlendState>> | undefined;
  const blendModeStatic = state.blendMode;
  const _colorMaskSrc = state.colorMask;
  if (blendModeStatic !== undefined || _colorMaskSrc !== undefined) {
    blends = AVal.map(_colorMaskSrc, (masks: HashMap<string, ColorMaskValue>) => {
      let m = HashMap.empty<string, BlendState>();
      if (blendModeStatic !== undefined) {
        m = m.add("Colors", blendStateWithMask(blendModeStatic, masks.tryFind("Colors")));
      }
      for (const [k, v] of masks) {
        if (m.tryFind(k) === undefined) m = m.add(k, defaultBlendForMask(v));
      }
      return m;
    });
    // If neither blendMode nor any colorMask entries, this evaluates
    // to an empty HashMap — fine to leave on PipelineState; the
    // prepared-RO snapshots empty as no-blend.
  }

  // Stencil: state.stencilMode is `aval<StencilModeValue> | undefined`.
  // The shape carries all fields in one aval; we lift each field.
  let stencil: StencilState | undefined;
  const sm = state.stencilMode;
  if (sm !== undefined) {
    stencil = {
      enabled: sm.map(v => v.enabled),
      reference: sm.map(v => v.reference),
      readMask: sm.map(v => v.readMask),
      writeMask: sm.map(v => v.writeMask),
      front: {
        compare:     sm.map(v => v.front.compare),
        failOp:      sm.map(v => v.front.fail),
        depthFailOp: sm.map(v => v.front.depthFail),
        passOp:      sm.map(v => v.front.pass),
      },
      back: {
        compare:     sm.map(v => v.back.compare),
        failOp:      sm.map(v => v.back.fail),
        depthFailOp: sm.map(v => v.back.depthFail),
        passOp:      sm.map(v => v.back.pass),
      },
    };
  }

  // Phase 1's compile-time warnings for DepthClamp / BlendConstant
  // were dropped when PipelineState became fully reactive: we no
  // longer force these avals at compile time, so the warning would
  // now fire lazily on first frame-eval rather than at scope entry.
  // Per-field status:
  //
  //   * BlendConstant — wired through to `pass.setBlendConstant` in
  //     `preparedRenderObject.record` when `PipelineState.blendConstant`
  //     is present (per-frame, no pipeline rebuild).
  //   * DepthClamp — folded into `DepthState.clamp` and consumed by
  //     `buildPipelineForSnap` via `primitive.unclippedDepth`. Falls
  //     back to "no-op" silently when the WebGPU adapter doesn't
  //     advertise the `unclippedDepth` feature; the pipeline compile
  //     itself surfaces the error in that case.
  void warnedDepthClamp; void warnedBlendConstant;

  const depth: DepthState = {
    write: state.depthMask,
    compare: state.depthTest,
    clamp: state.depthClamp,
  };

  const ps: PipelineState = {
    rasterizer,
    depth,
    ...(blends !== undefined ? { blends } : {}),
    ...(stencil !== undefined ? { stencil } : {}),
    ...(state.blendConstant !== undefined ? { blendConstant: state.blendConstant } : {}),
  };
  return ps;
}

// ---------------------------------------------------------------------------
// Default geomHas — pick-chain dependency probe over leaf attributes
// ---------------------------------------------------------------------------

function defaultGeomHas(leaf: SgLeaf): { has: (semantic: string) => boolean; key: string } {
  // Why: `BufferView` doesn't currently carry an explicit `semantic`
  // — wombat.dom binds vertex / instance attributes by their map
  // key directly to the shader's input by NAME (`Positions`,
  // `Normals`, ...), and that name is also what the pick chooser
  // queries via `effectDependencies`. So for v1 we treat the
  // attribute KEY as the semantic. If we ever introduce a separate
  // `semantic` on `BufferView`, fold it in here.
  //
  // Pick-chain composition is a STATIC operation baked into the
  // RenderObject's effect at compile time. The attribute key set is
  // now structural (plain HashMap), so we just enumerate it directly.
  const set = new Set<string>();
  for (const [k] of leaf.vertexAttributes) set.add(k);
  if (leaf.instanceAttributes !== undefined) {
    for (const [k] of leaf.instanceAttributes) set.add(k);
  }
  const key = [...set].sort().join("|");
  return { has: (sem) => set.has(sem), key };
}

// Avoid unused-import warning while ASet is reserved for the
// UnorderedGroup path's type inference.
void ASet;
void Trafo3d;
