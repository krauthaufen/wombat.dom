// Scene templates — the staging compiler's front half (M0/M1 of
// docs/scene-templates.md).
//
// `stageNode` walks an SgNode spine and splits it into:
//   - a structural KEY covering everything static: node kinds, uniform
//     names, effect ids, handler kinds, constant scope values, leaf
//     attribute name sets, nesting;
//   - a HOLES array holding everything per-instance: avals, closures,
//     BufferViews, dynamic children.
//
// Identical source locations produce identical keys, so the registry
// hash-conses them into shared `SceneTemplate`s. The sharing ratio
// (instances / templates) is the signal that drives M2 (template-based
// lowering); `templateStats()` exposes it.
//
// M1: `validateTemplateEffect` checks — once per (template, effect) —
// that every uniform the effect's IR declares is resolvable from the
// template's uniform scopes, the traversal's auto-injected names, or a
// caller-supplied allowlist, and `console.warn`s the difference. Today
// a misspelled uniform silently renders wrong; this names it.
//
// Constant folding rule: an aval with `isConstant` whose value is a
// primitive is folded into the KEY (so `PickPriority 1` scopes share);
// everything else stays a hole. Identity, not value, is what keys
// non-constant avals — two distinct cvals never merge (same rule as
// the heap dedup pools).

import type {
  SgNode, UniformBag, EventHandlers,
} from "./sg.js";
import type { aval } from "@aardworx/wombat.adaptive";
import type { Effect } from "@aardworx/wombat.shader";
import type { BufferView } from "@aardworx/wombat.rendering";
import { AVal, HashMap } from "@aardworx/wombat.adaptive";
import { materializeRowSg } from "./sg.js";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface SceneTemplate {
  /** Registry-assigned id, stable within a session. */
  readonly id: number;
  /** Structural key this template was interned under. */
  readonly key: string;
  /** Number of holes an instance of this template carries. */
  readonly holeCount: number;
  /** Uniform names provided by Uniform scopes on the spine (static bags). */
  readonly providedUniforms: ReadonlySet<string>;
  /** name → hole index of the providing (innermost) Uniform-scope value.
   *  The plan's slot table (instance-tables M2) resolves through this. */
  readonly uniformHoles: ReadonlyMap<string, number>;
  /** True when the spine carries a Dynamic (amap) uniform bag — such
   *  subtrees are not row-lowerable (their key set is reactive). */
  readonly hasDynamicUniforms: boolean;
  /** A View or Proj scope stands inside the shape: its leaf is drawn under
   *  that camera, not its parent's, so it lowers classically — a row reads
   *  its view and projection from the group's state. */
  readonly hasCamera: boolean;
  /** Hole indices of Trafo scope values BEFORE any Instanced scope
   *  (outer→inner order) — compose over the parent's model. */
  readonly preTrafoHoles: ReadonlyArray<number>;
  /** Hole indices of Trafo scope values AFTER the innermost Instanced
   *  scope — compose over identity (pushInstancing resets model). */
  readonly postTrafoHoles: ReadonlyArray<number>;
  /** True when the spine contains an Instanced scope. */
  readonly hasInstancing: boolean;
  /** Hole indices of generic scope values (render state, pick flags, …):
   *  a row does not carry them, it draws with its set's template, so a
   *  set takes only children holding the same values there. */
  readonly scopeHoles: ReadonlyArray<number>;
  /** effect.id of the innermost Shader scope ON the spine (per-item
   *  effect application — usually hoistable), or undefined. */
  readonly spineEffectId: string | undefined;
  /**
   * Fast-row construction metadata (the runtime half of M3): hole
   * indices BY ROLE for the whitelisted spine shape (uniform scopes /
   * PickTag / Trafo / attribute-instancing / folded scopes / leaf).
   * Present only when EVERY per-row piece a lowered leaf needs can be
   * reconstructed from (plan, holes) — anything else (per-row
   * handlers, holed scope values, nested groups, trafo-instancing,
   * storage buffers) leaves it undefined and rows lower classically.
   */
  readonly fastRow: FastRowInfo | undefined;
  /** Instances staged against this template (stats). */
  instances: number;
}

export interface FastRowInfo {
  /** PickTag value hole, if the spine carries one. */
  readonly tagHole: number | undefined;
  /** Instanced count hole (adaptive counts only — a folded constant
   *  count disables fastRow instead). */
  readonly countHole: number | undefined;
  /** Instanced per-name attribute view holes. */
  readonly instanceAttrHoles: ReadonlyArray<{ readonly name: string; readonly hole: number }>;
  /** Leaf vertex-attribute view holes. */
  readonly vertexAttrHoles: ReadonlyArray<{ readonly name: string; readonly hole: number }>;
  /** Leaf index-view hole, if indexed. */
  readonly indexHole: number | undefined;
  /** Leaf drawCall hole (object-valued avals never fold). */
  readonly drawCallHole: number | undefined;
  /** `Active` flag holes on the spine, outer → inner (split rows: an
   *  item's on/off switch is the row's own flag). */
  readonly activeHoles: ReadonlyArray<number>;
}

export interface StagedNode {
  readonly template: SceneTemplate;
  readonly holes: ReadonlyArray<unknown>;
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

const registry = new Map<string, SceneTemplate>();
let nextId = 0;

export interface TemplateStats {
  readonly templates: number;
  readonly instances: number;
  /** instances / templates — the sharing ratio. */
  readonly ratio: number;
  readonly top: ReadonlyArray<{ id: number; instances: number; holes: number; key: string }>;
}

export function templateStats(topN: number = 10): TemplateStats {
  let instances = 0;
  const all: SceneTemplate[] = [];
  for (const t of registry.values()) { instances += t.instances; all.push(t); }
  all.sort((a, b) => b.instances - a.instances);
  return {
    templates: registry.size,
    instances,
    ratio: registry.size === 0 ? 0 : instances / registry.size,
    top: all.slice(0, topN).map((t) => ({
      id: t.id, instances: t.instances, holes: t.holeCount,
      key: t.key.length > 160 ? t.key.slice(0, 157) + "..." : t.key,
    })),
  };
}

/** Test hook — forget every template and validation memo. */
export function resetTemplates(): void {
  registry.clear();
  validated.clear();
  nextId = 0;
}

// ---------------------------------------------------------------------------
// Key building
// ---------------------------------------------------------------------------

function isAvalLike(v: unknown): v is aval<unknown> {
  return typeof v === "object" && v !== null
    && typeof (v as { getValue?: unknown }).getValue === "function"
    && "isConstant" in (v as object);
}

/**
 * Encode a scope VALUE into the key, or record it as a hole.
 * Constant-primitive avals and bare primitives fold into the key;
 * plain JSON-able objects (BlendState-style config records) fold via
 * a stable stringify; anything else (non-constant avals, functions,
 * class instances) becomes a hole.
 */
function encodeValue(v: unknown, holes: unknown[], parts: string[]): void {
  if (isAvalLike(v)) {
    if (v.isConstant) {
      // AVal.force OK: isConstant — immutable by definition.
      const c = AVal.force(v);
      if (typeof c === "number" || typeof c === "boolean" || typeof c === "string") {
        parts.push(`c:${String(c)}`);
        return;
      }
    }
    parts.push("?");
    holes.push(v);
    return;
  }
  switch (typeof v) {
    case "number": case "boolean": case "string":
      parts.push(`v:${String(v)}`);
      return;
    case "undefined":
      parts.push("u");
      return;
    case "object": {
      if (v === null) { parts.push("n"); return; }
      const s = stableStringify(v);
      if (s !== undefined) { parts.push(`j:${s}`); return; }
      parts.push("?");
      holes.push(v);
      return;
    }
    default:
      parts.push("?");
      holes.push(v);
      return;
  }
}

/** JSON-stringify with sorted keys; `undefined` when the value holds
 *  anything non-plain (function, aval, class instance, cycle). */
function stableStringify(v: unknown): string | undefined {
  try {
    const seen = new Set<object>();
    const enc = (x: unknown): string => {
      if (x === null) return "null";
      switch (typeof x) {
        case "number": case "boolean": return String(x);
        case "string": return JSON.stringify(x);
        case "undefined": return "undefined";
        case "object": break;
        default: throw new Error("non-plain");
      }
      const o = x as object;
      if (seen.has(o)) throw new Error("cycle");
      if (isAvalLike(o)) throw new Error("non-plain");
      const proto = Object.getPrototypeOf(o);
      if (Array.isArray(o)) {
        seen.add(o);
        const r = `[${o.map(enc).join(",")}]`;
        seen.delete(o);
        return r;
      }
      if (proto !== Object.prototype && proto !== null) throw new Error("non-plain");
      seen.add(o);
      const keys = Object.keys(o).sort();
      const r = `{${keys.map((k) => `${k}:${enc((o as Record<string, unknown>)[k])}`).join(",")}}`;
      seen.delete(o);
      return r;
    };
    return enc(v);
  } catch {
    return undefined;
  }
}

function sortedNames<V>(m: HashMap<string, V>): string[] {
  const names: string[] = [];
  for (const [k] of m) names.push(k);
  names.sort();
  return names;
}

function encodeHandlerBag(h: EventHandlers, holes: unknown[], parts: string[]): void {
  for (const phase of ["capture", "bubble"] as const) {
    const bag = h[phase];
    if (bag === undefined) continue;
    const kinds = Object.keys(bag).sort();
    for (const k of kinds) {
      parts.push(`${phase}:${k}?`);
      holes.push((bag as Record<string, unknown>)[k]);
    }
  }
}

function encodeUniformBag(out: WalkOut, bag: UniformBag, parts: string[]): void {
  const { holes, provided, uniformHoles } = out;
  if (bag.kind === "Static") {
    parts.push("Us(");
    for (const name of sortedNames(bag.entries)) {
      provided.add(name);
      parts.push(name);
      // NB: value avals hole by IDENTITY even when constant — a folded
      // uniform VALUE would merge leaves that legitimately differ.
      parts.push("?");
      // walk is outer→inner, so a later (deeper) scope overwrites —
      // matching the traversal's inner-wins shadowing.
      uniformHoles.set(name, holes.length);
      holes.push(bag.entries.tryFind(name));
    }
    parts.push(")");
  } else {
    parts.push("Ud?");
    out.hasDynamicUniforms = true;
    holes.push(bag.entries);
  }
}

// ---------------------------------------------------------------------------
// The walker
// ---------------------------------------------------------------------------

interface WalkOut {
  readonly parts: string[];
  readonly holes: unknown[];
  readonly provided: Set<string>;
  readonly uniformHoles: Map<string, number>;
  hasDynamicUniforms: boolean;
  hasCamera: boolean;
  readonly preTrafoHoles: number[];
  readonly postTrafoHoles: number[];
  hasInstancing: boolean;
  readonly scopeHoles: number[];
  spineEffectId: string | undefined;
  // fast-row role tracking (see FastRowInfo)
  fastRowSafe: boolean;
  frTagHole: number | undefined;
  frCountHole: number | undefined;
  frInstanceAttrHoles: { name: string; hole: number }[];
  frVertexAttrHoles: { name: string; hole: number }[];
  frIndexHole: number | undefined;
  frDrawCallHole: number | undefined;
  frActiveHoles: number[];
}

function walk(node: SgNode, out: WalkOut): void {
  const { parts, holes } = out;
  switch (node.kind) {
    case "Empty":
      parts.push("E");
      return;
    case "Leaf": {
      parts.push("L(va:");
      for (const n of sortedNames(node.vertexAttributes)) {
        parts.push(n + "?");
        out.frVertexAttrHoles.push({ name: n, hole: holes.length });
        holes.push(node.vertexAttributes.tryFind(n) as BufferView);
      }
      if (node.instanceAttributes !== undefined) {
        // Leaf-own instance attributes merge with the Instanced
        // scope's in the classic lowering — reconstruction doesn't
        // model the merge, so such leaves stay classic.
        out.fastRowSafe = false;
        parts.push(";ia:");
        for (const n of sortedNames(node.instanceAttributes)) {
          parts.push(n + "?");
          holes.push(node.instanceAttributes.tryFind(n));
        }
      }
      if (node.indices !== undefined) {
        parts.push(";ix?");
        out.frIndexHole = holes.length;
        holes.push(node.indices);
      }
      if (node.storageBuffers !== undefined) {
        out.fastRowSafe = false;
        parts.push(";sb:");
        for (const n of sortedNames(node.storageBuffers)) {
          parts.push(n + "?");
          holes.push(node.storageBuffers.tryFind(n));
        }
      }
      parts.push(";dc");
      {
        const before = holes.length;
        encodeValue(node.drawCall, holes, parts);
        if (holes.length > before) out.frDrawCallHole = before;
        else out.fastRowSafe = false; // folded drawCall (never happens for object avals)
      }
      parts.push(")");
      return;
    }
    case "Group": case "UnorderedGroup": {
      const children = node.children;
      // Constant collections inline their children into the key — the
      // common `sg { op; op; child }` output is a constant group.
      if (children.isConstant) {
        // AVal.force OK: isConstant collection content.
        const content = AVal.force(children.content as aval<Iterable<SgNode>>);
        const arr = [...content];
        parts.push(`${node.kind === "Group" ? "G" : "UG"}${arr.length}(`);
        for (const c of arr) walk(c, out);
        parts.push(")");
      } else {
        parts.push(node.kind === "Group" ? "G?" : "UG?");
        holes.push(children);
      }
      out.fastRowSafe = false; // nested collections are multi-leaf
      return;
    }
    case "AdaptiveGroup":
      parts.push("A?");
      holes.push(node.child);
      out.fastRowSafe = false;
      return;
    case "Delay":
      parts.push("D?");
      holes.push(node.create);
      out.fastRowSafe = false;
      return;
    case "Row":
      // A pre-staged row nested inside a LARGER staged shape (not the
      // fast path — that consumes `node.staged` directly): stage its
      // materialized subtree in place.
      walk(materializeRowSg(node), out);
      return;
    case "Shader":
      // effect.id is a build-time stable template hash — static.
      parts.push(`S(${node.effect.id})`);
      out.spineEffectId = node.effect.id;
      walk(node.child, out);
      return;
    case "Uniform":
      encodeUniformBag(out, node.bag, parts);
      walk(node.child, out);
      return;
    case "On":
      // Per-row handlers change the pick scope per row — the capture-
      // based fast path shares ONE scope prototype, so stay classic.
      out.fastRowSafe = false;
      parts.push("On(");
      encodeHandlerBag(node.handlers, holes, parts);
      parts.push(")");
      walk(node.child, out);
      return;
    case "Trafo": {
      parts.push("T");
      const v = node.value;
      const bucket = out.hasInstancing ? out.postTrafoHoles : out.preTrafoHoles;
      if (Array.isArray(v)) {
        parts.push(`[${v.length}]`);
        for (const e of v) { parts.push("?"); bucket.push(holes.length); holes.push(e); }
      } else {
        // Trafo3d instances and avals are per-instance values.
        parts.push("?");
        bucket.push(holes.length);
        holes.push(v);
      }
      walk(node.child, out);
      return;
    }
    case "Active": {
      // The flag is a per-row value. Only a plain on/off scope (lowered
      // as a state push: `eager: true`, not in idle time — what split rows
      // build) is something the fast path reproduces; the other modes
      // lower to an adaptive or guarded subtree, never a row.
      const plain = node.eager === true && node.idle === false;
      parts.push(plain ? "Act(" : `Act[${String(node.eager)}|${String(node.idle)}](`);
      out.frActiveHoles.push(holes.length);
      holes.push(node.active);
      if (!plain) out.fastRowSafe = false;
      parts.push(")");
      walk(node.child, out);
      return;
    }
    case "PickTag":
      // ALWAYS a hole — tags are per-row keys (often small ints);
      // folding them into the key would explode one template per row.
      parts.push("PT?");
      out.frTagHole = out.holes.length;
      out.holes.push((node as { value: unknown }).value);
      walk((node as { child: SgNode }).child, out);
      return;
    case "Instanced": {
      out.hasInstancing = true;
      parts.push("I(");
      {
        const before = holes.length;
        encodeValue(node.count, holes, parts);
        if (holes.length > before) out.frCountHole = before;
        else out.fastRowSafe = false; // folded constant count — classic
      }
      if (node.trafos !== undefined) {
        // trafo-instancing pre-merges CPU-side per row — classic only.
        out.fastRowSafe = false;
        parts.push(";tr?"); holes.push(node.trafos);
      }
      parts.push(";at:");
      for (const n of sortedNames(node.attributes)) {
        parts.push(n + "?");
        out.frInstanceAttrHoles.push({ name: n, hole: holes.length });
        holes.push(node.attributes.tryFind(n));
      }
      parts.push(")");
      walk(node.child, out);
      return;
    }
    default: {
      // Every remaining kind is a single-value scope over `child`:
      // Active, View, Proj, Cursor, PickThrough, Intersectable,
      // PixelSnapRadius, PickPriority, render-state scopes, pick
      // scopes, Index, Mode, VertexAttributes, InstanceAttributes, …
      // Encode kind + each non-child own property generically.
      const rec = node as unknown as Record<string, unknown>;
      if (node.kind === "View" || node.kind === "Proj") { out.hasCamera = true; out.fastRowSafe = false; }
      // (a Billboard / PixelScale scope: the leaf's trafos are rules over the anchor — classic)
      if (node.kind === "Anchor") out.fastRowSafe = false;
      parts.push(`${node.kind}(`);
      const keys = Object.keys(rec).filter((k) => k !== "kind" && k !== "child").sort();
      const holesBefore = holes.length;
      for (const k of keys) {
        if (k === "attributes" || k === "index") {
          // VertexAttributes / InstanceAttributes scopes & Index override.
          const v = rec[k];
          if (v instanceof HashMap) {
            parts.push(`${k}:`);
            for (const n of sortedNames(v as HashMap<string, unknown>)) {
              parts.push(n + "?");
              holes.push((v as HashMap<string, unknown>).tryFind(n));
            }
            continue;
          }
        }
        parts.push(k + "=");
        const valueHolesBefore = holes.length;
        encodeValue(rec[k], holes, parts);
        for (let i = valueHolesBefore; i < holes.length; i++) out.scopeHoles.push(i);
      }
      // A HOLED value on a generic scope (Active, render-state, pick
      // flags, View/Proj, …) varies per row in ways the capture-based
      // fast path can't model — folded (constant) values are fine.
      if (holes.length > holesBefore) out.fastRowSafe = false;
      parts.push(")");
      const child = (node as unknown as { child?: SgNode }).child;
      if (child !== undefined) walk(child, out);
      return;
    }
  }
}

/**
 * Stage a node: split static structure from holes and intern the
 * structure. Two nodes produced by the same source location (same
 * shape, same static values) share one `SceneTemplate`.
 */
export function stageNode(node: SgNode): StagedNode {
  const out: WalkOut = {
    parts: [], holes: [], provided: new Set(), uniformHoles: new Map(),
    hasDynamicUniforms: false, hasCamera: false, preTrafoHoles: [], postTrafoHoles: [],
    hasInstancing: false, scopeHoles: [], spineEffectId: undefined,
    fastRowSafe: true, frTagHole: undefined, frCountHole: undefined,
    frInstanceAttrHoles: [], frVertexAttrHoles: [],
    frIndexHole: undefined, frDrawCallHole: undefined, frActiveHoles: [],
  };
  walk(node, out);
  const key = out.parts.join("\u0000");
  let t = registry.get(key);
  if (t === undefined) {
    t = {
      id: nextId++,
      key,
      holeCount: out.holes.length,
      providedUniforms: out.provided,
      uniformHoles: out.uniformHoles,
      hasDynamicUniforms: out.hasDynamicUniforms,
      hasCamera: out.hasCamera,
      preTrafoHoles: out.preTrafoHoles,
      postTrafoHoles: out.postTrafoHoles,
      hasInstancing: out.hasInstancing,
      scopeHoles: out.scopeHoles,
      spineEffectId: out.spineEffectId,
      fastRow:
        out.fastRowSafe && !out.hasDynamicUniforms && out.frDrawCallHole !== undefined
          ? {
              tagHole: out.frTagHole,
              countHole: out.frCountHole,
              instanceAttrHoles: out.frInstanceAttrHoles,
              vertexAttrHoles: out.frVertexAttrHoles,
              indexHole: out.frIndexHole,
              drawCallHole: out.frDrawCallHole,
              activeHoles: out.frActiveHoles,
            }
          : undefined,
      instances: 0,
    };
    registry.set(key, t);
  }
  t.instances++;
  // (a copy of exact size: the list grown by `push` keeps spare room, and a
  // row holds its holes for its lifetime)
  return { template: t, holes: out.holes.slice() };
}

// ---------------------------------------------------------------------------
// M1 — template × effect validation
// ---------------------------------------------------------------------------

/** Names `TraversalState.tryFindUniform` derives without any scope. */
const AUTO_UNIFORMS: ReadonlySet<string> = new Set([
  "ModelTrafo", "ViewTrafo", "ProjTrafo",
  "ModelViewTrafo", "ViewProjTrafo", "ModelViewProjTrafo",
  "ModelTrafoInv", "ViewTrafoInv", "ProjTrafoInv",
  "ModelViewTrafoInv", "ViewProjTrafoInv", "ModelViewProjTrafoInv",
  "NormalMatrix", "CameraLocation", "LightLocation", "ViewLightLocation", "ViewportSize",
  // First-class / injected by the render control & picking infra.
  "PickId", "ViewportSizePx",
]);

/** Uniform names an Effect's stage IR declares (pre-compile). */
export function effectUniformNames(effect: Effect): ReadonlySet<string> {
  const names = new Set<string>();
  // Defensive: substituted/synthetic effects (tests, wrappers) may not
  // carry full stage IR — no names means no warnings, never a throw.
  if (!Array.isArray(effect.stages)) return names;
  // Collect uniforms actually READ (`ReadInput` with scope "Uniform")
  // rather than the stage's declaration list — module-level shader
  // files declare every uniform their file mentions, so decls
  // over-approximate what a given entry uses. Generic structural walk:
  // robust to IR node shapes without enumerating them.
  const scan = (x: unknown): void => {
    if (x === null || typeof x !== "object") return;
    if (Array.isArray(x)) { for (const e of x) scan(e); return; }
    const o = x as Record<string, unknown>;
    if (o["kind"] === "ReadInput" && o["scope"] === "Uniform" && typeof o["name"] === "string") {
      names.add(o["name"] as string);
    }
    for (const k of Object.keys(o)) scan(o[k]);
  };
  for (const st of effect.stages) {
    const values = st?.template?.values;
    if (!Array.isArray(values)) continue;
    for (const v of values) {
      if (v.kind === "Function" || v.kind === "Entry" || v.kind === "Constant") scan(v);
    }
  }
  // Uniforms bound ON the effect (aval holes) are self-provided —
  // they never need a scope provider.
  for (const st of effect.stages) {
    const holes = (st as { avalHoles?: Record<string, unknown> }).avalHoles;
    if (holes !== undefined) for (const n of Object.keys(holes)) names.delete(n);
  }
  return names;
}

const validated = new Set<string>();

const effectNamesMemo = new Map<string, ReadonlySet<string>>();

/** `effectUniformNames` once per effect id: a plan is computed per parent
 *  scope, so a collection whose children each hold their own scopes would
 *  otherwise walk the effect's whole IR once per child. */
export function effectUniformNamesMemo(effect: Effect): ReadonlySet<string> {
  let names = effectNamesMemo.get(effect.id);
  if (names === undefined) {
    names = effectUniformNames(effect);
    effectNamesMemo.set(effect.id, names);
  }
  return names;
}

/** The entry points of `effect`'s stages (`["vsMain", "fsMain"]`). */
export function effectEntryNames(effect: Effect): string[] {
  return Array.isArray(effect.stages)
    ? effect.stages.flatMap((st) => {
        const vs = (st as { template?: { values?: readonly { kind: string; entry?: { name?: string } }[] } }).template?.values;
        return Array.isArray(vs) ? vs.filter((v) => v.kind === "Entry").map((v) => v.entry?.name ?? "?") : [];
      })
    : [];
}

const leafNames = new Map<string, string>();
/**
 * A leaf's `RenderObject.debugName`: its stamped call site (when there
 * is one) and its effect's entry points — what a message about a draw
 * that cannot be drawn names. One string per (site, effect), shared by
 * all its leaves.
 */
export function leafDebugName(srcLoc: string | undefined, effect: Effect): string {
  const key = `${srcLoc ?? ""}|${effect.id}`;
  let n = leafNames.get(key);
  if (n === undefined) {
    const entries = effectEntryNames(effect);
    n = `${srcLoc !== undefined ? `leaf at ${srcLoc}` : "a leaf"} (effect ${entries.length > 0 ? entries.join("+") : effect.id})`;
    leafNames.set(key, n);
  }
  return n;
}

/**
 * Leaf-lowering hook (M1 wiring): warn about effect uniforms that
 * neither the accumulated uniform scopes, the auto-injected set, nor
 * `extraProvided` resolve. Deduped on (effect, missing-set) so a
 * 10k-leaf subtree warns once. Cost per leaf: one memoized name-set
 * lookup + a few Set probes.
 */
export function warnUnresolvedUniforms(
  effect: Effect,
  scopeUniforms: { tryFind(name: string): unknown },
  extraProvided?: ReadonlySet<string>,
  /** Per-leaf instance attributes — the instancing rewrite feeds these
   *  names from vertex inputs, so their uniform decls are satisfied. */
  instanceProvided?: { tryFind(name: string): unknown },
  /** Stamped call site (`sgSourceOf`) — named in the warning. */
  srcLoc?: string,
  /** Per-leaf storage buffers — the effect reads them like uniforms. */
  storageProvided?: { tryFind(name: string): unknown },
): void {
  let missing: string[] | undefined;
  for (const name of effectUniformNamesMemo(effect)) {
    if (AUTO_UNIFORMS.has(name)) continue;
    if (scopeUniforms.tryFind(name) !== undefined) continue;
    if (extraProvided !== undefined && extraProvided.has(name)) continue;
    if (instanceProvided !== undefined && instanceProvided.tryFind(name) !== undefined) continue;
    if (storageProvided !== undefined && storageProvided.tryFind(name) !== undefined) continue;
    (missing ??= []).push(name);
  }
  if (missing === undefined) return;
  const key = `${effect.id}|${missing.join(",")}`;
  if (validated.has(key)) return;
  validated.add(key);
  const entries = effectEntryNames(effect);
  const at = srcLoc !== undefined ? ` at ${srcLoc}` : "";
  console.warn(
    `[wombat.dom] effect ${effect.id} [${entries.join("+")}]${at}: uniforms with no provider in scope: ` +
    `${missing.join(", ")} — they will read as zero/defaults at draw time.`,
  );
}

/**
 * Warn — once per (template, effect) — about uniforms the effect
 * declares that neither the template's Uniform scopes, the traversal's
 * auto-injected set, nor `extraProvided` can resolve. Purely
 * diagnostic; returns the missing names for tests.
 */
export function validateTemplateEffect(
  staged: StagedNode,
  effect: Effect,
  extraProvided?: Iterable<string>,
): string[] {
  const memoKey = `${staged.template.id}|${effect.id}`;
  if (validated.has(memoKey)) return [];
  validated.add(memoKey);
  const extra = extraProvided !== undefined ? new Set(extraProvided) : undefined;
  const missing: string[] = [];
  for (const name of effectUniformNamesMemo(effect)) {
    if (staged.template.providedUniforms.has(name)) continue;
    if (AUTO_UNIFORMS.has(name)) continue;
    if (extra !== undefined && extra.has(name)) continue;
    missing.push(name);
  }
  if (missing.length > 0) {
    console.warn(
      `[wombat.dom] scene template #${staged.template.id}: effect ${effect.id} ` +
      `declares uniforms with no provider on this subtree: ${missing.join(", ")}. ` +
      `They will read as zero/defaults at draw time.`,
    );
  }
  return missing;
}

// ---------------------------------------------------------------------------
// Source locations (M3 front-end). The Fable plugin wraps every `Sg.*`
// call site in `withSgSource(value, "File.fs:line")`; TS/JSX consumers
// can call it by hand. Locations are pure METADATA: they never enter
// template keys (the same shape built at two sites still shares one
// template) — they exist so efficiency reports can name the call site
// that pays a cost.
// ---------------------------------------------------------------------------

/**
 * Tag `value` with a source location. Nodes are stamped directly
 * (first stamp wins — the innermost construct that CREATED the node);
 * functions (scene ops `node => node`, curried constructors) are
 * wrapped so the value they eventually produce gets stamped instead.
 * Anything else passes through untouched. Never throws.
 */
export function withSgSource<T>(value: T, loc: string): T {
  if (typeof value === "function") {
    const f = value as unknown as (...args: unknown[]) => unknown;
    return ((...args: unknown[]) =>
      withSgSource(f(...args), loc)) as unknown as T;
  }
  if (value !== null && typeof value === "object") {
    const n = value as { srcLoc?: string };
    if (n.srcLoc === undefined) n.srcLoc = loc;
  }
  return value;
}

/** The stamped source location of a node, if any. */
export function sgSourceOf(node: unknown): string | undefined {
  return node !== null && typeof node === "object"
    ? (node as { srcLoc?: string }).srcLoc
    : undefined;
}

// ---------------------------------------------------------------------------
// Efficiency accounting (quantified — see the design rule: a warning
// without counts is noise; only aggregate numbers above thresholds are
// ever reported, and at most once per burst).
// ---------------------------------------------------------------------------

export type RowBailReason =
  | "dynamic-uniform-bag"
  | "camera-scope-in-row"
  | "anchored-scope"
  | "mixed-plan-group"
  | "auto-uniforms-off"
  | "multi-leaf-subtree"
  | "per-leaf-effect-scope"
  | "staging-failed";

/** Cap on distinct call-site locations tracked per reason — the report
 *  names the TOP sites; an unbounded map would let a pathological scene
 *  (unique locations per item) grow accounting state without limit. */
const MAX_SOURCES = 16;

interface BailStat {
  count: number;
  sameEffectId: string | undefined;
  mixed: boolean;
  sources: Map<string, number> | undefined;
  /** True when locations beyond `MAX_SOURCES` were dropped. */
  sourcesTruncated: boolean;
}

const _rowBails = new Map<RowBailReason, BailStat>();
let _rowsLowered = 0;

/** Measured on TileRenderer @5k (2026-07-17): per-row overhead of the
 *  classic path vs row lowering, bytes. Used ONLY for impact estimates
 *  in reports — never for behavior. */
const CLASSIC_OVERHEAD_BYTES = 700;

export function recordRowLowered(): void {
  _rowsLowered++;
}

export function recordRowBail(
  reason: RowBailReason,
  effectId?: string,
  srcLoc?: string,
): void {
  let s = _rowBails.get(reason);
  if (s === undefined) {
    s = {
      count: 0, sameEffectId: effectId, mixed: false,
      sources: undefined, sourcesTruncated: false,
    };
    _rowBails.set(reason, s);
  }
  s.count++;
  if (effectId !== undefined && s.sameEffectId !== effectId) s.mixed = true;
  if (srcLoc !== undefined) {
    if (s.sources === undefined) s.sources = new Map();
    const n = s.sources.get(srcLoc);
    if (n !== undefined) s.sources.set(srcLoc, n + 1);
    else if (s.sources.size < MAX_SOURCES) s.sources.set(srcLoc, 1);
    else s.sourcesTruncated = true;
  }
  scheduleEfficiencyReport();
}

export interface EfficiencyReport {
  readonly rowsLowered: number;
  readonly bails: ReadonlyArray<{
    reason: RowBailReason;
    count: number;
    /** Estimated avoidable bytes (count × measured classic overhead). */
    estBytes: number;
    hint: string;
    /** Call sites that hit this reason (source-tagged nodes only;
     *  the Fable plugin stamps `File.fs:line`), heaviest first. */
    sources: ReadonlyArray<{ loc: string; count: number }>;
  }>;
  /** Template-explosion suspects: templates with ≥2 instances are
   *  healthy; a burst of single-instance templates is the smell. */
  readonly singleInstanceTemplates: number;
  readonly templates: number;
  readonly instances: number;
}

const HINTS: Record<RowBailReason, string> = {
  "dynamic-uniform-bag": "an amap-backed Sg.Uniform prevents row lowering — use per-key avals in a static bag if the key set is fixed",
  "mixed-plan-group": "children with a second template/effect in one collection lower classically — split the collection per shape (v1: one row set per group)",
  "auto-uniforms-off": "autoUniforms:false disables the derivations rows rely on",
  "camera-scope-in-row": "a Sg.View / Sg.Proj inside each child — put the camera ONCE above the collection, or accept the classic lowering",
  "anchored-scope": "a Billboard / PixelScale scope around or inside each child — its leaves take their trafos from rules over the anchor and lower classically",
  "multi-leaf-subtree": "children lowering to several leaves aren't rows — split the collection so each child is one leaf",
  "per-leaf-effect-scope": "Sg.Effect applied per child — apply it ONCE above the collection",
  "staging-failed": "staging threw (internal — please report)",
};

export function sceneEfficiency(): EfficiencyReport {
  let single = 0, templates = 0, instances = 0;
  for (const t of registry.values()) {
    templates++;
    instances += t.instances;
    if (t.instances === 1) single++;
  }
  const bails = [..._rowBails.entries()]
    .map(([reason, s]) => ({
      reason,
      count: s.count,
      estBytes: s.count * CLASSIC_OVERHEAD_BYTES,
      hint: reason === "per-leaf-effect-scope" && !s.mixed && s.sameEffectId !== undefined
        ? `${HINTS[reason]} (all ${s.count} use the SAME effect ${s.sameEffectId})`
        : HINTS[reason],
      sources: s.sources === undefined
        ? []
        : [...s.sources.entries()]
            .map(([loc, count]) => ({ loc, count }))
            .sort((a, b) => b.count - a.count),
    }))
    .sort((a, b) => b.count - a.count);
  return { rowsLowered: _rowsLowered, bails, singleInstanceTemplates: single, templates, instances };
}

/** Test hook. */
export function resetEfficiency(): void {
  _rowBails.clear();
  _rowsLowered = 0;
  if (_reportTimer !== undefined) {
    clearTimeout(_reportTimer);
    _reportTimer = undefined;
  }
  _reported.clear();
}

// Report policy: ONE console line per quiet-period burst, only when a
// single reason crosses BOTH thresholds (instances AND estimated MB) —
// three inefficient objects stay silent forever; five thousand speak
// once, with numbers.
const REPORT_MIN_COUNT = 500;
const REPORT_MIN_BYTES = 1 << 20;
let _reportTimer: ReturnType<typeof setTimeout> | undefined;
const _reported = new Set<string>();

function scheduleEfficiencyReport(): void {
  if (_reportTimer !== undefined) return;
  _reportTimer = setTimeout(() => {
    _reportTimer = undefined;
    const r = sceneEfficiency();
    for (const b of r.bails) {
      if (b.count < REPORT_MIN_COUNT || b.estBytes < REPORT_MIN_BYTES) continue;
      const key = `${b.reason}|${Math.log2(b.count) | 0}`;
      if (_reported.has(key)) continue;
      _reported.add(key);
      const sites = b.sources.length === 0
        ? ""
        : ` — at ${b.sources.slice(0, 3)
            .map((s) => `${s.loc} ×${s.count}`).join(", ")}`;
      console.warn(
        `[wombat.dom] ${b.count} scene items lowered on the classic path ` +
        `(~${(b.estBytes / 1048576).toFixed(1)} MB avoidable): ${b.hint}${sites}`,
      );
    }
  }, 1000);
}
