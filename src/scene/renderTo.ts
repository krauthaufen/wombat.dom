// Scene-level offscreen rendering — Aardvark.Dom's
// `IRuntime.RenderTo` / `RenderToPickable` ported (RenderTo.fs,
// commits 0e9d698 / 3844127).
//
//   renderSceneTo(runtime, device, scene, opts)
//     → offscreen textures for an SgNode scene. The color / depth
//       attachments come back as `AdaptiveResource<ITexture>`; pulling
//       one during an outer frame runs the inner render task first, so
//       compositing an offscreen scene is just "bind the texture on a
//       downstream leaf". All post passes (blur / AO / warp /
//       composite) build on this.
//
//   renderToPickable(runtime, device, scene, opts)
//     → the same through a `PickProducer`: the offscreen pass carries
//       the pickId attachment, and the result additionally exposes
//       `pick: IRenderPickContext` — the recursion handle that lets
//       Sg.onClick etc. work INSIDE the offscreen scene when its color
//       texture is composited onto host geometry (see
//       `picking/pickContext.ts` and the `PickContext` scene
//       attribute).
//
// Lifetime: the returned textures are ref-counted AdaptiveResources, and
// the count is the target's whole lifetime: the first acquire allocates
// the FBO and compiles the scene's render task (with the pick artifacts
// and pick ids), the last release disposes all of it. A target that is
// not acquired holds no task and draws nothing. `dispose()` ends the
// target for good, regardless of outstanding texture refs.

import { LoweringScope } from "./lifetime.js";
import { AbstractVal, AVal, HashMap, type AdaptiveToken, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V2i, V4f } from "@aardworx/wombat.base";
import {
  AdaptiveResource,
  ITexture,
  type ClearValues,
  type Effect,
  type FramebufferSignature,
  type IFramebuffer,
} from "@aardworx/wombat.rendering/core";
import {
  allocateFramebuffer,
  createFramebufferSignature,
  type HeapStorage,
  type Runtime,
} from "@aardworx/wombat.rendering";

import { compileScene } from "./compile.js";
import { sniffViewProj } from "./renderControl.js";
import type { SgNode } from "./sg.js";
import { TraversalState } from "./traversalState.js";
import type { OitMode } from "./transparency.js";
import { globalTime } from "./ambient.js";
import { arbitratePick, resolveThroughPortals } from "./picking/pickArbitrate.js";
import type { IRenderPickContext, PortalPickHit } from "./picking/pickContext.js";
import { createPickProducer, type PickProducer } from "./picking/pickProducer.js";
import { PickRegistry } from "./picking/registry.js";

// ---------------------------------------------------------------------------
// Options / results
// ---------------------------------------------------------------------------

export interface RenderSceneToOptions {
  /** Offscreen render-target size (device pixels). */
  readonly size: aval<{ readonly width: number; readonly height: number }>;
  /** View trafo. Falls back to the scene's outermost `<Sg View=…>`,
   *  then identity. Required in spirit for `renderToPickable` — the
   *  pick unprojection is meaningless without a real camera. */
  readonly view?: aval<Trafo3d>;
  readonly proj?: aval<Trafo3d>;
  /** Color format of the offscreen target. Default `"rgba8unorm"`. */
  readonly format?: GPUTextureFormat;
  /** Depth format. Default `"depth24plus"`; `null` for no depth. */
  readonly depthFormat?: GPUTextureFormat | null;
  readonly sampleCount?: number;
  /** Color-attachment name. Default `"Colors"` (the wombat.shader
   *  convention — user fragment outputs are named `Colors`). */
  readonly colorAttachmentName?: string;
  /** Clear values; color / depth (and pickId, when pickable) defaults
   *  are injected exactly like RenderControl's. */
  readonly clear?: ClearValues;
  readonly defaultEffect?: Effect;
  /** Order-independent transparency for `Sg.transparent` subtrees. */
  readonly transparency?: boolean | OitMode;
  /** Per-frame clock threaded into the traversal state; defaults to
   *  the ambient RenderControl clock. */
  readonly time?: aval<number>;
  /** Extra usage flags for the color attachments, ORed on top of
   *  RENDER_ATTACHMENT | TEXTURE_BINDING. A screen-space pass run over
   *  this target needs `COPY_SRC | COPY_DST` — the canvas attachment
   *  has them, an offscreen one does not. */
  readonly extraUsage?: GPUTextureUsageFlags;
  /** Additional colour attachments, by name and format.
   *
   *  For a scene whose fragments carry a SECOND quantity the frame needs
   *  — the way a point cloud's splat passes need each point's exact
   *  sub-pixel centre, which the 1px rasterisation has already thrown
   *  away by the time any screen-space pass runs.
   *
   *  A separate attachment rather than a spare channel of the pick
   *  G-buffer ON PURPOSE: the pick slots mean what picking says they
   *  mean, and borrowing one would trade a rendering feature against
   *  hit-testing. The original Blazor point renderer carries exactly
   *  this as its own `Center` target.
   *
   *  An effect that does not write the attachment leaves it at its
   *  clear value, so adding one changes nothing for scenes that ignore
   *  it. Retrieve them with `colorTexture(name)`. */
  readonly extraColors?: Readonly<Record<string, GPUTextureFormat>>;
  readonly label?: string;
  /** The heap arena the scene's draws allocate in (`createHeapStorage`).
   *  Targets given the same one store what their scenes share once: two
   *  cameras on one scene upload its geometry once. Default: an arena of
   *  the target's own. Not used with `transparency`. */
  readonly heapStorage?: HeapStorage;
}

export interface RenderSceneToResult {
  readonly signature: FramebufferSignature;
  readonly size: aval<{ readonly width: number; readonly height: number }>;
  /** The offscreen framebuffer AFTER this frame's inner render. */
  readonly framebuffer: AdaptiveResource<IFramebuffer>;
  /** Named color attachment (default: the main color). Acquiring it
   *  activates the whole offscreen pipeline. */
  color(name?: string): AdaptiveResource<ITexture>;
  /** Depth attachment (throws when the target has no depth). */
  depthStencil(): AdaptiveResource<ITexture>;
  dispose(): void;
}

export interface RenderToPickableResult extends RenderSceneToResult {
  /** The pick half — recursion handle + camera avals + registry. */
  readonly pick: IRenderPickContext;
  /**
   * The single-sample rgba32float pick attachment — doubles as a free
   * G-buffer: slot 0 pickId, slot 1 oct24 view-space normal, slot 2
   * NDC depth (Mode-A pixels; cleared pixels are 0). Sample with
   * `textureLoad` (unfilterable float). Pull it AFTER this frame's
   * `framebuffer` so the inner render has run. While the target is not
   * acquired there is none: a read then gives a single empty texel.
   */
  readonly pickTexture: aval<GPUTexture>;
}

// ---------------------------------------------------------------------------
// TaskFramebuffer — an AdaptiveResource<IFramebuffer> that runs a
// render callback on compute. The dom-side twin of wombat.rendering's
// `RenderToFramebuffer`, but task-based: the inner IRenderTask encodes
// and submits its own passes, so no RenderContext.encoder threading is
// needed. Queue order stays correct — the inner submission lands
// before the outer frame's encoder is finished and submitted.
// ---------------------------------------------------------------------------

/** What draws into the target while it is acquired. */
interface TargetPass {
  run(token: AdaptiveToken): void;
  dispose(): void;
}

class TaskFramebuffer<P extends TargetPass = TargetPass> extends AdaptiveResource<IFramebuffer> {
  private _pass: P | undefined;
  private _ended = false;

  constructor(
    private readonly fbo: AdaptiveResource<IFramebuffer>,
    /** Compiles the pass: called by the first acquire, and by each first acquire after a last release. */
    private readonly start: () => P,
    /** Told when the pass comes and goes. */
    private readonly changed: () => void = () => { /* nothing else follows the pass */ },
  ) { super(); }

  /** The pass, while the target is acquired. */
  get pass(): P | undefined { return this._pass; }

  protected override create(): void {
    this.fbo.acquire();
    if (!this._ended) this.setPass(this.start());
  }
  protected override destroy(): void {
    this.setPass(undefined);
    this.fbo.release();
  }

  /** Ends the target for good: the pass goes now, and no acquire starts another. */
  end(): void {
    this._ended = true;
    this.setPass(undefined);
  }

  private setPass(pass: P | undefined): void {
    const old = this._pass;
    if (old === pass) return;
    this._pass = pass;
    old?.dispose();
    // (what was handed out belongs to the pass that is gone: the next read computes again)
    this.outOfDate = true;
    this.changed();
  }

  /** How many times this target has actually rendered.
   *
   *  The framebuffer VALUE is the same object every frame, so nothing
   *  downstream can tell a frame that re-rendered from one that was
   *  served from the cache. That matters to any consumer whose work is
   *  destructive — a screen-space pass that writes over the colour
   *  attachment compounds if it runs twice on one render, and the
   *  result is the image smearing while the camera stands still. Such
   *  a consumer compares this between evaluations and does nothing
   *  when it has not moved.
   */
  renders = 0;

  override compute(token: AdaptiveToken): IFramebuffer {
    const fb = this.fbo.getValue(token);
    if (this._pass !== undefined) {
      this._pass.run(token);
      this.renders++;
    }
    return fb;
  }
}

/** The pick texture of whichever producer the target has right now. */
class CurrentPickTexture extends AbstractVal<GPUTexture> {
  private _idle: GPUTexture | undefined;
  constructor(private readonly device: GPUDevice, private readonly producer: () => PickProducer | undefined) { super(); }
  changed(): void { this.outOfDate = true; }
  /** Frees the stand-in below. */
  end(): void { this._idle?.destroy(); this._idle = undefined; this.outOfDate = true; }
  override compute(token: AdaptiveToken): GPUTexture {
    const p = this.producer();
    if (p !== undefined) return p.readbackPickTexture.getValue(token);
    // Not acquired: there is no pick texture. A reader that only looks at
    // what it was given (a scene classifying its uniforms does, before it
    // acquires them) gets one texel that says "nothing here".
    return this._idle ??= this.device.createTexture({
      label: "renderToPickable.pickTexture.idle",
      size: { width: 1, height: 1 },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
  }
}


// An extra colour attachment that nothing clears keeps LAST FRAME's
// contents (loadOp defaults to "load"), and a consumer then reads a
// centre for a point that is no longer there. Default every extra to
// transparent black, while leaving any clear the caller gave alone.
function withExtraClears(
  clear: ClearValues | undefined,
  extras: Readonly<Record<string, GPUTextureFormat>> | undefined,
): ClearValues | undefined {
  const names = Object.keys(extras ?? {});
  if (names.length === 0) return clear;
  let colors = clear?.colors ?? HashMap.empty<string, V4f>();
  for (const n of names) if (!colors.containsKey(n)) colors = colors.add(n, new V4f(0, 0, 0, 0));
  return { ...(clear ?? {}), colors } as ClearValues;
}

function textureAccessors(
  base: AdaptiveResource<IFramebuffer>,
  signature: FramebufferSignature,
  defaultColorName: string,
): Pick<RenderSceneToResult, "color" | "depthStencil"> {
  return {
    color(name?: string): AdaptiveResource<ITexture> {
      const n = name ?? defaultColorName;
      return base.derive<ITexture>((fb) => {
        const tex = fb.colorTextures?.tryFind(n);
        if (tex === undefined) {
          throw new Error(`renderSceneTo.color: framebuffer has no color attachment "${n}"`);
        }
        return ITexture.fromGPU(tex);
      });
    },
    depthStencil(): AdaptiveResource<ITexture> {
      return base.derive<ITexture>((fb) => {
        if (fb.depthStencilTexture === undefined) {
          throw new Error("renderSceneTo.depthStencil: framebuffer has no depth-stencil attachment");
        }
        return ITexture.fromGPU(fb.depthStencilTexture);
      });
    },
  };
}

function resolveCamera(
  scene: SgNode,
  opts: RenderSceneToOptions,
  what: string,
): { view: aval<Trafo3d>; proj: aval<Trafo3d> } {
  const sniffed = sniffViewProj(scene);
  const view = opts.view ?? sniffed.view;
  const proj = opts.proj ?? sniffed.proj;
  if (view === undefined || proj === undefined) {
    console.warn(`${what}: no ${view === undefined ? "View" : "Proj"} provided (prop or outermost scene scope); defaulting to identity.`);
  }
  return {
    view: view ?? AVal.constant(Trafo3d.identity),
    proj: proj ?? AVal.constant(Trafo3d.identity),
  };
}

// ---------------------------------------------------------------------------
// renderSceneTo — non-pick offscreen primitive
// ---------------------------------------------------------------------------

export function renderSceneTo(
  runtime: Runtime,
  device: GPUDevice,
  scene: SgNode,
  opts: RenderSceneToOptions,
): RenderSceneToResult {
  const colorName = opts.colorAttachmentName ?? "Colors";
  const format = opts.format ?? "rgba8unorm";
  const depthFormat = opts.depthFormat === undefined ? "depth24plus" : opts.depthFormat;
  const signature = createFramebufferSignature({
    colors: { [colorName]: format, ...(opts.extraColors ?? {}) },
    ...(depthFormat !== null ? { depthStencil: { format: depthFormat } } : {}),
    ...(opts.sampleCount !== undefined ? { sampleCount: opts.sampleCount } : {}),
  });
  const fbo = allocateFramebuffer(device, signature, opts.size, {
    ...(opts.label !== undefined ? { labelPrefix: opts.label } : {}),
    ...(opts.extraUsage !== undefined ? { extraUsage: opts.extraUsage } : {}),
  });

  const { view, proj } = resolveCamera(scene, opts, "renderSceneTo");
  const initial = TraversalState.empty
    .withViewport(opts.size)
    .withCamera(view, proj)
    .withTime(opts.time ?? globalTime());

  const sceneClear = withExtraClears(opts.clear, opts.extraColors);
  const base = new TaskFramebuffer(fbo, () => {
    const life = new LoweringScope();
    const task = runtime.compile(signature, compileScene(scene, {
      lifetime: life,
      initialState: initial,
      ...(opts.defaultEffect !== undefined ? { defaultEffect: opts.defaultEffect } : {}),
      ...(sceneClear !== undefined ? { clear: sceneClear } : {}),
    }), opts.heapStorage !== undefined ? { heapStorage: opts.heapStorage } : {});
    return {
      run: (token) => task.run(fbo.getValue(token), token),
      dispose: () => { task.dispose(); life.dispose(); },
    };
  });

  return {
    signature,
    size: opts.size,
    framebuffer: base,
    ...textureAccessors(base, signature, colorName),
    dispose(): void { base.end(); },
  };
}

// ---------------------------------------------------------------------------
// renderToPickable — the same through a PickProducer
// ---------------------------------------------------------------------------

export function renderToPickable(
  runtime: Runtime,
  device: GPUDevice,
  scene: SgNode,
  opts: RenderSceneToOptions,
): RenderToPickableResult {
  const colorName = opts.colorAttachmentName ?? "Colors";
  const format = opts.format ?? "rgba8unorm";
  const depthFormat = opts.depthFormat === undefined ? "depth24plus" : opts.depthFormat;
  const baseSignature = createFramebufferSignature({
    colors: { [colorName]: format, ...(opts.extraColors ?? {}) },
    ...(depthFormat !== null ? { depthStencil: { format: depthFormat } } : {}),
    ...(opts.sampleCount !== undefined ? { sampleCount: opts.sampleCount } : {}),
  });
  const fbo = allocateFramebuffer(device, baseSignature, opts.size, {
    labelPrefix: opts.label ?? "renderToPickable",
    ...(opts.extraUsage !== undefined ? { extraUsage: opts.extraUsage } : {}),
  });

  const { view, proj } = resolveCamera(scene, opts, "renderToPickable");
  const pickClear = withExtraClears(opts.clear, opts.extraColors);

  // The PickProducer wraps the offscreen target exactly like it wraps
  // the canvas attachment in RenderControl — the "target" here is the
  // base FBO; the producer adds the pickId attachment on top. One is made
  // each time the target is acquired; the pick-id space is the target's
  // own, so the handle given out below stays the same across them.
  const registry = new PickRegistry();
  const pickTexture = new CurrentPickTexture(device, () => base.pass);
  const base: TaskFramebuffer<PickProducer> = new TaskFramebuffer<PickProducer>(fbo, () => createPickProducer(runtime, device, {
    framebuffer: fbo,
    size: opts.size,
    signature: baseSignature,
  }, scene, {
    view, proj,
    time: opts.time ?? globalTime(),
    ...(opts.transparency !== undefined ? { transparency: opts.transparency } : {}),
    ...(opts.defaultEffect !== undefined ? { defaultEffect: opts.defaultEffect } : {}),
    ...(pickClear !== undefined ? { clear: pickClear } : {}),
    colorAttachmentName: colorName,
    registry,
    ...(opts.heapStorage !== undefined ? { heapStorage: opts.heapStorage } : {}),
  }), () => pickTexture.changed());

  const pick: IRenderPickContext = {
    size: opts.size,
    view, proj,
    registry,
    async pickAt(x: number, y: number): Promise<PortalPickHit | undefined> {
      // (a target nobody draws has nothing under the pointer)
      const producer = base.pass;
      if (producer === undefined) return undefined;
      const result = await producer.pickPixel(x, y, false);
      if (base.pass !== producer) return undefined;
      // AVal.force OK: pick-time snapshot — "now" is the caller's tick
      // (same policy as the dispatcher's resolve).
      const v = AVal.force(view);
      const p = AVal.force(proj);
      const sz = AVal.force(opts.size);
      const viewportSize = new V2i(sz.width, sz.height);
      // Arbitrate in THIS scene, then recurse — the inner scene may
      // itself contain portals (arbitrary nesting, F# parity).
      const hit = await resolveThroughPortals(
        arbitratePick(result, { devX: x, devY: y }, registry, v, p, viewportSize),
      );
      if (hit === undefined || base.pass !== producer) return undefined;
      return { hit, registry: hit.registry ?? registry };
    },
  };

  return {
    signature: baseSignature,
    size: opts.size,
    framebuffer: base,
    ...textureAccessors(base, baseSignature, colorName),
    pick,
    pickTexture,
    dispose(): void { base.end(); pickTexture.end(); },
  };
}
