// @aardworx/wombat.dom/scene — adaptive 3D scene-graph layer.
//
// M2 surface:
//   - SgNode tagged-union data model
//   - immutable TraversalState with composition-by-attribute rules
//   - pure visitors over the static tree
//   - `Sg.*` constructors (data-only; no GPU)
//
// Importing from `@aardworx/wombat.dom/scene` is what pulls in
// wombat.rendering / wombat.shader / wombat.base via type-level
// dependencies declared as optional peer-deps. The DOM core
// (`@aardworx/wombat.dom`) does NOT load these modules — only
// consumers who actually import from `/scene` pay for them.

export type {
  SgNode,
  SgEmpty,
  SgGroup,
  SgUnorderedGroup,
  SgAdaptiveGroup,
  SgLeaf,
  SgTrafo,
  SgShader,
  SgUniform,
  SgBlendMode,
  SgCursor,
  SgPickThrough,
  SgOn,
  SgActive,
  SgView,
  SgProj,
  SgDelay,
  EventHandlers,
  SceneEventHandler,
  TrafoValue,
  UniformBag,
} from "./sg.js";

export {
  TraversalState,
  composeTrafoValue,
  composeModel,
} from "./traversalState.js";

export type { SceneScope } from "./lifetime.js";

export {
  forEachLeaf,
  collectLeaves,
  countLeaves,
} from "./visit.js";

export { Sg, collectSgChildren, depthByProjection, type SgScopeProps, type ActiveOptions } from "./constructors.js";
export type { DepthCompareByProjection } from "./sg.js";
export { isReversedZ } from "./traversalState.js";
export { idleRegistration } from "./idleRegistration.js";

export {
  compileScene,
  __setRowLowering,
  __basePassTree,
  __renderCommands,
  type CompileSceneOptions,
} from "./compile.js";
export { markHostBufferAVal, isMarkedHostBufferAVal, markHeapSafeDrawAVal } from "./hostBuffers.js";
export {
  rowWrap, maybeRowNode, rowNodesConstructed, resetRowNodesConstructed,
} from "./rowFactory.js";
export { materializeRowSg, type SgRow } from "./sg.js";
export {
  stageNode, templateStats, resetTemplates,
  effectUniformNames, effectUniformNamesMemo, validateTemplateEffect, warnUnresolvedUniforms,
  sceneEfficiency, resetEfficiency,
  withSgSource, sgSourceOf,
  type EfficiencyReport, type RowBailReason,
  type SceneTemplate, type StagedNode, type TemplateStats,
} from "./template.js";

export {
  transparencyTask,
  setOitMode,
  getOitMode,
  type TransparencyTaskOptions,
  type OitMode,
} from "./transparency.js";

export {
  createEdlPass,
  type EdlPass,
  type EdlSettings,
} from "./edl.js";

export {
  createGtaoPass,
  gtaoConfig,
  type GtaoOption,
  type GtaoPass,
  type GtaoSettings,
} from "./gtao.js";

export {
  createPlaneFitPass,
  planeFitConfig,
  type PlaneFitOption,
  type PlaneFitPass,
  type PlaneFitSettings,
} from "./planeFit.js";

export {
  createSurfelFillPass,
  surfelFillConfig,
  type SurfelFillOption,
  type SurfelFillPass,
  type SurfelFillSettings,
} from "./surfelFill.js";

export {
  createGridFillPass,
  gridFillConfig,
  type GridFillOption,
  type GridFillPass,
  type GridFillSettings,
} from "./gridFill.js";

export {
  gridFillFramePass,
  surfelFillFramePass,
  voronoiFillFramePass,
  planeFitFramePass,
  gtaoFramePass,
  type FramePass,
  type FramePassInstance,
  type FramePassContext,
  type FramePassFrame,
} from "./framePass.js";

export {
  createVoronoiFillPass,
  voronoiFillConfig,
  type VoronoiFillOption,
  type VoronoiFillPass,
  type VoronoiFillSettings,
} from "./voronoiFill.js";

export {
  RenderControl,
  type RenderControlProps,
  type RenderControlReadyInfo,
} from "./renderControl.js";

export {
  renderSceneTo,
  renderToPickable,
  type RenderSceneToOptions,
  type RenderSceneToResult,
  type RenderToPickableResult,
} from "./renderTo.js";

export type {
  IPickSubContext,
  IRenderPickContext,
  PortalPickHit,
} from "./picking/pickContext.js";

export {
  type LookAtOptions,
  type PerspectiveOptions,
  type OrthographicOptions,
  lookAt,
  perspective,
  orthographic,
  aspectFromViewport,
} from "./camera.js";

export {
  FreeFlyController,
  FreeFlyConfigDefault,
  defaultFreeFlyState,
  freeFlyIsAnimating,
  OrbitController,
  OrbitConfigDefault,
  defaultOrbitState,
  deriveView,
  Anim,
  getParameter,
  interpolateV2,
  interpolateV3,
  type FreeFlyConfig,
  type FreeFlyState,
  type FreeFlyInitial,
  type FreeFlyAttachOptions,
  type OrbitConfig,
  type OrbitState,
  type OrbitInitial,
  type OrbitView,
  type OrbitAttachOptions,
  type AnimationKind,
  type Animation,
  type DragStart,
} from "./controllers/index.js";

export {
  box, quad,
  type BoxOptions, type QuadOptions,
} from "./primitives.js";

export { DefaultSurfaces } from "./defaultSurfaces.js";
export { setCameraUniformWarning } from "./cameraUniformWarning.js";

export {
  SgText,
  type SgTextProps,
  type TextAlign,
  type TextAa,
} from "./text.js";

export {
  SgPath,
  pathGeometry,
  type SgPathProps,
  type PathInput,
  type PathFillRule,
} from "./path.js";

// Attach `<Sg.Text/>` onto the Sg namespace at module load. This is
// in `index.ts` rather than `constructors.ts` because `text.ts`
// itself imports from `constructors.ts`, so wiring it up there
// would be a cycle.
import { Sg as _SgForText } from "./constructors.js";
import { SgText as _SgTextImpl } from "./text.js";
(_SgForText as unknown as { Text: typeof _SgTextImpl }).Text = _SgTextImpl;
(_SgTextImpl as { __isSg?: boolean }).__isSg = true;
import { SgPath as _SgPathImpl } from "./path.js";
(_SgForText as unknown as { Path: typeof _SgPathImpl }).Path = _SgPathImpl;
(_SgPathImpl as { __isSg?: boolean }).__isSg = true;
import { SgLines as _SgLinesImpl, SgPoints as _SgPointsImpl } from "./lines.js";
(_SgForText as unknown as { Lines: typeof _SgLinesImpl }).Lines = _SgLinesImpl;
(_SgLinesImpl as { __isSg?: boolean }).__isSg = true;
(_SgForText as unknown as { Points: typeof _SgPointsImpl }).Points = _SgPointsImpl;
(_SgPointsImpl as { __isSg?: boolean }).__isSg = true;
export { SgLines, SgPoints, type SgLinesProps, type SgPointsProps, cylinderGeometry, sphereGeometry } from "./lines.js";

// Ambient context plumbing. The avals themselves live as static
// members on `RenderControl` (`RenderControl.viewport`, `.view`,
// `.proj`, `.time`); the helpers here let other layers (tests, etc.)
// publish/clear the context manually if they need to.
export {
  setAmbient, clearAmbient,
  type AmbientContext,
} from "./ambient.js";

export {
  n24DecodeI32, n24EncodeI32,
  n24DecodeF32, n24EncodeF32,
  n24ShaderHelpers,
  N24_BITS_PER_AXIS,
  viewSpaceNormalVertexEffect,
  pickDepthBeforeEffect,
  pickFinalAEffect,
  pickFinalANoPiEffect,
  pickFinalANoNormalEffect,
  pickFinalANoNormalNoPiEffect,
  pickFinalBEffect,
  pickFinalPortalEffect,
  pickFinalPortalDepthEffect,
  resolveThroughPortals,
  chooseChain,
  composePickChain,
  type PickFinalTag,
  type PickChainChoice,
  PickRegistry,
  PICK_ID_MAX,
  type PickId,
  type LeafPickScope,
  SceneEvent,
  SceneEventLocation,
  type SceneEventKind,
  type SceneEventInit,
  type SceneEventDispatch,
  type DomEventName,
  type DomParticipant,
  type DomParticipantHandle,
  type DomParticipantHost,
} from "./picking/index.js";

export type {
  CullValue, FrontFaceValue, FillModeValue,
  BlendConstantValue, ColorMaskValue, StencilModeValue,
  DepthBiasValue,
} from "./sg.js";
