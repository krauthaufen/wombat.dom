# One leaf per thing: what the renderer does for you

Read this before writing scene code. The short version:

> A thing in your model is one `<Sg>` node with its own trafo, its own
> uniforms and its own handlers. Put the things in an `aset` (or `alist`)
> and map it. Do not merge geometry, do not build instance buffers, do
> not pass camera matrices, do not write your own picking.

The pattern (this code runs in `tests-browser/heap-doc.browser.test.tsx`):

```tsx
interface Thing { id: number; pos: cval<V3d>; tint: cval<V4f> }

const shader = effect(
  vertex((v: { Positions: V4f; Normals: V3f }) => ({
    gl_Position: uniform.ModelViewProjTrafo.mul(v.Positions),   // nobody supplies it
    Normals: v.Normals,
  })),
  fragment((_v: { Normals: V3f }) => ({ Colors: uniform.Tint })),
);

const thingNode = (t: Thing) => (
  <Sg
    Trafo={t.pos.map((p) => Trafo3d.translation(p))}
    Uniform={{ Tint: t.tint }}
    OnClick={() => select(t.id)}          // per thing, no id tables
  >
    <Sg.Box />                            {/* ONE shared geometry */}
  </Sg>
);

const scene = (things: aset<Thing>) => (
  <Sg Shader={shader}>
    {things.map(thingNode)}
  </Sg>
);
```

Adding a thing adds a leaf. Changing a colour changes one `cval`.
Nothing is rebuilt, repacked or re-uploaded by your code.

## What happens underneath

wombat.rendering has a path called the heap. Every ordinary leaf goes
through it automatically. It does the work that graphics code usually
does by hand:

| You would do by hand | The heap does |
|---|---|
| Merge meshes to cut draw calls | Draws are issued per bucket (effect + pipeline state), not per leaf. 20,000 leaves of one effect are one draw. |
| Instance buffers for repeated geometry | Data is shared by identity: the same buffer or the same `aval` used by many leaves is stored once on the GPU. |
| Compute and upload `ViewProj`, `ModelViewProj`, normal matrices, inverses per object per frame | Derived on the GPU from the leaf's model trafo and the camera. A camera move uploads the camera once. |
| Pick ids, id buffers, lookup tables, ray casts | `OnClick`, `OnTap`, `OnPointerMove` and the others work per leaf. |
| Texture atlases | Textures of leaves are atlased automatically. |
| Split batches by blend, cull or depth mode | Pipeline state is part of the bucket key; leaves with different state still batch among their own kind. |
| Dirty flags and partial buffer updates | A changed `cval` writes its few bytes. Unchanged leaves cost nothing. |

Uniform names a shader may read without anyone supplying them:
`ModelTrafo`, `ViewTrafo`, `ProjTrafo`, `ModelViewTrafo`, `ViewProjTrafo`,
`ModelViewProjTrafo`, each with an `…Inv` form, `NormalMatrix`,
`CameraLocation`, `LightLocation`, `ViewLightLocation`, `ViewportSize`.

Passing a view or projection matrix through `Uniform` replaces something
the renderer already has, and your version is recomputed on the CPU.
wombat.dom says so on the console, once per name: for a derived name
passed by hand (`ViewProjTrafo`) and for the usual other spellings
(`ViewProj`, `MVP`, `view_matrix`, `cameraPos`). To draw a subtree with
another camera, put `View` / `Proj` on its `<Sg>`. An app that overrides
one on purpose calls `setCameraUniformWarning(false)`.

## What a leaf costs

Measured with wombat.fable's `examples/HelloMany.Web` and
`scripts/leaf-cost.mjs` (2026-11-30, Chromium, RTX 5060, wombat.rendering
0.25.31, wombat.dom 0.25.38, wombat.adaptive 0.3.8), slope from 0 to
20,000 things, each with its own trafo, one uniform and a click handler:

| Per leaf | |
|---|---|
| JS heap | 3.2 KB |
| Array buffers | 1.2 KB |
| Start-up (CPU) | about 0.1 ms |
| Per frame while the camera moves | nothing measurable |

20,000 things: 80 MB of JS heap, 3 to 4 s to build, and a camera frame
costs the same as with none. So draw count is a start-up and memory
question, not a frame-rate question. Measure again before quoting these
numbers; they move with every release.

## Choosing the form

- **Up to tens of thousands of things: one leaf each.** The default, and
  the form that keeps picking, per-thing state and readable code.
- **Many copies that are not things** (grass, particles, the segments of
  one polyline): one node with `Sg.instanced` / `Sg.instancedTrafos`
  (`docs/auto-instancing.md`), or the primitives that instance inside:
  `<Sg.Lines>`, `<Sg.Points>`, `<Sg.Text>`. `Lines` and `Points` take
  `colors` (one per segment, one per point), so a multi-coloured polyline
  is one node, not one node per colour.
- **Labels:** `<Sg.Text>` with `pixelSize` (a fixed size on screen) or
  `billboard` (world size, facing the camera), placed by the node's
  `Trafo`. The facing is done in the vertex shader; do not compute label
  trafos from the camera.
- **Markers and gizmos:** `<Sg Billboard>` makes any subtree face the
  camera around its origin; `<Sg PixelScale={n}>` makes one model unit
  `n` pixels on screen there (alone it keeps the world orientation, as an
  axis cross wants). Both are derived on the GPU, exact far from the
  origin, and the subtree stays clickable. Limits: no `Sg.instanced`
  inside, ray-cast queries do not see the subtree, and collections under
  such a scope cost more memory per leaf than plain ones.
- **Millions of elements, or data a compute pass writes every frame**
  (point clouds, volume bricks, streamed atlases): your own buffers and
  draw calls on a raw leaf. This is the escape hatch; with it you take
  back everything in the table above: no picking per element, your own
  culling, your own updates.

Reaching for the last form to save draw calls on a few thousand objects
is the common mistake. It makes the code longer, removes picking, and
does not make frames faster.

## When every thing changes at once: uniform columns

A `cval` per thing is right when things change one at a time. When a
uniform of ALL things changes together (an animation phase, a recolour
of everything, positions from a simulation step), each change still
marks one aval per thing. A uniform column keeps the leaves and removes
that cost: the values of all rows live in one array, a leaf takes its
row, and a change is one array write, one mark and one upload.

```tsx
import { uniformColumn } from "@aardworx/wombat.rendering/core";

const data  = new Float32Array(4 * capacity);          // a vec4 per row
const dataC = cval(data);
const tints = uniformColumn("vec4<f32>", dataC);       // several fields per row: uniformTable

const thingNode = (t: Thing) => (
  <Sg Trafo={t.pos.map((p) => Trafo3d.translation(p))} Uniform={{ Tint: tints.at(t.id) }}>
    <Sg.Box />
  </Sg>
);

data.set([r, g, b, a], i * 4);                         // … for every row
transact(() => markOutdated(dataC));                   // same array, one mark
```

The shader does not change; it reads `uniform.Tint`. Measured in
wombat.fable's HelloMany: recolouring 20,000 things takes one frame
(about 15 ms) in place of about 140 ms with a `cval` per thing.

Values are float32, a `mat4x4<f32>` included, so a column is not for
model trafos far from the origin. The row count is the array's size.

## Things that take a leaf off the heap

The leaf still renders, through the per-object path, and loses batching:

- a storage buffer the effect writes to, or one that lives on the GPU
  only (read-only, host-backed storage buffers stay on the heap);
- an index format other than `uint16` or `uint32`.

## Do and don't

| Don't | Do |
|---|---|
| Group things by colour and merge their vertices | One leaf per thing, colour as `Uniform` |
| Rebuild a merged mesh when one thing changes | Change the thing's `cval` |
| `Uniform={{ ViewProj: … }}` | Read `uniform.ViewProjTrafo` in the shader |
| An id attribute plus a lookup table for clicks | `OnClick` on the thing's node |
| A fresh geometry per thing with equal content | One geometry value, shared (`<Sg.Box/>` and the other primitives already are) |
| A trafo computed from the camera for a marker or label | `Billboard`, `PixelScale`, or `<Sg.Text>` with `billboard` / `pixelSize` |
| One `cval` per thing written in a loop every frame | A uniform column |
