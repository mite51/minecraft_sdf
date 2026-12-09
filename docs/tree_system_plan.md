# Tree System v2 — Plan

Status: design complete, not started. Decisions are from the 2026-12-08 Q&A, and all open questions are resolved (see the end).

## Goals and agreed decisions

| Topic | Decision |
|---|---|
| Structure | **Hybrid**: trees are voxels for mining and collision, and an organic mesh is built from a deterministic skeleton. |
| Species | Broadleaf set (Oak, Birch, Ash/branchy), Conifers (Spruce, Pine), autumn Maple, Bushes |
| Scale | Most trees 6–12 blocks. Rare giants up to ~20 blocks with 2×2 trunks. |
| Leaves | Merged canopy "puffs" plus alpha-cutout leaf cards on the silhouette |
| Mining | Per-voxel carving. Cutting the trunk **fells everything above the cut**. Felled wood voxels become separate falling meshes that drop to the ground (physics and effects come later). |
| Placement | Driven by biome (temperature, moisture) and altitude |
| Colour | Per-tree tint palette for each species. Static, with no season clock. |
| Animation | Subtle wind sway in the vertex shader |
| Material packs | All 4 (Procedural, Classic, Baked, Generated) get tree materials |
| Textures | Separate textures for each family (about 4 barks and 4 leaf sheets), plus per-tree tint |
| Player blocks | The existing generic `LOG`/`LEAVES` stay as the only placeable blocks. Tree voxels are separate and can't be placed. |
| Performance | Keep roughly today's triangle count per tree and today's forest density |
| Renderer | Add a cutout foliage pipeline (alpha-test, double-sided, shares `terrain.frag`) |

## Where we are today

- `world.cpp` `plantTrees`: one tree per 6×6 cell, with a 4–6 block 1×1 `LOG` trunk and a fixed 2-layer `LEAVES` blob.
- `terrain_mesh.cpp`: `emitRoundLog` draws a 12-sided cylinder for each log voxel. `emitRoundedLeaves` draws a 96-triangle spherified cube for each exposed leaf voxel. **This per-voxel puff is the main triangle cost**: a typical tree has about 40 exposed leaves, so about 3.8k triangles.
- `appendTreesOnly` handles the same trees inside SDF chunks. The raycast in `sdf_world.cpp:754` tests `LOG || LEAVES`.
- Texture limits: `TEX_COUNT <= 16` (4-bit nibble in `blocks.h`), 11 already used. The material atlases are 4×3 tiles of 512 px. **New tree textures therefore go into a separate texture array**, not the block atlas.
- There is no alpha-blended or cutout pipeline yet.

## 1. Data model

### 1.1 Species table (`src/trees/tree_species.h`)
A data-only `TreeSpecies` struct, one entry per species:

- **Size:** height range, giant chance and giant height, trunk base radius range, taper, lean and curvature, root-flare count.
- **Branching:** fork height (fraction of height), primary branch count, elevation angle, length relative to height, recursion depth, child-length falloff, gravity droop, and twig cutoff radius.
- **Canopy:** `Dome | Clumps | Oval | ConeTiers | FlatTop | Ball`, clump radius range, clump squash on Y, clumps per branch tip, and noise amount.
- **Materials:** bark id, end-grain id, canopy-surface id, leaf-card sheet id, plus a tint palette (weighted leaf colours and a bark tint range).
- **Biome preference:** temperature and moisture centres and widths, altitude range, minimum spacing, and a weight.

| Species | Height | Trunk r | Shape | Bark / leaves | Tints |
|---|---|---|---|---|---|
| Oak | 7–13, giant 16–20 (2×2) | 0.45–0.9 | Short trunk, 3–5 thick limbs spreading 35–60°, a **dome** of 6–10 overlapping clumps | Rough oak / broadleaf | Deep green, yellow-green, rare bronze |
| Birch | 8–15 | 0.20–0.32 | Slim, slight lean and S-curve, short upward branches, narrow **oval** of small clumps | White birch / birch | Light green, ~20% gold |
| Ash (branchy, 2nd tree in the reference) | 7–12 | 0.3–0.5 | Forks at 50–65% height into 2–3 limbs, **separate clumps** at the limb tips with visible gaps | Smooth grey / broadleaf | Mid green, olive |
| Maple | 7–12 | 0.35–0.55 | Rounded **oval**, dense | Smooth grey / maple | Orange, red, gold, ~25% green |
| Spruce | 8–20 | 0.3–0.7 | Straight trunk, **conical tiers** of drooping branch whorls that shrink upward | Conifer / needles | Dark blue-green |
| Pine | 10–18 | 0.3–0.6 | Tall bare trunk, crooked crown, **flat-top** irregular clumps | Conifer (reddish plates) / needles | Yellow-green to dark green |
| Bush | 1–3 | 0–0.15 | No visible trunk, 1–3 **ball** clumps | Smooth / broadleaf | Greens, some with a berry-red tint |

### 1.2 Skeleton (`TreeSkeleton`)
Built deterministically from `(species, seed, root position)`:
- `segments[]`: a polyline node chain with per-node radius, a parent segment index, and a parent offset. Limbs bend because each limb has 2–4 nodes.
- `clumps[]`: centre, radii (ellipsoid), noise seed, and the index of the owning segment.
- Bounds in world space and a tint pick.

Generators:
- **Broadleaf**: recursive branching on species parameters, about 2–3 levels, with clumps at the branch tips. Clumps are filtered against the canopy-shape envelope (dome, oval, ball).
- **Conifer**: whorl generator that places N short drooping branches per tier, with one clump per branch. Clumps shrink with height.
- Segments thinner than `twigCutoff` (~0.12) are **visual-only twigs**: they are never voxelized, belong to the voxel where they attach, and only render while that voxel exists.

A `TreeCache` (an LRU in `World`, keyed by placement cell) stores skeletons. Chunk generation, the mesher and felling all reuse it, so the skeleton is never stored in chunks.

### 1.3 Blocks
Add two block ids that the player can't place: `TREE_WOOD` and `TREE_LEAF`. Voxels don't need a per-voxel species, because the mesh draws species from the skeleton, which is matched up again through `TreeCache`. The player-built `LOG`/`LEAVES` stay on the current render path.

## 2. Placement (`world.cpp`)

- Biome fields: `temperature = fbm(xz) − lapse·altitude` and `moisture = fbm(xz)`, both low-frequency. Each species scores its Gaussian fit times its weight times the existing `forest` density. The species is picked with a cell hash.
- Altitude bands: broadleaf trees in the valleys, a mixed band, then Spruce and Pine up to the snow line. Trees grow on `GRASS` only, as today. That already excludes steep stone, and the snow line is ~87.
- **Two placement layers**:
  - Trees on a jittered 7-block grid, with a species minimum spacing.
  - Bushes on a 4-block grid. A bush is rejected inside a tree's canopy radius and is favoured where `forest` is 0.15–0.45 (forest edges and clearings).
- Chunk reach: a 20-block giant oak's crown spreads up to ~11 blocks from the trunk, so each chunk considers trees rooted within **±12 blocks** (`TREE_REACH`; today it's ±3). Roots stay analytic through `surfaceAt`, so no other chunk has to exist first.
- **Density budget**: keep today's average trees per area. Variety comes from shape, not from more trees.

## 3. Voxelization (generation time)

- Wood: a voxel is `TREE_WOOD` if its centre is within `r` of a segment axis. Segments thinner than one voxel use a 3D DDA along the axis so they stay connected through 6-neighbours. Giant trunks with r ≥ 0.75 become 2×2 automatically.
- Root flares: 2–4 short segments that slope into the terrain, voxelized only above `shapedY`.
- Leaves: a voxel is `TREE_LEAF` if its centre is inside a clump ellipsoid plus noise. Wood wins on overlap. As today, leaves never replace existing non-air blocks.
- Hooks: the raycast in `sdf_world.cpp` and the edit code learn the two new ids, and `blocks.h` gets the new entries.

## 4. Meshing (`src/trees/tree_mesher.cpp`)

The new mesher replaces the per-voxel `emitRoundLog`/`emitRoundedLeaves` for tree voxels in both `buildChunk` and `appendTreesOnly` (where it uses `skipFn`).

### 4.1 Bark
- Each segment polyline becomes a generalized cylinder with radius-dependent sides: 10 for the trunk, 6–8 for limbs, 4 for twigs.
- **Voxel masking**: the tube is cut at every voxel-boundary crossing. Each span emits only while its owning voxel (the one containing the span midpoint) is still `TREE_WOOD`. Cut ends get an end-grain cap, so mined trunks show rings.
- Child branches start inside their parent's radius, so the overlap hides the joint and no welding is needed.
- UV: `u` = arc length around the trunk, `v` = length along it, for constant texel density. Bark is mapped in UV, not world-space triplanar, so tilted limbs look right.

### 4.2 Canopy surface ("puffs")
- **Surface nets** on a 2× sub-grid of a smooth-union density made from the clump ellipsoids plus a little low-frequency noise. The density is forced outside in any sub-cell whose voxel is no longer `TREE_LEAF`, so carving a voxel leaves a matching hole.
- The result keeps the puffy look but merges it into proper clumps with creases between them, like the reference, and uses **far fewer triangles** than 96 per exposed voxel.
- It's shaded with the existing `leaves()` stamped-leaf approach and per-species sprites, tinted per tree, with a darker interior.

### 4.3 Leaf cards
- Cards are placed only on surface vertices (picked by hash, about 1 per 1.5 surface cells), offset 0–0.3 along the normal, 0.8–1.4 blocks in size, rotated randomly around the normal and tilted outward. That breaks up the silhouette.
- Each card is 2 triangles drawn double-sided in the cutout pipeline and uses one of 4 variants from its species sheet.
- Conifers use needle-spray cards that droop along the branch direction.

### 4.4 Budget
- The target is **≤ today's triangle count per tree** (about 4k for a typical oak-size tree):
  - canopy surface: about 1.5–2.5k
  - cards: about 300
  - bark: about 400–700
  - bushes: about 600
- Add an ImGui counter for tree triangles (old vs new path) so this can be measured.

## 5. Rendering

### 5.1 Vertex reuse, with no new fields
Tree vertices set a new **finish ID** (`layers[1]`): `FINISH_BARK`, `FINISH_CANOPY` or `FINISH_CARD`. With that ID set, the other fields mean:
- `layers[0]` = tree-texture layer (bark, canopy or card sheet), `layers[3]` = card variant or end-grain flag
- `uv` = bark/card UV
- `blend.rgb` = per-tree tint, `blend.a` = wind weight

### 5.2 Textures
- A new `treeTex` 2D array binding: RGBA8, 512 px, with layers for each pack (Baked set, then Generated set), loaded like `materials` in `sprites.cpp`.
- **Procedural**: new shader functions. The existing `bark` and `log top` code gets a parameter struct for each bark family, and the canopy reuses `leaves()` with new sprites.
- **Classic 16×16**: matching generated layers in `textures.h`, in a tree section of the procedural array.
- Bark alpha holds a height value derived from luminance, for the existing `Surf.h` relief.

**As built (phase 6):**
- Tree vertices use finish ID `FINISH_TREE` (8). `layers[0]` is a `TreeTexLayer` (`src/trees/tree_textures.h`): 4 barks, 2 end grains, 2 canopies. `blend.rgb` holds the tint as `multiplier / 2`; the shader applies it in linear space. Leaf tints are scaled by `LEAF_TINT_GAIN` (1.6), so a species tint is roughly the canopy's average colour on screen.
- Bark UVs run around the trunk (wrapped a whole number of times) and along the segment; caps map to the unit square. Each segment gets its own random offset. Canopies use the world projection.
- Procedural: `barkOak/Birch/Conifer/Smooth`, `endGrain(square = 0)` and `treeCanopy` in `terrain.frag`. Needles stamp sprite layer 2, from `assets/needle.png` or a C++-drawn sprig when that file is absent.
- Classic: 8 layers after the block layers in the classic array (`generateClassicTextures`).
- Baked / Generated: binding 3, loaded from `assets/baked_trees.png` / `assets/generated_trees.png`. **Until those atlases exist, each pack derives stand-in layers from its own log and leaf materials** (`loadTreeTextures`). The leaf-card atlases (8.2) are not used until phase 7.
- Debugging: `--screenshot file.png` (saves the last smoke frame) and `--materials 0-4` pick a pack from the command line.

**As built (phase 7, leaf cards):**
- `emitTreeCanopy` adds cards on surface cells, picked by a world-grid hash with 14% chance per owned cell. Each card is 0.8�1.4 blocks, rooted 0.12 inside the surface and tilted 35�70� out of it. Needle sprays instead droop outward, lying nearly flat. Cards use the canopy normal for lighting.
- Card vertices: `layers[0]` = card sheet (`TREE_TEX_CARDS_*`, 8�11), `layers[3]` = variant (0�3), `uv` = 0..1 within the variant.
- `Renderer::createMesh` moves card triangles to the end of the index buffer (`Mesh::cutoutIndexCount`). The cutout pipeline draws them double-sided with `terrain.frag` compiled with `-DCUTOUT`. Its alpha test rises with mip level, so distant cards keep their coverage.
- Card textures:
  - Classic: 16 extra 16�16 layers (sheet � variant).
  - Procedural: four 512px sheets composed at load time from the leaf and needle sprites.
  - Baked / Generated: `*_leafcards.png` (2048�512; alpha, or a flat magenta background keyed at load time), with the composed sheets as stand-ins until those files exist.
- Cost: 6�6-chunk forest patch, 7.2k cards (14.5k triangles). Tree triangles total 0.82� the legacy trees.

### 5.3 Cutout pipeline
- A second `terrain` pipeline variant: `cullMode = NONE`, with `discard` when `alpha < 0.5` in the card path. Alpha-to-coverage is used when MSAA is on. Card vertices go in a separate index range or buffer for each chunk.
- The pipeline can be reused later for grass and flowers.

### 5.4 Wind
In `terrain.vert`: `offset = windDir · amp · weight · sin(t·f + dot(worldPos, k))`, plus a higher-frequency flutter on cards.
- Weight is 0 on the trunk and rises with height above the root and with distance from the trunk axis.
- Canopy and cards use the same function of world position, so cards stay attached to the surface.
- Needs a time uniform if the UBO doesn't already have one.

## 6. Felling (`src/trees/tree_felling.cpp`)

1. Mining a `TREE_WOOD` voxel: `TreeCache` finds the tree(s) whose wood voxel set contains it.
2. Connectivity runs **over the skeleton graph, not a voxel flood fill**. Walk from the root: a span is connected if its own voxels remain and its predecessor is connected. A 2×2 cross-section counts as connected while **any** of its voxels remain, so giants need all 4 cut.
3. Every disconnected wood voxel is removed and spawns a **FallingPiece**: the bark span mesh for that voxel (species textures, cached geometry), a small tip velocity away from the player, gravity, and a ground check against `getBlock`/terrain. It comes to rest on landing, then **despawns after a delay** (about 20 s, then a short shrink/fade). Up to about 256 live pieces are drawn from a per-frame dynamic vertex buffer. The physics and effects hook goes here later.
4. Leaf voxels of clumps owned by disconnected segments are removed, unless a still-connected clump also covers them. A hook for a later leaf-burst effect also goes here.
5. Affected chunks are marked `urgent`.

Mining a `TREE_LEAF` voxel only carves it. Leaves don't decay.

## 7. Implementation phases

1. **Species and skeleton plus debug view**: species table, generators, `TreeCache`. An ImGui "Tree lab" spawns a species at the cursor, with a seed slider and skeleton lines drawn in the existing line pipeline.
2. **Placement**: biome fields, the two placement layers, ±9 reach.
3. **Voxelization and block ids**: hooks for raycast, edit, palette exclusion and the SDF path.
4. **Bark mesher** with voxel masking and end caps.
5. **Canopy surface nets**, which retire `emitRoundedLeaves` for tree voxels.
6. **Tree texture array plus the 4-pack shader paths** (procedural functions, classic layers, image loading).
7. **Cutout pipeline plus leaf cards.**
8. **Wind.**
9. **Felling plus falling pieces.**
10. **Tuning**: triangle counter, density, palettes. Tests in `tests/`: skeleton determinism, voxel 6-connectivity of each tree, and felling (cut at height h removes everything above and nothing below).

## 8. Texture list (image-generator prompts)

The style matches `assets/generated_materials.png`: crisp, slightly stylised photoreal, lit evenly from straight above, with no cast shadows or perspective. The current oak-leaf and bark tiles show the target style.

**General rules for every prompt**: square 1:1, generated at ≥1024 and downscaled to 512, **seamless tileable** where noted, flat even lighting, no vignette, no text.

**Leaf colour rule**: leaves are tinted per tree by multiplying, so generate them **light and fairly desaturated**. The tint supplies the final hue.

### 8.1 New file `assets/generated_trees.png`: 2048×1024 atlas (4×2 tiles of 512)

| # | Tile | Prompt |
|---|---|---|
| 1 | Oak bark | "Seamless tileable texture of rough old oak bark, deep vertical furrows and thick blocky ridges, grey-brown with small patches of green moss in the cracks, viewed straight on, flat even lighting, no shadows, stylised photoreal game texture, high detail" |
| 2 | Birch bark | "Seamless tileable texture of white birch bark, chalky white surface with horizontal dark lenticel slashes, a few peeling papery curls and black rough patches, viewed straight on, flat even lighting, stylised photoreal game texture" |
| 3 | Conifer bark | "Seamless tileable texture of pine tree bark, large irregular reddish-brown scaly plates separated by dark grey fissures, flaky edges, viewed straight on, flat even lighting, no shadows, stylised photoreal game texture" |
| 4 | Smooth bark | "Seamless tileable texture of smooth young tree bark, soft grey-olive with fine shallow vertical cracks and faint horizontal ring marks, subtle lichen spots, viewed straight on, flat even lighting, stylised photoreal game texture" |
| 5 | Light end grain | "Top-down view of a freshly cut pale hardwood log cross-section filling the frame, fine tight growth rings, pale cream-tan wood, thin light-grey bark ring at the very edge, a few radial cracks, flat even lighting, stylised photoreal game texture" |
| 6 | Conifer end grain | "Top-down view of a freshly cut pine log cross-section filling the frame, wide amber-orange growth rings, resin beads near the centre, thin reddish bark ring at the edge, radial cracks, flat even lighting, stylised photoreal game texture" |
| 7 | Broadleaf canopy surface | "Seamless tileable texture of a dense mass of overlapping small rounded leaves seen from above, completely filling the frame with no gaps, light desaturated sage green, soft depth with darker gaps between leaves, flat even lighting, stylised photoreal game texture" |
| 8 | Needle canopy surface | "Seamless tileable texture of a dense mass of short conifer needle sprigs seen from above, completely filling the frame, light desaturated grey-green, fine needle detail with darker depth between sprigs, flat even lighting, stylised photoreal game texture" |

### 8.2 New file `assets/generated_leafcards.png`: 2048×512 atlas (4 tiles), RGBA with transparency

Most generators can't output alpha reliably, so ask for a **flat pure magenta (#FF00FF) background** and key it out in a conversion step. Each tile is a 2×2 grid of 4 variants (256 px each), so 4 card variants per species.

| # | Sheet | Prompt |
|---|---|---|
| 1 | Broadleaf | "2x2 grid of four different small leafy twig clusters, each a short twig with 6 to 10 rounded oval leaves, light desaturated green, isolated on a flat pure magenta #FF00FF background, each cluster centred in its quadrant with margin, no overlap between quadrants, flat even lighting, stylised photoreal game sprite" |
| 2 | Birch | "2x2 grid of four different small birch twig clusters with small triangular serrated leaves, light yellow-green, isolated on a flat pure magenta #FF00FF background, each centred in its quadrant with margin, flat even lighting, stylised photoreal game sprite" |
| 3 | Maple | "2x2 grid of four different small maple twig clusters, 4 to 6 five-lobed maple leaves each, pale light yellow-beige colour (to be tinted), isolated on a flat pure magenta #FF00FF background, each centred in its quadrant with margin, flat even lighting, stylised photoreal game sprite" |
| 4 | Needles | "2x2 grid of four different spruce branch tips, flat fan-shaped sprays of short dense needles, light desaturated grey-green, isolated on a flat pure magenta #FF00FF background, each centred in its quadrant with margin, flat even lighting, stylised photoreal game sprite" |

### 8.3 New stamp sprites, 256×256 RGBA (Procedural pack, the same format as `assets/leaf.png`)

| File | Prompt |
|---|---|
| `birch_leaf.png` | "A single birch leaf, small triangular with serrated edge, stem at the bottom pointing down, centred, light green, on a flat pure magenta #FF00FF background, flat even lighting, stylised photoreal" |
| `maple_leaf.png` | "A single five-lobed maple leaf, stem at the bottom pointing down, centred, pale yellow-beige, on a flat pure magenta #FF00FF background, flat even lighting, stylised photoreal" |
| `needle.png` | "A single short conifer sprig, a few dozen short needles along a thin stem, stem at the bottom pointing down, centred, grey-green, on a flat pure magenta #FF00FF background, flat even lighting, stylised photoreal" |

### 8.4 Baked pack: second generator pass
The Baked pack is made by a second generator pass in its own style, matching `assets/baked_materials.png`: soft, hand-painted, simplified game textures with smooth shapes, gentle gradients, little micro-detail, clear readable forms, and slightly muted colour. Reuse every prompt in 8.1 and 8.2 as it is, with two changes:
- **Replace** "stylised photoreal game texture/sprite" and "high detail" with:
  "soft hand-painted stylised game texture, simplified shapes, smooth gradients, minimal fine detail, clean readable forms, gentle muted colours"
- **Add** "not photographic, no noise, no grit".
- Output files are `assets/baked_trees.png` (same layout as 8.1) and `assets/baked_leafcards.png` (same layout as 8.2).
- The 8.3 stamp sprites are used only by the Procedural pack, so they need just one version.

Examples:
- Oak bark (Baked): "Seamless tileable texture of rough oak bark, broad soft vertical furrows and rounded ridges, warm grey-brown with a few soft green moss patches, viewed straight on, flat even lighting, soft hand-painted stylised game texture, simplified shapes, smooth gradients, minimal fine detail, not photographic, no noise"
- Broadleaf cards (Baked): "2x2 grid of four different small leafy twig clusters, each a short twig with 6 to 10 rounded oval leaves with soft painted central veins, light desaturated green, isolated on a flat pure magenta #FF00FF background, each centred in its quadrant with margin, flat even lighting, soft hand-painted stylised game sprite, simplified shapes, not photographic"

### 8.5 Processing
A small script, `tools/key_and_pack.py`:
- keys magenta to alpha with an edge de-fringe
- slices and packs the atlases
- checks tiling by offsetting tiles by half their size

Classic 16×16 versions are code-generated in `textures.h` and need no images.

## 9. Open questions
1. ~~What happens to felled pieces once they land?~~ Decided: they despawn after a delay.
2. ~~Baked pack source~~ Decided: a second generator pass in the soft hand-painted Baked style (see 8.4).
3. ~~Save format~~ Decided: world edits aren't saved yet, so nothing needs migrating. When saving is added, it should store per-chunk voxel edits (tree voxels included). Trees regenerate from seeds, so skeletons never need saving.

## As built (rework: ages, 2x2 large trunks, layered conifers, single-leaf cards)

* **Leaf cards** are single leaves (one needle sprig for conifers) per variant,
  smaller (0.38-0.6 blocks) and denser (`kCardChance` 0.32).
* **Ages** (`TreeAge`): sapling, young, adult, large, stored in `TreeKey::age`
  (part of the cache hash). Saplings are ~0.25x adult height with a twig trunk,
  young trees ~0.57x; crowns scale with age. `largeChance` replaces the giant roll.
* **Heights**: broadleaves ~50% taller (oak 11-19, birch 12-21, ash/maple 11-17),
  with Dome/Oval envelopes narrowing toward the top.
* **Conifers** (`buildWhorled`): distinct flat tiers ~2.9 blocks apart that shrink
  upward; adults and large trees carry the crown high over a bare trunk with a few
  dead stubs; a pointed top clump.
* **Large trees** stand on the root block's corner with a vertical `square` trunk
  segment (radius >= 0.76) that voxelizes to exactly 2x2 columns. The bark mesher
  draws it as four quarter-wedges, one per column, with end-grain caps and flat
  cut faces wherever a neighbouring block is opened, so each trunk block mines on
  its own. Large conifers hand over to a 1x1 leader above the crown base.
* **Placement**: main 7-block grid picks young (28%), adult or large; an
  understory 4-block grid adds saplings and young trees outside main crowns.
  Spacing scales by age (0.35 / 0.6 / 1.0 / 1.6 x species spacing). Over
  1024x1024: ~2100 saplings, 3000 young, 3200 adult, 125 large (1.7x the old
  generator's tree count).
* Tree lab: "Age" combo and an "All ages" lineup replace the Giant combo.
