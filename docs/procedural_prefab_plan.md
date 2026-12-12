# Editable procedural prefabs

Proposal for the trees branch. The first milestone is a forest that appears with the terrain, shares geometry across trees, and still lets the player mine one particular branch. A bridge is the second milestone because it forces the engine to handle long objects, partial residency, and structural edits.

## What we can reuse

The engine already knows how to place repeatable trees, voxelize a skeleton on CUDA, draw instanced foliage clumps, and produce voxel-aware geometry for a damaged tree. Oak and spruce even have an opt-in prototype mode with five seeds per age. That mode still copies and translates the skeleton for each tree. The normal streamer also builds visible bark and canopy per 16-block chunk. A chunk records the tree keys that reach it, and saved voxel edits are addressed in world coordinates. These are useful starting points for placement, rendering, and compatibility.

## Data and ownership

| Record | Contents | Example |
|---|---|---|
| Definition | Versioned generator, exposed property schema and defaults, local origin, placement rules, and edit behavior | An oak defines growth stages. A bridge defines span, width, and deck style. |
| Variant | Immutable recipe with normalized geometry properties and a variation seed | Adult oak shape 3, or a 24-block stone bridge with a three-block deck |
| Bake | Rebuildable output keyed by variant, generator version, and bake format. Store local block occupancy, materials, bounds, interaction metadata, and shared meshes for each level of detail. | Oak wood and leaf cells, branch connectivity for felling, bark mesh, canopy mesh, and distant foliage |
| Instance | Stable ID, placement transform, variant reference, appearance values, and optional authored overrides | Oak at one planting site, with a particular tint and one mined limb |
| Chunk reference | Instance ID plus the portion of its bounds intersecting this 16-block chunk | The far end of a bridge can load while its origin is outside the generation radius. |

Generated instances get a reproducible ID from the world identity, placement rule, and stable placement slot. An authored placement gets an ID allocated once and saved. Both IDs survive a variant or age change. Store an instance's durable record once. Chunks hold lightweight references; the renderer deduplicates by ID and chooses LOD per instance. For a long building or bridge, split the bake into spatial sections so each visible section can be culled, loaded, or replaced independently.

Start with block-aligned origins and quarter turns. Define the rotation pivot in the bake and use the same integer transform for occupancy, picking, and meshes, including the existing 2×2 large trunks. A wider house or longer bridge gets a new geometric variant so its visible shape and editable cells agree.

## How a block gets mined

1. A world query resolves a cell to its visible material **and owner**, either ordinary terrain or an instance ID and local cell. Keep the existing CPU and CUDA chunk arrays as resolved caches for their current callers. They can be discarded and reconstructed from terrain, prefab references, and edits.
2. Resolve overlaps the same way in either chunk load order. Preserve terrain precedence and the existing wood-over-leaf rule for generated vegetation. Use a stable tie-break for two instances claiming the same kind of cell. For authored structures, declare which cells replace terrain and which only fill air. An empty cell in a house needs an explicit carve operation if it should excavate a hillside.
3. Mining owned wood adds a removal to that tree in local coordinates. Mining terrain stays a world edit. Placing a player block defaults to a world edit unless the player is editing the prefab itself. Keep edit order relative to authored SDF operations. An SDF cutter across two instances stays one world operation and invalidates both intersections.
4. An intact tree draws the shared mesh. On its first edit, suppress that tree's intact draw and build a replacement from its variant plus edits. For the first release, rebuild the whole edited tree using the existing bark/canopy code. Preserve the skeleton's ownership and connectivity for trunk cuts. Later, a bridge can replace just the affected deck section. Publish the new visual and query state together; undoing the last edit can return the instance to the shared draw.

**Lifetime is a property of the change.** Mining, felling, demolition, and authored parameter changes persist by default. Save a deletion marker for a removed procedural object so placement cannot respawn it. Wind phase and temporary effects can expire on eviction. Seasonal tint or snow can be derived again from world time and weather; if snow affects collision or can be mined, it also needs a queryable occupancy layer. Unloading a chunk releases its local mesh and cache. Durable instance edits survive even when every referring chunk is gone.

## Live inspection and editing

Give the existing Inspector a prefab selection mode and use Tree Lab as the first variant browser. The two views should answer different questions.

| In the world | In the library |
|---|---|
| Point at a leaf, plank, or stone and inspect the same hit mining would use. Outline the owning instance across chunk boundaries. Show its name, stable ID, hit part, world cell, and prefab-local cell. Picking ordinary terrain should identify it as terrain. | Browse definitions and their baked variants even when none are placed. Preview one in isolation or compare two side by side. Switch between rendered LODs, voxel occupancy, and the interaction skeleton or structural parts. |
| Pin an instance while moving the camera, copy its ID, or find it again by ID. List nearby instances and highlight loaded uses of the selected variant. If a pinned instance streams out, keep its identity and show its residency status. | Jump from the selected instance to its exact variant and generator revision. Show the recipe, seed, bounds, bake status, mesh and block sizes, and which placements use it in the loaded area. |

**Explain what the player sees.** For a picked cell, show the base material, any competing owners, and the edit or world operation that won. For a property, show its effective value and where it came from: definition default, variant, instance override, or transient state. Optional overlays draw occupancy against the rendered surface, the origin and intersecting chunks, and removed cells. A tree that is pickable but invisible should expose its current LOD, shared or edited mesh, and whether its draw is pending, culled, or missing a bake. Keep these details behind a debug toggle.

**Default live edits to the selected instance.** Tint and other appearance changes preview immediately. Geometry changes, such as bridge span, preview a candidate bake with its new footprint, chunk intersections, collisions, and any mined parts that cannot be mapped. Apply switches the mesh, occupancy, and references together; a failed bake or Cancel leaves the last valid state active. Label temporary previews and saved overrides explicitly. Let the user reset an override to its inherited value and undo or redo an applied edit as one operation. Keep the same instance selected throughout.

**Make shared edits deliberate.** “Save as new variant” creates an immutable recipe revision. The user can assign it to the selection, then explicitly choose other placements to adopt it. Show the affected selection and pinned or damaged instances before applying a bulk change. Label counts as loaded instances when unloaded regions have not been indexed. Editing a definition produces a new version; existing saves can keep referencing the old one.

## Authoring with or without an agent

Start with version-controlled, human-readable recipes for registered generators. Let the generator declare editable fields, types, units, ranges, defaults, and which changes require a bake. Use that same schema for Inspector controls and a small command-line tool that can list variants, validate a recipe, bake it, and produce a preview. New generator behavior can start as ordinary engine code. This gives both humans and agents a practical authoring path before investing in a visual generator editor.

For example, ask an agent to make a three-block-wide stone bridge variant with a 24-block span. Its deliverable is a recipe diff, validation results, and a preview with a reproducible seed. Open the candidate in the library, place a temporary instance across a ravine, and inspect the deck, foundations, and occupied cells. Accepting the recipe registers a new variant; saving the placement is a separate world edit. A failed live reload reports the offending field or generator error and retains the working revision. The same workflow works for a hand-edited recipe.

## Delivery sequence

1. **Bake and preview the tree library.** Use Tree Lab to bake five deterministic shapes for each supported species and growth stage, including bushes where applicable. Keep local skeletons, occupancy, and a near and far mesh together. Bake as a development/build step, load shared GPU buffers once, and measure cold startup separately from cache reuse. Preview each rotation and compare baked occupancy with the existing CPU/CUDA voxelizer for the same skeleton. Five shapes is an initial content budget.
2. **Ship one complete editable oak behind a world-generation version.** Preserve biome placement. Select a variant deterministically at the planting site, stamp occupancy into generated chunks, and render the whole intact oak as an instance as soon as its terrain is ready. Route mining, felling, undo, and reload through the instance record. Exercise two copies of the same variant, a trunk straddling a chunk edge, and an SDF cut. Editing one oak must affect only its owned cells. A missing owner chunk must never hide the crown in a loaded neighbor.
3. **Roll out the forest and compare the same views.** Enable the other species and supported stages after the oak passes. Reuse the existing cutout and foliage LOD rendering. Measure first terrain, first tree, half and all visible tree chunks, worst movement frame, draw calls, bake memory, and bytes uploaded. Repeat the fixed radius-8 hillside view with VSync on and the uncapped movement benchmark. The current VSync-on baseline filled all 45 visible tree chunks in about 3.63 s. A proposed acceptance target is to beat the previous path's roughly 2.5 s while preserving the fast first ground frame and its frame-time improvement. Also test a heavily edited forest where fewer trees can share draws.
4. **Version saves before making instancing the default.** Store the world placement version, variant recipe/version, authored placements, instance overrides, and deletion markers. Keep v1/v2 worlds on their original placement and edit interpretation, including the legacy tree layout choice where known. Older files may need the original launch setting to distinguish layouts. Offer explicit migration with a preview for ambiguous world-space edits. Keep older generator recipes or their bakes available for worlds pinned to them. Test load, edit, undo, save, unload all chunks, restart, and regenerate in reverse order.
5. **Prove the general model with a bridge, then a house.** Place a bridge across at least three chunks, load a far end first, remove a deck block, unload the origin, and verify the hole in picking, collision, every LOD, and after restart. Then try two houses from one style with different footprints, wall openings, and a player-added block. Use these cases to decide how large prefab sections should be and when repeated modules are preferable to a unique bake.

### Inspector acceptance checks alongside delivery

- **Tree library (step 1).** Load an agent-authored or hand-edited oak recipe, inspect its local occupancy and both LODs, then try an invalid property. The error should identify the field and the last good preview should stay usable.
- **Editable oak (step 2).** Place two oaks sharing one variant. Pick a leaf across a chunk seam, pin its owner, change only its tint, and mine a limb. Inspect the removal in local coordinates, undo and redo, then unload and reload. Verify that the selected ID is stable, the durable cut survives, a temporary preview expires, and the second oak still uses the intact shared draw.
- **Saves and structures (steps 4–5).** Restart with a pinned variant revision and verify the saved instance edits. Select a bridge through its far end with its origin unloaded. Preview a shorter span that would remove an edited bay. The inspector must identify the conflicting edit before applying the revision or leaving the original span in place.

## Stretch goal: regeneration over time

Give each property a declared effect. Tint, wetness, and visual snow amount can be instance or shader values. Age, footprint, roof pitch, and span can change geometry and may select or generate a new bake. Quantize shareable geometry parameters and use a bounded cache for unusual combinations. Changing seasons should generally update appearance without baking every tree again.

The hard case is a damaged object that changes shape. For the first release, **pin the geometry of a structurally edited instance** until an explicit regeneration can preserve the edits. Seasonal appearance can still change. Later, generators can emit stable part IDs and part-local coordinates. A mined branch can remain absent as an oak grows; a missing deck plank can follow its numbered bridge bay. If a shorter bridge removes that bay, retain the unresolved edit for inspection or undo. Swap the variant and rebuilt chunk references together after validating the edits, bounds, and collisions. This policy avoids silently regrowing a felled trunk or applying an old hole to a different room.

## Where USD fits

USD is a useful authoring analogue. Its point instancer expresses prototype selection, instance transforms, and optional IDs. Native USD scenegraph instancing also illustrates the restrictions that come with sharing prototype descendants. I would use a small engine-native runtime representation and consider USD import/export once artists need a pipeline. An importer could map prototype assets and placements into the same definitions and variants; block ownership, mining history, persistence, and chunk streaming belong to the engine. [OpenUSD PointInstancer](https://openusd.org/release/api/class_usd_geom_point_instancer.html) · [OpenUSD scenegraph instancing](https://openusd.org/release/api/_usd__page__scenegraph_instancing.html)
