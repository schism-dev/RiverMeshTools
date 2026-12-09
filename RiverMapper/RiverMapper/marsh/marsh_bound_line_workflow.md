# Marsh boundary to split polygon workflow

Date: 2026-07-27

This note records the current end-to-end workflow for converting
`marsh_bound_line` into RiverMapper-ready arc lines, running RiverMapper, and
splitting the final RiverMapper polygons into inner-marsh and marsh-edge
products.

## 1. Starting input

The workflow starts from the marsh boundary line dataset:

```text
/sciclone/schism10/feiye/Marsh/marsh_bound_line.shp
```

In the current filesystem this is a symlink to the shared source data under
`/sciclone/home/ewhill/forFei/`.

The marsh decomposition script expects marsh polygon input. If starting from
boundary lines, first make sure the linework has been polygonized / converted
into the marsh polygon input used by `Scripts/marsh_decomposition.py`.

## 2. Decompose marsh polygons

Script:

```text
/sciclone/data10/feiye/RiverMeshTools/RiverMapper/Scripts/marsh_decomposition.py
```

Purpose:

- classify marsh pieces into skinny marsh and fleshy marsh;
- generate skinny skeleton centerlines;
- generate fleshy and skinny boundary lines;
- write diagnostic decomposition layers to a GeoPackage;
- write RiverMapper arc-line Shapefiles.

Typical MPI command:

```bash
cd /sciclone/data10/feiye/RiverMeshTools/RiverMapper

srun -n 64 /sciclone/home/feiye/mambaforge/envs/RMT/bin/python \
  Scripts/marsh_decomposition.py \
  --input /path/to/marsh_polygon_input.shp \
  --output /sciclone/schism10/feiye/Marsh/Outputs/marsh_bound_line_decomposed_dropped.gpkg \
  --recipe standard
```

Optional final-product thinning can be applied during decomposition:

```bash
--set min_skinny_width_m=5.0 \
--set min_fleshy_area_m2=25.0
```

Those thresholds are optional. They are useful when the downstream SMS product
is too large, but they deliberately drop small features.

## 3. Marsh decomposition outputs

The decomposition GeoPackage contains diagnostic layers such as:

- skinny polygons;
- fleshy polygons;
- skinny skeleton lines;
- skinny boundary lines;
- fleshy boundary lines.

The script also writes two arc-line Shapefiles:

```text
*_arc_lines.shp
*_arc_line_original_crs.shp
```

`*_arc_lines.shp` is the RiverMapper input copy, normally written in lon/lat
(`EPSG:4326`).

`*_arc_line_original_crs.shp` is the QA copy in the same projected CRS as the
marsh input. Use this projected copy when checking positional agreement in QGIS;
the lon/lat copy can appear slightly displaced because of CRS transformation /
display behavior.

Important arc-line attributes:

| feature type | `arc_pos` | `dummy` |
| --- | --- | --- |
| fleshy boundary lines | `regular` | `0` |
| skinny boundary lines | `left half` | `0` |
| skinny skeleton lines | `dummy` | `1` |

Other useful attributes include:

- `src_layer`;
- `resampled`;
- `width` for skinny skeletons;
- `area` for fleshy polygons / related line outputs;
- configured resolution attributes such as boundary spacing.

## 4. Run RiverMapper

Use the generated `*_arc_lines.shp` as the RiverMapper input arc-line file.

### Outline coverage for polygon export

The `Marsh`, `Marsh_coarsen_1`, and `Marsh_coarsen_2` presets enable
`use_outline_union` in both serial and MPI runs. A face polygonized from
the final arcs can straddle multiple marsh outlines. RiverMapper unions
the outlines intersecting that face and measures how much of the face is
covered, counting overlapping outline areas only once.

The option defaults to `False` in `ConfigRiverMap`. The default tests
coverage against one outline at a time to screen out island faces
enclosed by intersecting river outlines. Either mode retains a face
when its covered fraction exceeds the export threshold, which is 70%
for serial runs and 85% for MPI runs. This filter runs before the
area/perimeter split below.

In Marsh2, a face near `(370665.9994, 4125530.5797)` in EPSG:26918 was
fully covered by two adjacent outlines. The larger overlap was 84.48%,
so the individual-outline test dropped the face at the 85% MPI
threshold. The union test retained it.

### Output files

The RiverMapper run used for the current work produced outputs under:

```text
/sciclone/schism10/feiye/Marsh/Outputs/marsh_bound_line_decomposed_dropped_arc_lines_64-core/
```

Important RiverMapper outputs used by the later split step:

```text
total_river_polys.shp
total_river_arcs_extra.shp
```

`total_river_polys.shp` is the final polygon product that gets split into
inner-marsh and marsh-edge products.

`total_river_arcs_extra.shp` contains expanded arc lines. It was used during
earlier selector-based experiments, but it is not used by the current
area/perimeter split workflow.

## 5. Split final RiverMapper polygons

Script:

```text
/sciclone/data10/feiye/RiverMeshTools/RiverMapper/Scripts/split_river_polys_by_area.py
```

Purpose:

Split `total_river_polys.shp` directly into:

```text
total_river_polys_inner_marsh.shp
total_river_polys_marsh_edge.shp
```

This step intentionally does not use the original marsh boundary lines,
selector points, or arc relationships. It works only from the final RiverMapper
polygon geometries.

Current classification rule:

```text
inner marsh if:
  area_m2 >= 1200
  and area_m2 / perimeter_m >= 10

otherwise:
  marsh edge
```

Area and perimeter are computed in `EPSG:32618` by default.

RiverMapper places rows of elements on both sides of the marsh boundary.
The rows on the marsh side can narrow the area left for interior paving,
even where the original marsh was classified as fleshy. The split
therefore uses the geometry available for paving after RiverMapper.
The area threshold keeps small polygons in the edge class, and the
area-to-perimeter threshold also keeps long, narrow polygons in that
class even when their total area is large. Polygons that meet both
thresholds are assigned to the inner-marsh paving product.

The output attribute table preserves source attributes and adds:

```text
area_m2
area_perim
```

`area_perim` is projected area divided by projected perimeter, in metres.

## 6. Geometry cleanup in the split step

Before writing the split products, each polygon is cleaned:

1. drop Z coordinates;
2. run `make_valid`;
3. keep polygonal pieces only;
4. dissolve polygon pieces with `unary_union`;
5. apply `buffer(0)` only as a fallback if still invalid;
6. write consistently oriented 2D polygons.

This removes common Shapefile self-intersection / nested-shell artifacts.

The current products validated with zero invalid geometries.

## 7. Serial split command

Default serial command:

```bash
cd /sciclone/data10/feiye/RiverMeshTools/RiverMapper

/sciclone/home/feiye/mambaforge/envs/RMT/bin/python \
  Scripts/split_river_polys_by_area.py
```

Default serial output folder:

```text
/sciclone/schism10/feiye/Marsh/Outputs/marsh_bound_line_decomposed_dropped_arc_lines_64-core/area_split_1200m2_ratio10m/
```

Full-domain serial summary:

```text
final RiverMapper polygons scanned: 3238482
inner RiverMapper polygons: 7474
edge RiverMapper polygons: 3231008
skipped non-polygon/empty geometries: 0
inner area sum: 615324252.933 m^2
edge area sum: 385293498.498 m^2
```

## 8. MPI split command

Use MPI for the full domain to speed up geometry cleanup and classification.
Write to a separate output folder so existing serial results are not
overwritten:

```bash
cd /sciclone/data10/feiye/RiverMeshTools/RiverMapper

srun -n 16 /sciclone/home/feiye/mambaforge/envs/RMT/bin/python \
  Scripts/split_river_polys_by_area.py \
  --output-dir /sciclone/schism10/feiye/Marsh/Outputs/marsh_bound_line_decomposed_dropped_arc_lines_64-core/area_split_1200m2_ratio10m_mpi
```

MPI behavior:

- each rank processes one contiguous source-feature range;
- each rank writes temporary rank-local Shapefiles;
- rank 0 merges rank outputs in rank order;
- for the same inputs and thresholds, the MPI output should match the serial
  output exactly.

Current MPI output folder:

```text
/sciclone/schism10/feiye/Marsh/Outputs/marsh_bound_line_decomposed_dropped_arc_lines_64-core/area_split_1200m2_ratio10m_mpi/
```

Full-domain MPI summary:

```text
final RiverMapper polygons scanned: 3238482
inner RiverMapper polygons: 7474
edge RiverMapper polygons: 3231008
skipped non-polygon/empty geometries: 0
inner area sum: 615324252.933 m^2
edge area sum: 385293498.498 m^2
```

MPI output was checked against serial output:

```text
inner feature counts: 7474 vs 7474
edge feature counts: 3231008 vs 3231008
inner invalid geometries: 0 vs 0
edge invalid geometries: 0 vs 0
inner identical: True
edge identical: True
```

## 9. Bbox test command

For testing a small subset before running the full domain:

```bash
cd /sciclone/data10/feiye/RiverMeshTools/RiverMapper

/sciclone/home/feiye/mambaforge/envs/RMT/bin/python \
  Scripts/split_river_polys_by_area.py \
  --output-dir /sciclone/schism10/feiye/Marsh/Outputs/marsh_bound_line_decomposed_dropped_arc_lines_64-core/edge_arc_selection_test_box2 \
  --bbox -76.44147 37.24774 -76.34812 37.32748
```

The `--bbox` order is:

```text
MINX MINY MAXX MAXY
```

For lon/lat data this means:

```text
min longitude, min latitude, max longitude, max latitude
```

## 10. Notes

OpenMPI may print warnings like:

```text
mca_base_component_repository_open: unable to open mca_btl_openib ...
```

Those warnings were non-fatal in the current workflow.

The older selector-based scripts and temporary experiments were moved out of
the tracked script path. The current recommended split is the direct
area/perimeter split from `total_river_polys.shp`.
