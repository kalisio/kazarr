# kazarr

A lightweight **FastAPI** service that exposes endpoints to interact with **Zarr datasets** stored in a **Simple Storage Service (S3)**:

  - a **datasets** endpoint to explore available multi-dimensional arrays,
  - an **extraction** endpoint to slice and dice data,
  - a **probe** endpoint to query specific values at given coordinates,
  - an **isoline** endpoint to compute contour lines dynamically,
  - a **mesh** endpoint to get support mesh

## API

> [!TIP]
> You can find auto-generated documentation about API at endpoints `/docs` or `/redoc`

### /health (GET)

Check for service's health, return a json object with a single member `status`.

### /datasets (GET)

Return a list of all available Zarr datasets with their id and description.

The `datasets` endpoint accepts the following query parameters:

| Name          | Description                                                             | Optional | Default |
| ------------- | ----------------------------------------------------------------------- | :------: | ------- |
| `search_path` | Path to search for datasets. Paths are always returned from root folder |    ✓     |         |

#### /datasets/{dataset}/metadata (GET)

Return metadata (dimensions, variables, attributes) for a specific Zarr dataset.
The `dataset` parameter is expected to be the dataset id, that can be found with the previous endpoint.

The metadata also describes the grid of the dataset (`grid`) and the interpolation methods available on it (`interpolation`), see [Available interpolation methods](#available-interpolation-methods).

### /datasets/{dataset}/extract (GET)

Extracts a subset of the data based on a bounding box and a specific variable.

> [!WARNING]
> Large extractions may impact performance. Be mindful of the bounding box size for high-resolution datasets.

The `extract` endpoint accepts the following query parameters:

| Name                    | Description                                                                                                                                    | Optional | Default       |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | :------: | ------------- |
| `variable`              | The variable to extract. One of `variable` or `variables` is required.                                                                         |    ✓     |               |
| `variables`             | Several variables to extract together (repeated parameter, e.g. `variables=u&variables=v`), see [Several variables](#several-variables).        |    ✓     |               |
| `lon_min`               | Minimum longitude of the bounding box.                                                                                                         |    ✓     | `None`        |
| `lat_min`               | Minimum latitude of the bounding box.                                                                                                          |    ✓     | `None`        |
| `lon_max`               | Maximum longitude of the bounding box.                                                                                                         |    ✓     | `None`        |
| `lat_max`               | Maximum latitude of the bounding box.                                                                                                          |    ✓     | `None`        |
| `time`                  | The time value/slice to extract.                                                                                                               |    ✓     | `None`        |
| `level`                 | Value of the level to extract.                                                                                                                 |    ✓     | `None`        |
| `resolution_limit`      | Limit the amount of data for lat/lon axis (decimate)                                                                                           |    ✓     | `None`        |
| `format`                | Format of the extracted data (Supported: `raw`, `geojson`, `mesh`).                                                                            |    ✓     | `raw`         |
| `mesh_tile_size`        | When `format=mesh`, resample data with a grid of `mesh_tile_size`x`mesh_tile_size`                                                             |    ✓     | `None`        |
| `mesh_data_mapping`     | Whether the data of the mesh is on cells or on vertices. This will override the dataset configuration. (Supported values: 'vertices', 'cells') |    ✓     | `vertices`    |
| `is_3d`                 | If True, performs a full 3D volume extraction. If False and the dataset is 3D, a vertical coordinate must be provided.                         |    ✓     | `False`       |
| `level_min`             | Minimum vertical coordinate (altitude/depth) of the bounding box                                                                               |    ✓     | `None`        |
| `level_max`             | Maximum vertical coordinate (altitude/depth) of the bounding box                                                                               |    ✓     | `None`        |
| `inside_only`           | Return only the points inside the bounding box (or polygon) as a list of points (`shape`: number of points), whatever the type of grid. `false`: a regular grid returns the whole grid of the bounding box (`shape`: `[rows, columns]`) with `null` outside. Not available with `format=mesh` | ✓ | `true` (`false` with `format=mesh`) |
| `interp_vars`           | Variables to interpolate during extraction                                                                                                     |    ✓     | `[]`          |
| `interp_vars_method` | Method for variable/time interpolation (e.g. `linear`, `cubic`, ...). Overrides the default method (see [Interpolation defaults](#interpolation-defaults-and-precedence)) | ✓ | `linear` with `interp_time`/`interp_vars`, else `nearest` |
| `interp_vars_params`    | Parameters for variable interpolation (e.g. `method:linear`)                                                                                   |    ✓     | `None`        |
| `interp_time` | Whether to interpolate values on time dimension (linearly, unless `interp_vars_method` is given) or to get the closest time step. Shortcut to `interp_vars=YOUR_TIME_VARIABLE` | ✓ | `False` |
| `time_reduce`           | Collapse a time range (`time=start/end`) into a single field. Supported: `delta`, `sum`, `mean`, `min`, `max` (see below).                      |    ✓     | `None`        |
| `interp_spatial` | Whether to interpolate spatially: `true` = interpolate (`linear` unless `interp_spatial_method` is given), `false` = strict mode (no interpolation; for probes on point lists, the probe must match one of the points, see [Strict mode](#strict-mode-point-lists)), not set = `nearest` | ✓ | `None` |
| `interp_spatial_method` | The method to use for spatial interpolation (Supported: `nearest`, `linear`, `cubic`, `idw`, `rbf`). Takes precedence over `interp_spatial` | ✓ | `linear` with `interp_spatial=true`, else `nearest` |
| `interp_spatial_params` | Parameters for spatial interpolation (e.g. `padding:1.0`)                                                                                      |    ✓     | `padding:1.0` |
| `as_dims`               | If a variable has the same name as a dim, force query parameters in this list to be treated as dimensions                                      |    ✓     | `[]`          |

> [!IMPORTANT]
> You may need to specify additional non-generic variables or dimensions according to your dataset. To do so, you can add query parameters with `&my_additional_variable={VALUE}`

#### Several variables

Variables defined on the same grid (e.g. the `u` and `v` components of the wind) can be extracted together with the repeated `variables` parameter, instead of `variable`:

```
/datasets/{dataset}/extract?variables=u&variables=v&time=2026-01-01T06:00:00&lon_min=0&lat_min=40&lon_max=10&lat_max=50
```

The selection, the coordinates and the interpolation (mesh tiles included) are computed once, and the output holds the values of each variable:

- `raw`: the coordinates once, `values` and `variables` with one entry per variable (as with a single variable),
- `geojson`: one property per variable in each feature,
- `mesh`: the mesh once, `values` maps each variable to its values and `variables` each variable to its `bounds` (with a single variable, the output is unchanged: `values` and `bounds` at the root). A vertex is kept when at least one of the variables has a value,
- with `spatial_reduce`: one reduced value (per time step) per variable, `spatial_reduce.count` maps each variable to its number of values.

Errors:
- `INCOMPATIBLE_VARIABLES` (400): the variables do not have the same dimensions or vertical coordinate.
- `INVALID_QUERY_PARAMETERS` (400): both `variable` and `variables` are given.

#### Time reduction (`time_reduce`)

When `time` is a range (`start/end`), `extract` returns every time step of the range by default. With `time_reduce`, the range is collapsed into a single field instead, and the output has the same shape as a single-time extraction:

| Method  | Result                                                                  | Time steps loaded      |
| ------- | ----------------------------------------------------------------------- | ---------------------- |
| `delta` | Value at the end of the range minus value at its start. Null values are ignored: if one bound is null, the other one is returned (null only when both are) | Only the 2 bounds      |
| `sum`   | Sum over the range (NaN only where every step is NaN)                   | Every step of the range |
| `mean`  | Mean over the range (NaN ignored)                                       | Every step of the range |
| `min`   | Minimum over the range (NaN ignored)                                    | Every step of the range |
| `max`   | Maximum over the range (NaN ignored)                                    | Every step of the range |

`delta` is typically used for variables accumulated since the start of a forecast run (e.g. Météo-France `tp`), to get the accumulation over a period:

```
/datasets/{dataset}/extract?variable=tp&time=2026-01-01T06:00:00/2026-01-01T12:00:00&time_reduce=delta
```

The reduction only uses the dataset time steps **inside** the range (for `delta`, the first and last ones). Time interpolation is disabled when `time_reduce` is set: `interp_time`, and the time variable in `interp_vars`, are ignored. Spatial interpolation still applies.

The output contains a `time_reduce` property (at the root for `raw`, in the collection `properties` for `geojson`) describing the effective reduction:

```json
"time_reduce": { "method": "delta", "start": "2026-01-01T06:00:00.000000000", "end": "2026-01-01T12:00:00.000000000", "count": 2 }
```

Errors:
- `TIME_REDUCE_REQUIRES_TIME_RANGE` (400): `time` is missing or is a single value.
- `TIME_REDUCE_NOT_ENOUGH_STEPS` (400): the range resolves to less than 2 distinct time steps (`delta`) or to none (other methods).

### /datasets/{dataset}/extract (POST)

Same as the GET endpoint (same query parameters), restricted to the grid points inside a polygon, or on its boundary. The body holds the GeoJSON `polygon`, which can be:

- a `Polygon` or `MultiPolygon` geometry (holes allowed),
- a `Feature` holding one,
- a `FeatureCollection` of such features. They may share borders or overlap (e.g. neighbouring municipalities): the points inside at least one of them are selected, each point once.

```json
{
  "polygon": {
    "type": "FeatureCollection",
    "features": [
      { "type": "Feature", "geometry": { "type": "Polygon", "coordinates": [[[1.0, 43.0], [2.0, 43.0], [2.0, 44.0], [1.0, 44.0], [1.0, 43.0]]] } },
      { "type": "Feature", "geometry": { "type": "Polygon", "coordinates": [[[2.0, 43.0], [3.0, 43.0], [3.0, 44.0], [2.0, 44.0], [2.0, 43.0]]] } }
    ]
  }
}
```

The features are selected as a whole: the output does not tell which feature a point belongs to, and `spatial_reduce` returns a single value for all of them.

Errors:
- `INVALID_POLYGON` (400): unsupported or invalid geometry (e.g. self-intersection), or empty collection. For a feature of a collection, `payload.feature_index` is its index.
- `POLYGON_WITH_BOUNDING_BOX` (400): `lon_min`, `lat_min`, `lon_max` or `lat_max` is also given.
- `NO_DATA_IN_SELECTION` (400): no grid point is inside the polygon, e.g. when it is smaller than a grid cell.

### /datasets/{dataset}/probe (GET)

Retrieves the values of specified variables at a specific geographical location (point query).

The `probe` endpoint accepts the following query parameters:

| Name                    | Description                                                                                               | Optional | Default       |
| ----------------------- | --------------------------------------------------------------------------------------------------------- | :------: | ------------- |
| `variables`             | The list of variables to probe.                                                                           |    ✗     |               |
| `lon`                   | The longitude coordinate to probe.                                                                        |    ✗     |               |
| `lat`                   | The latitude coordinate to probe.                                                                         |    ✗     |               |
| `level`                 | The level coordinate to probe (if 3D data).                                                               |    ✓     | `None`        |
| `time`                  | The time value/slice to probe.                                                                            |    ✓     | `None`        |
| `interp_time` | Whether to interpolate values on time dimension (linearly, unless `interp_vars_method` is given) or to get the closest time step. Shortcut to `interp_vars=YOUR_TIME_VARIABLE` | ✓ | `False` |
| `interp_spatial` | Whether to interpolate spatially: `true` = interpolate (`linear` unless `interp_spatial_method` is given), `false` = strict mode (no interpolation; for probes on point lists, the probe must match one of the points, see [Strict mode](#strict-mode-point-lists)), not set = `nearest` | ✓ | `None` |
| `interp_spatial_method` | The method to use for spatial interpolation (Supported: `nearest`, `linear`, `barycentric`, `cubic`, `idw`, `rbf`, `polar_bilinear`, see [Linear interpolation on structured grids](#probe-spatial-interpolation-linear-interpolation-on-structured-grids) and [Polar grids](#probe-spatial-interpolation-polar-grids)). Takes precedence over `interp_spatial` | ✓ | `linear` with `interp_spatial=true`, else `nearest` |
| `interp_spatial_params` | Parameters for spatial interpolation (e.g. `padding:1.0`)                                                 |    ✓     | `padding:1.0` |
| `interp_vars`           | Variables to interpolate during probe                                                                     |    ✓     | `[]`          |
| `interp_vars_method` | Method for variable/time interpolation. Overrides the default method (see [Interpolation defaults](#interpolation-defaults-and-precedence)) | ✓ | `linear` with `interp_time`/`interp_vars`, else `nearest` |
| `interp_vars_params`    | Parameters for variable interpolation (e.g. `method:linear`)                                              |    ✓     | `None`        |
| `format`                | Format of the extracted data (Supported: `raw`, `geojson`).                                               |    ✓     | `raw`         |
| `as_dims`               | If a variable has the same name as a dim, force query parameters in this list to be treated as dimensions |    ✓     | `[]`          |

> [!IMPORTANT]
> You may need to specify additional non-generic variables or dimensions according to your dataset. To do so, you can add query parameters with `&my_additional_variable={VALUE}`

> [!TIP]
> You can request multiple variables at once by repeating the `variables` parameter in the query string (e.g., `?variables=temp&variables=wind`).

### /datasets/{dataset}/probes (POST)

Retrieves the values of specified variables at multiple geographical locations.

The `probes` endpoint accepts the following query parameters:

| Name                    | Description                                                                                               | Optional | Default       |
| ----------------------- | --------------------------------------------------------------------------------------------------------- | :------: | ------------- |
| `variables`             | The list of variables to probe.                                                                           |    ✗     |               |
| `time`                  | The time value/slice to probe.                                                                            |    ✓     | `None`        |
| `interp_time` | Whether to interpolate values on time dimension (linearly, unless `interp_vars_method` is given) or to get the closest time step. Shortcut to `interp_vars=YOUR_TIME_VARIABLE` | ✓ | `False` |
| `interp_spatial` | Whether to interpolate spatially: `true` = interpolate (`linear` unless `interp_spatial_method` is given), `false` = strict mode (no interpolation; for probes on point lists, the probe must match one of the points, see [Strict mode](#strict-mode-point-lists)), not set = `nearest` | ✓ | `None` |
| `interp_spatial_method` | The method to use for spatial interpolation (Supported: `nearest`, `linear`, `barycentric`, `cubic`, `idw`, `rbf`, `polar_bilinear`, see [Linear interpolation on structured grids](#probe-spatial-interpolation-linear-interpolation-on-structured-grids) and [Polar grids](#probe-spatial-interpolation-polar-grids)). Takes precedence over `interp_spatial` | ✓ | `linear` with `interp_spatial=true`, else `nearest` |
| `interp_spatial_params` | Parameters for spatial interpolation (e.g. `padding:1.0`)                                                 |    ✓     | `padding:1.0` |
| `interp_vars`           | Variables to interpolate during probe                                                                     |    ✓     | `[]`          |
| `interp_vars_method` | Method for variable/time interpolation. Overrides the default method (see [Interpolation defaults](#interpolation-defaults-and-precedence)) | ✓ | `linear` with `interp_time`/`interp_vars`, else `nearest` |
| `interp_vars_params`    | Parameters for variable interpolation (e.g. `method:linear`)                                              |    ✓     | `None`        |
| `format`                | Format of the extracted data (Supported: `raw`, `geojson`).                                               |    ✓     | `raw`         |
| `as_dims`               | If a variable has the same name as a dim, force query parameters in this list to be treated as dimensions |    ✓     | `[]`          |

The `probes` endpoint accepts the following body structures:

- List of points (return values for each requested time) with ad hoc structure:

```json
{
   "points": [{"lon": 5.35964198232827, "lat": 45.01486461788593, "level": 100.0}, {"lon": 7.79425497419718, "lat": 48.45134263206789, "level": 50.0}, ...],
   "times": ["2026-07-18T12:00:00", "2026-07-20T08:00:00/2026-07-20T22:00:00"]
}
```

- List of points with GeoJSON structure:

```json
{
   "type": "FeatureCollection",
   "times": ["2026-07-18T12:00:00", "2026-07-20T08:00:00/2026-07-20T22:00:00"],
   "features": [
      {
         "type": "Feature",
         "geometry": {
            "type": "Point",
            "coordinates": [5.35964198232827, 45.01486461788593]
         }
      },
      ...
   ]
}
```

- Path (one time per point) with ad hoc structure:

```json
{
   "path": [{"lon": 5.35964198232827, "lat": 45.01486461788593, "level": 100.0}, {"lon": 7.79425497419718, "lat": 48.45134263206789, "level": 50.0}],
   "times": ["2026-07-18T12:00:00", "2026-07-20T22:00:00"]
}
```

- Path with GeoJSON structure:

```json
{
   "type": "FeatureCollection",
   "features": [
      {
         "type": "Feature",
         "geometry": {
            "type": "LineString",
            "coordinates": [
               [5.35964198232827, 45.01486461788593],
               [7.7942597419718, 48.45134263206789]
            ]
         },
         "properties": {
            "times": ["2026-07-18T12:00:00", "2026-07-20T22:00:00"]
         }
      },
      ...
   ]
}
```

> [!TIP]
> For each point, the `level` property is optional.

> [!TIP]
> With "list of point" mode, if `times` is not provided, API will return every times

> [!IMPORTANT]
> Time ranges can't be used with "path" mode


### /datasets/{dataset}/isoline (GET)

Computes isolines (contour lines) for a given variable and specific thresholds.

The `isoline` endpoint accepts the following query parameters:

| Name                 | Description                                                                                                              | Optional | Default   |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------ | :------: | --------- |
| `variable`           | The variable to generate isolines for.                                                                                   |    ✗     |           |
| `thresholds`         | Thresholds for isoline generation: repeated values (`thresholds=0&thresholds=5`), or a range `min:max:step` (see below). |    ✗     |           |
| `thresholds_mode`    | How a range `min:max:step` is computed: `absolute` or `relative` (see below).                                            |    ✓     | `absolute` |
| `time`               | The time value to use for isoline generation.                                                                            |    ✓     | `None`    |
| `format`             | Format of the output (Supported: `raw`, `geojson`).                                                                      |    ✓     | `raw`     |
| `lon_min`            | Minimum longitude of the bounding box.                                                                                   |    ✓     | `None`    |
| `lat_min`            | Minimum latitude of the bounding box.                                                                                    |    ✓     | `None`    |
| `lon_max`            | Maximum longitude of the bounding box.                                                                                   |    ✓     | `None`    |
| `lat_max`            | Maximum latitude of the bounding box.                                                                                    |    ✓     | `None`    |
| `interp_time` | Whether to interpolate values on time dimension (linearly, unless `interp_vars_method` is given) or to get the closest time step. Shortcut to `interp_vars=YOUR_TIME_VARIABLE` | ✓ | `False` |
| `interp_vars_method` | Method for variable/time interpolation. Overrides the default method (see [Interpolation defaults](#interpolation-defaults-and-precedence)) | ✓ | `linear` with `interp_time`/`interp_vars`, else `nearest` |
| `interp_vars_params` | Parameters for variable interpolation (e.g. `method:linear`)                                                             |    ✓     | `None`    |
| `as_dims`            | If a variable has the same name as a dim, force query parameters in this list to be treated as dimensions                |    ✓     | `[]`      |

Thresholds can be defined as a range `min:max:step` (e.g. `thresholds=0:30:5`): thresholds are then the **multiples of `step`** between `min` and `max` (both inclusive), so that they are round values that stay the same from one time step (or bounding box) to another, **plus `min` and `max` themselves** when they are given and are not multiples of `step`:
- `thresholds=0:10:5` gives 0, 5, 10, and `thresholds=0.01:4.98:0.05` gives 0.01, 0.05, 0.1, ..., 4.95, 4.98.
- `min` and/or `max` can be omitted: the minimum and/or maximum value of the selected data (bounding box included) are then used to compute the multiples of `step`, but are not added themselves (e.g. data in [273.4, 296.2] with `thresholds=::5` gives 275, 280, ..., 295, and with `thresholds=271::10` gives 271, 280, 290).
- `step` is required and must be positive. A range can produce up to 1000 thresholds.

With `thresholds_mode=relative`, thresholds are `min + k * step` instead of the multiples of `step`, still plus `max` when it is given: `thresholds=3:15:5` gives 3, 8, 13, 15 (instead of 3, 5, 10, 15). `min` is then required (thresholds would otherwise move from one time step to another), and the mode can't be used with repeated values.

Output formats:
- `raw`: `{"<threshold>": [line, ...], ...}` where each line is a list of `[lon, lat]` points.
- `geojson`: a `FeatureCollection` with one feature per requested threshold, with `id` (index of the threshold) and `threshold` properties. The geometry is a `LineString` when the threshold has a single line, a `MultiLineString` when it has several. Thresholds without any isoline get an empty `MultiLineString`.

With a bounding box, isolines are computed on the smallest block of grid cells covering it (plus one cell of padding): on curvilinear grids, lines may exceed the bounding box.

> [!IMPORTANT]
> You may need to specify additional non-generic variables or dimensions according to your dataset. To do so, you can add query parameters with `&my_additional_variable={VALUE}`

### /datasets/{dataset}/select (GET)

You can select data in a generic way with this endpoint, as raw multi-dimensional arrays. If you just specify the `variable` parameter, you will get all the data, but you are free to add additional parameters to fix some variables/dimensions

The `select` endpoint accepts the following query parameters:
| Name                 | Description                                                                                               | Optional | Default   |
| -------------------- | --------------------------------------------------------------------------------------------------------- | :------: | --------- |
| `variable`           | The variable from which you want to select the data.                                                      |    ✗     |           |
| `interp_vars`        | Variables to interpolate during selection                                                                 |    ✓     | `[]`      |
| `interp_vars_method` | Method for variable/time interpolation. Overrides the default method (see [Interpolation defaults](#interpolation-defaults-and-precedence)) | ✓ | `linear` with `interp_time`/`interp_vars`, else `nearest` |
| `interp_vars_params` | Parameters for variable interpolation (e.g. `method:linear`)                                              |    ✓     | `None`    |
| `as_dims`            | If a variable has the same name as a dim, force query parameters in this list to be treated as dimensions |    ✓     | `[]`      |

### /datasets/{dataset}/mesh

Get only the support mesh of the dataset

The `mesh` endpoint accepts the following query parameters:
| Name                | Description                                                                                                                                                                                            | Optional | Default    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------: | ---------- |
| `format`            | The format of the extracted data (Currently supported: 'mesh', 'geojson'. Default to `mesh`)                                                                                                           |    ✓     | `mesh`     |
| `mesh_data_mapping` | Whether the data of the mesh is on cells or on vertices. This will override the dataset configuration. (Supported values: 'vertices', 'cells')                                                         |    ✓     | `vertices` |
| `is_3d`             | If True, generates a 3D volumetric mesh using the vertical coordinate defined in the dataset configuration if the dataset use a unique one, otherwise, see 'variable' and 'level_variable' parameters. | `False`  |
| `variable`          | The variable to base the mesh geometry on. Not mandatory if the dataset use a unique vertical coordinate.                                                                                              |  `None`  |
| `level_variable`    | The variable to use as level coordinate for the mesh geometry. This will override the dataset configuration and the 'variable' parameter.                                                              |  `None`  |

## Interpolation Overview

Interpolation is applied in four different scenarios:

1. **Xarray Variable/Time Interpolation**: Used when specifying `interp_vars` or `interp_time`.
   - *Supported methods*: `linear`, `nearest`, `zero`, `slinear`, `quadratic`, `cubic`, `quintic`, `polynomial`, `pchip`, `barycentric`, `krogh`, `akima`, `makima`.
   - *Parameters*: See the [Xarray documentation](https://docs.xarray.dev/en/latest/generated/xarray.DataArray.interp.html).
2. **Regular Grid Mesh Extraction**: Triggered by the `extract` endpoint on regular grid datasets, utilizing SciPy's `RegularGridInterpolator`.
   - *Supported methods*: `nearest`, `linear`, `cubic` (only with at least 4 points along every axis: longitude, latitude and level).
   - *Parameters*: See the [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html#scipy.interpolate.RegularGridInterpolator).
3. **Irregular Grid Mesh Extraction**: Triggered by the `extract` endpoint on irregular grid datasets using SciPy or custom methods.
   - *Supported methods*: `nearest`, `linear`, `cubic` (not for the extraction of a whole volume with levels defined on the grid nodes, nor with less than 4 levels), `rbf`, `idw`.
   - *Parameters*: For RBF, see the [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html).
   - **Special Cases for Level Interpolation:**
     - *1D Level Variables*: The level is interpolated by Xarray, linearly for `idw` and `rbf`.
     - *Multi-dimensional Level Variables*: Currently restricted to `linear` or `nearest` methods.
4. **Point Probing**: Used by the `probe` endpoint to retrieve values over time.
   - *Supported methods*: `nearest`, `linear` (on regular grids, and on structured irregular grids bilinear between the 4 corners of the grid cell, see [Linear interpolation on structured grids](#probe-spatial-interpolation-linear-interpolation-on-structured-grids)), `barycentric` (on regular and structured irregular grids, in the triangles of the grid), `idw` (Inverse Distance Weighting, on irregular grids and point lists) and, on polar grids, `polar_bilinear` (see [Polar grids](#probe-spatial-interpolation-polar-grids)). See [Available interpolation methods](#available-interpolation-methods) for the methods of every grid.
   - *Parameters*:
     - `k`: Number of nearest neighbors to use (k-nearest-neighbors selection). **Default strategy** when neither `k` nor `radius` is given.
     - `radius`: Maximum search radius for neighbors (radius-based selection). Only used when explicitly given; ignored if `k` is also given.
     - `level_scale`: Number of native level units treated as equivalent to 1 degree of horizontal distance, for datasets with an irregular (multi-dimensional) level variable. See [Probe Spatial Interpolation: Grid Cases](#probe-spatial-interpolation-grid-cases) below.
     - `power`: Distance weighting power.

### Probe Spatial Interpolation: Grid Cases

The `probe`/`probes` endpoints pick a different spatial interpolation strategy depending on how the dataset's grid and level are structured. This determines which parameters are relevant and why.

| Grid case                                                    | Horizontal resolution                                                                                        | Level resolution                                                                                                                                                                            | KD-tree? | Relevant `interp_spatial_params`       |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------: | ---------------------------------------- |
| **Regular grid** (1D `lon`/`lat` axes)                        | Direct axis-wise selection/interpolation (`nearest` or `linear`) along the `lon`/`lat` axes, independently. With `barycentric`: barycentric weights of the 3 nodes of the triangle of the grid containing the probe.      | Same: direct axis-wise selection/interpolation along the `level` axis, independently of `lon`/`lat`.                                                                                          |    No    | *(none — IDW params don't apply)*        |
| **Irregular horizontal grid + regular (1D) level**             | IDW over a KD-tree built from the horizontal points only. With `linear` on a structured grid (2D `lon`/`lat` arrays): bilinear weights of the 4 corners of the grid cell containing the probe; with `barycentric`: barycentric weights in the triangle of the grid containing it. | Resolved separately: linear/nearest interpolation along the shared `level` axis (like the regular grid case), applied per neighbor, independently of the horizontal IDW weights.              |  Yes (2D)  | `k` / `radius`, `power` (IDW only)       |
| **Irregular horizontal grid + irregular (multi-dim) level**    | IDW over a KD-tree built jointly from horizontal *and* level coordinates.                                        | Resolved jointly with the horizontal position: there is no shared level axis to interpolate along separately, since each grid point carries its own level value.                              |  Yes (4D)  | `k` / `radius`, `power`, `level_scale`   |

> [!TIP]
> A **regular grid** never needs a KD-tree at all: `lon` and `lat` (and `level`, if present) are independent 1D axes, so xarray resolves each one on its own, without ever computing a joint 2D/3D distance. This also means the pole-compression and antimeridian issues below simply don't apply to it.

For the two irregular-grid cases, a few implementation details worth knowing:

- **Cartographic (cartesian) conversion**: horizontal coordinates are projected onto the unit sphere as 3D cartesian `(x, y, z)` points before being fed to the KD-tree. This avoids two issues inherent to searching a raw `(lon, lat)` point cloud with a generic distance-based algorithm: the antimeridian discontinuity (-180°/180°) and the compression of longitude distances near the poles. `deg_to_chord_distance`/`chord_to_deg_distance` convert between real angular degrees and the tree's native (chord) distance — an exact conversion, valid at any angle, not an approximation.
- **`level_scale` and radians (irregular level only)**: combining horizontal degrees with a vertical axis in raw physical units (meters, hPa, ...) in a single distance metric is meaningless without first making them comparable. `level_scale` converts the level axis into "degree-equivalents" (how many native level units count as 1 horizontal degree). That degree-equivalent value is then converted to radians before being stored in the KD-tree, to match the scale of the cartesian `(x, y, z)` chord coordinates (which are themselves radian-scale, not degree-scale) — otherwise the level axis would still dominate (or be dominated by) the spatial axes in the tree's own distance ordering, biasing which neighbors get selected. This bakes `level_scale` into neighbor *selection* itself (both `k` and `radius` modes), not just the final IDW weighting.
- **`k` vs `radius`**: `k` selects a fixed number of nearest neighbors (via `cKDTree.query`); `radius` instead selects every neighbor within a given distance (via `cKDTree.query_ball_point`), which can vary per point. `k` is the default, since it never risks an empty neighbor search on a sparse patch of the grid; passing `radius` opts into distance-bounded selection instead. If both are given, `k` takes precedence.

### Probe Spatial Interpolation: Polar grids

`interp_spatial_method=polar_bilinear` performs a bilinear interpolation in polar coordinates (range, azimuth) on polar (radar like) grids. It is only available on the `probe`/`probes` endpoints.

- **Grid structure**: it relies on the structure of the polar grid (center, azimuth of every beam, range of every gate), detected by the conversion tool and stored in the dataset metadata (`polar_grid`; the `grid.polar` field of the `metadata` endpoint tells whether it is available). Datasets which are not polar grids, or which were converted before this detection was added, return a `BAD_SELECTION` error: convert them again.
- **Interpolation**: the geodesic (WGS84) range and azimuth of the probe from the center locate its polar cell, whose 4 nodes are weighted bilinearly in range and azimuth. Missing (`NaN`) nodes are ignored, the weights of the others being renormalized.
- **Boundaries**: probes beyond the last gate, or outside the sector of a non full circle grid, are outside the grid (`LOCATION_OUT_OF_BOUNDS`). Probes closer to the center than the first gate are interpolated between the two surrounding beams, at the first gate.
- **Limitations**: levels defined on the grid nodes (multi-dimensional level variable) and polar grids with several horizontal grids (e.g. several radar elevations) are not supported.

### Probe Spatial Interpolation: Linear interpolation on structured grids

On structured irregular grids (curvilinear or radial grids, whose `lon`/`lat` are 2D arrays), `interp_spatial_method=linear` (and `interp_spatial=true`) interpolates the probes bilinearly between the 4 corners of the grid cell containing them, as on regular grids:

- **Interpolation**: the position `(s, t)` of the probe in its cell is found by inverting the bilinear mapping of the cell; its corners are weighted `(1-s)(1-t)`, `s(1-t)`, `st` and `(1-s)t`. The value equals the node values on the nodes, varies linearly along the cell edges, and reproduces fields varying linearly in space.
- **Geometry**: the cell is mapped to the plane tangent to the probe (gnomonic projection of the unit sphere, where the cell edges are straight lines), so that the interpolation is continuous from a cell to the next one, across the antimeridian or near the poles too. Full circle radial grids are interpolated across their seam.
- **Missing values**: missing (`NaN`) nodes are ignored, the weights of the others being renormalized.
- **Boundaries**: probes outside the cells of the grid (beyond its edges, in its holes, or in the empty disk around the center of a radial grid) are outside the grid (`LOCATION_OUT_OF_BOUNDS`). With data on cells (`mesh_data_on_cells`), the interpolation cells join the cell centers: the outer half cells are outside, as for interpolation on regular grids.
- **No cells**: point lists, and probes at a level with levels defined on the grid nodes (multi-dimensional level variable), have no cells: `linear` is rejected there (`BAD_SELECTION`), use `idw` (`interp_spatial=true` uses it).
- **Radial grids**: on polar grids, `linear` is close to `polar_bilinear` but not equal: its cells have straight edges, while `polar_bilinear` interpolates along the range and azimuth of the beams.

`interp_spatial_method=barycentric` interpolates the probes in the triangles of the grid instead: every cell `(j, i)` is split in 2 triangles along its `(j, i)`-`(j+1, i+1)` diagonal, as in the meshes returned by the `mesh` endpoint, and the value of a probe is the barycentric combination of the 3 nodes of its triangle (piecewise linear interpolation). It matches what the meshes display, but depends on the diagonal: where the field varies strongly from a node to the next (e.g. at the center of a cell whose diagonal corners have the same value), it differs from `linear`. Geometry, missing values, boundaries and data on cells are handled as for `linear`. It is only available on the `probe`/`probes` endpoints, for regular grids and for structured irregular grids without levels defined on the grid nodes (`BAD_SELECTION` otherwise).

On regular grids, `barycentric` uses the same triangles as the meshes too: every cell is split along the diagonal joining its node of lower longitude and latitude indices to its node of higher ones, whatever the order of the axes (e.g. decreasing latitudes). The weights are computed in the longitude / latitude plane, as the bilinear interpolation of `linear`, and global grids are interpolated across the antimeridian.

### Interpolation defaults and precedence

Interpolation can be requested either with a boolean or with an explicit method. An explicit method always takes precedence:

| Parameters | Effective method |
| --- | --- |
| `interp_vars_method=...` | that method, for the time (`interp_time`) and the `interp_vars` |
| `interp_time=true` and/or `interp_vars=...`, no `interp_vars_method` | `linear` |
| none of them | `nearest` (closest time step / coordinate value) |
| `interp_spatial_method=...` | that method |
| `interp_spatial=true`, no `interp_spatial_method` | `linear`, or `idw` where `linear` is not available (probes on point lists, or at a level with levels defined on the grid nodes): the `interp_spatial_default` of the [metadata](#available-interpolation-methods) |
| `interp_spatial=false`, or no `interp_spatial` | `nearest` |

When the time is not interpolated, probes report the dataset time steps actually used, not the requested times.

### Available interpolation methods

The spatial interpolation methods available depend on the grid of the dataset and on the operation. A method which is not available is rejected with a `BAD_SELECTION` error listing the available ones: no method silently falls back to another one.

| Grid | Probe | Probe at a level, levels on the grid nodes | Extract | Extract a volume, levels on the grid nodes |
| --- | --- | --- | --- | --- |
| Regular (1D `lon`/`lat` axes) | `nearest`, `linear`, `barycentric` | | `nearest`, `linear`, `cubic` | |
| Structured irregular (2D+ `lon`/`lat` arrays) | `nearest`, `linear`, `barycentric`, `idw`, and `polar_bilinear` on polar grids | `nearest`, `idw` | `nearest`, `linear`, `cubic`, `idw`, `rbf` | `nearest`, `linear`, `idw`, `rbf` |
| Point list (1D `lon`/`lat` sharing their dimension) | `nearest`, `idw` | `nearest`, `idw` | `nearest`, `linear`, `cubic`, `idw`, `rbf` | `nearest`, `linear`, `idw`, `rbf` |

`cubic` also needs at least 4 points along every 1D axis it interpolates (longitude and latitude of regular grids, regular levels).

The `metadata` endpoint returns them for every dataset:

```json
"grid": {"type": "structured", "polar": false, "levels": "irregular"},
"interpolation": {
  "spatial": {
    "probe": {"methods": ["nearest", "linear", "barycentric", "idw"], "default": "nearest", "interp_spatial_default": "linear"},
    "probe_at_level": {"methods": ["nearest", "idw"], "default": "nearest", "interp_spatial_default": "idw"},
    "extract": {"methods": ["nearest", "linear", "cubic", "idw", "rbf"], "default": "nearest", "interp_spatial_default": "linear"},
    "extract_volume": {"methods": ["nearest", "linear", "idw", "rbf"], "default": "nearest", "interp_spatial_default": "linear"}
  },
  "vars": {"methods": ["linear", "nearest", "zero", "slinear", "..."], "default": "nearest", "interp_default": "linear"}
}
```

- `grid.type`: `regular`, `structured` (structured irregular grid), `point_list` or `unstructured`; `grid.polar`: whether `polar_bilinear` is available; `grid.levels`: `none`, `regular` (1D level coordinate) or `irregular` (levels defined on the grid nodes).
- `probe_at_level` and `extract_volume` (`is_3d=true` without a level) are only given for datasets with levels.
- `default`: the method used without `interp_spatial` nor `interp_spatial_method`; `interp_spatial_default`: the method used with `interp_spatial=true`.
- `vars`: the methods of `interp_vars_method` (time and variables interpolation), available on every dataset; `default`: the method used without `interp_time`, `interp_vars` nor `interp_vars_method`; `interp_default`: the method used with `interp_time` or `interp_vars` and no `interp_vars_method`.
- Datasets with several level variables report the most constraining one (levels on the grid nodes if any).

### Strict mode (point lists)

With `interp_spatial=false` (and no `interp_spatial_method` other than `nearest`), a probe on a **point list** dataset must match one of the points of the list instead of taking the value of the nearest one. A point matches when both its longitude and its latitude are within `tolerance` degrees of the probe (longitudes are compared modulo 360, so the `[0, 360]` and `[-180, 180]` conventions both work). The tolerance is set with `interp_spatial_params=tolerance:VALUE` (default `1e-5`, about 1 m).

A probe matching no point is handled like a probe outside a grid:

- single probe (`/probe`): `400 LOCATION_OUT_OF_BOUNDS` (or `TIME_AND_LOCATION_OUT_OF_BOUNDS`), whose payload includes the `nearest_point` of the list as a hint;
- batch (`/probes`): `null` values and a `LOCATION_OUT_OF_BOUNDS` entry in `errors` for that point.

On other grid types, `interp_spatial=false` simply means `nearest` (probes outside the grid are already reported).

### Supplying Interpolation Parameters

For the `extract` and `probe` endpoints, you can pass interpolation options using the `interp_spatial_params` or `interp_vars_params` query parameters. Here is an example:

`interp_spatial_params=padding:0.5,neighbors:5,smoothing:0.0,kernel:thin_plate_spline`

- `padding`: A coefficient extending the requested bounding box to include contextual data for interpolation. This helps prevent boundary artifacts near tiles.
- `tolerance`: In [strict mode](#strict-mode-point-lists), maximum difference in degrees, per axis, between a probe and a point of a point list for them to match (default `1e-5`).
- *Other parameters*: Specific to the chosen interpolation method.

## Configuring

### Environment variables

| Variable              | Description                                                                                               | Default value |
| --------------------- | --------------------------------------------------------------------------------------------------------- | ------------- |
| PORT                  | The port to be used when exposing the service                                                             | 8000          |
| HOSTNAME              | The hostname to be used when exposing the service                                                         | localhost     |
| AWS_ACCESS_KEY_ID     | Access key ID of the S3 in which zarr data is stored                                                      |               |
| AWS_SECRET_ACCESS_KEY | Secret access key of the S3 in which zarr data is stored                                                  |               |
| AWS_DEFAULT_REGION    | Region of the S3 in which zarr data is stored                                                             |               |
| AWS_ENDPOINT_URL      | Endpoint URL of the S3 in which zarr data is stored                                                       |               |
| BUCKET_NAME           | The name of the bucket in which zarr data is stored                                                       |               |
| DATASETS_PATH         | Path to the JSON file containing datasets description                                                     | datasets.json |
| CACHE_DIR             | Path to the directory where cache will be stored. Cache will not be used if this variable is not provided |               |
| CACHE_SIZE            | Max size of cache folder (e.g. 1024KB, 512MB, 4GB)                                                        | 512MB         |
| LRU_CACHE_SIZE        | Max number of datasets kept in the in-memory `lru_cache`                                                  | 5             |
| KDTREE_MAX_CACHE_SIZE | Max number of cKDTree cached                                                                              | 10            |
| GZIP_COMPRESSION_LEVEL | Compression level of the responses, from 1 (fastest) to 9 (smallest). `0` disables compression (e.g. when a reverse proxy already compresses) | 1             |
| DASK_NUM_WORKERS      | Number of threads of the dask scheduler **per request** (dask creates a pool for each thread computing a request). Memory usage grows with it (each thread decompresses its own zarr chunks) | 2             |
| MALLOC_ARENA_MAX      | Max number of glibc heaps so that freed memory goes back to the system           | 2             |
| MALLOC_MMAP_THRESHOLD_ | Size (in bytes) above which glibc allocates with `mmap`, which gives memory back when freed. | 1048576       |
| DATASET_VERSION_TTL   | Duration (in seconds) during which the last modification date of a dataset stored on S3 is reused instead of being requested again. A dataset updated on S3 is seen by the API after at most this delay. `0` disables it | 5             |
| COORDS_PRELOAD_MAX_SIZE | Max total size of the coordinates (lon, lat, time, level) of a dataset loaded in memory when it is opened, so that they are not read again on each request (e.g. 1024KB, 256MB, 1GB). `0` disables it | 256MB         |

> [!IMPORTANT]
> With some S3 provider, some errors about checksum calculation can occur (error: `botocore.exceptions.ClientError: An error occurred (InvalidArgument) when calling the PutObject operation: x-amz-content-sha256 must be UNSIGNED-PAYLOAD, or a valid sha256 value.`). In that case, you should set `AWS_REQUEST_CHECKSUM_CALCULATION` environment variable to `when_required`

## Usage

### Manual build

You can build the image with the following command:

```bash
docker build -t <your-image-name> .
```

And then start the service with:

```bash
docker run -p 8000:8000 <your-image-name>
```

### Run locally

#### With `uv`

To create an environment with `uv`, run these commands :

```bash
uv sync

uv run main.py
```

> [!TIP]
> If you also want to be able to execute tests, you will need to add `--group test` to the `uv sync` command

#### With `conda` (Anaconda)

To create an environment with Anaconda, run these commands :

```bash
conda create -y -n kazarr_env python=3.11
```

```bash
conda install -y -n kazarr_env -c conda-forge \
  fastapi \
  uvicorn \
  xarray \
  zarr \
  numpy \
  pyproj \
  dask \
  s3fs \
  matplotlib \
  pyvista=0.47.1 \
  vtk-base=9.5.2 \
  scipy \
  uvloop \
  diskcache \
  loguru
```

```bash
conda activate kazarr_env
```

```bash
python main.py
```

#### Local S3

You can run a local object storage with S3-compliant API using [garage](https://garagehq.deuxfleurs.fr/) with CLI access using [s3cmd](https://s3tools.org/s3cmd) (`pipx install s3cmd`).

First, generate a secret with `openssl rand -base64 32` and create a garage configuration file:
```toml
metadata_dir = "/home/luc/Development/GeoData/s3-meta"
data_dir = "/home/luc/Development/GeoData/s3"
db_engine = "sqlite"

replication_factor = 1

rpc_bind_addr = "[::]:3901"
rpc_public_addr = "127.0.0.1:3901"
rpc_secret = "your secret"

[s3_api]
s3_region = "localhost"
api_bind_addr = "[::]:3900"
root_domain = ".s3.garage.localhost"

[s3_web]
bind_addr = "[::]:3902"
root_domain = ".web.garage.localhost"
index = "index.html"
```
Then launch the server with `garage -c ./garage.toml server` in a terminal and get your node ID in another terminal with `garage -c ./garage.toml status`.

Create the layout of your cluster with `garage -c ./garage.toml layout assign -z localhost -c 500G nodeID && garage -c ./garage.toml layout apply --version 1`.

Create a bucket with `garage -c ./garage.toml bucket create zarr-data`.

Create an access key with `garage -c ./garage.toml key create zarr-data-key`.

Allow the key to access your bucket `garage -c ./garage.toml bucket allow --read --write --owner zarr-data --key zarr-data-key`.

Create a s3cmd configuration file:
```
[default]
access_key = your-key-id
secret_key = your-key-secret
host_base = http://localhost:3900
host_bucket = http://localhost:3900
use_https = False
```
Then synchronize any data from your local file system to garage with `s3cmd -c ./s3cmd.cfg sync ./zarr-data/ s3://zarr-data`.

## Load tests

The `perf` folder contains load tests based on [Locust](https://locust.io/), used to measure latencies and memory usage under concurrent requests (e.g. before and after a change of the caches or of the dask configuration).

By default, `perf/run.py`:
1. generates synthetic datasets (a regular grid and a curvilinear grid) in `perf/data/<size>`, once per size preset (`small`, `medium` or `large`),
2. starts a local server on these datasets, with the given environment variables,
3. sends requests from concurrent users (metadata, probe, probes, extract with or without bbox, isoline) during the given duration,
4. samples the memory (RSS) of the server processes before, during and after the load,
5. writes a report in `perf/results/<name>`: `summary.md`, `summary.json`, `memory.csv`, `memory.png` and the raw Locust CSV files.

```bash
uv run --group perf python -m perf.run --size medium --users 20 --duration 60s --name baseline
```

Main options (see `python -m perf.run --help`):

| Option | Description | Default |
|---|---|---|
| `--size` | Size of the synthetic datasets (`small`, `medium`, `large`) | `small` |
| `-u`, `--users` | Number of concurrent users | `10` |
| `-r`, `--spawn-rate` | Users started per second | `2` |
| `-t`, `--duration` | Load duration (e.g. `30s`, `5m`) | `60s` |
| `--scenarios` | Scenario weights, e.g. `probe=5,isoline=2` | all scenarios |
| `-w`, `--workers` | Number of uvicorn workers of the local server | `1` |
| `--env KEY=VALUE` | Environment variable of the local server (repeatable) | |
| `--memory-limit` | Memory limit in MB, drawn on the graph and compared to the peak | |
| `--host`, `--datasets` | Target a running instance with its own datasets (`id1,id2:variable`), without memory sampling | |

Two reports can be compared with:

```bash
uv run --group perf python -m perf.compare perf/results/baseline perf/results/lru1
```

## Contributing

Please read the [Contributing file](https://github.com/kalisio/k2/blob/master/.github/CONTRIBUTING.md) for details on our code of conduct, and the process for submitting pull requests to us.

## Versioning

We use [SemVer](https://semver.org/) for versioning. For the versions available, see the tags on this repository.

## Preparing Datasets

An extra tool allow you to generate Zarr datasets from NetCDF or GRIB2 files. For more detail, check the [conversion tool](./conversion_tool/README.md)

## Authors

This project is sponsored by

![Kalisio](https://s3.eu-central-1.amazonaws.com/kalisioscope/kalisio/kalisio-logo-black-256x84.png)

## License

This project is licensed under the MIT License - see the [license file](./LICENSE.md) for details.
