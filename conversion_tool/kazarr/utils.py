import json
import logging
import math
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None
try:
    import eccodes
except ImportError:
    eccodes = None
import fsspec
import numpy as np
import s3fs
import zarr
from botocore.exceptions import NoCredentialsError
from dask import array as da
from dask.utils import parse_bytes

from kazarr.exceptions import (
    ConfigurationError,
    DatasetConfigurationError,
    DatasetError,
    MissingEnvironmentVariableError,
)
from kazarr.s3.upload_stats import register_stats_s3_filesystem

S3_PREFIX = "s3://"
BUCKET_NAME_ENV_VAR = "BUCKET_NAME"
LON_VARIABLE_KEY = "variables.lon"
LAT_VARIABLE_KEY = "variables.lat"
LEVEL_VARIABLE_KEY = "variables.level"
TIME_VARIABLE_KEY = "variables.time"
CHUNK_SIZE_KEY = "chunk_size"
CHUNKS_KEY = "chunks"
# Small enough for a map (one time, one level) to read little more than what it
# displays, large enough to keep the number of objects written to S3 low.
DEFAULT_CHUNK_SIZE_MB = 16

logger = logging.getLogger(__name__)

# Make every "s3://" path (including the one xarray/zarr build internally
# from storage_options in dataset.to_zarr()) resolve through
# kazarr.s3.upload_stats._StatsS3FileSystem, so --s3-upload-stats sees every
# S3 request Kazarr makes, not just ones going through get_s3_filesystem()
# below. See kazarr/s3/upload_stats.py for details.
register_stats_s3_filesystem()


def get_s3_storage_options(config, path=None):
    if path and not path.startswith(S3_PREFIX):
        return {}

    storage_options = get_ci(config, "storage_options", default={})

    # Default timeouts
    connect_timeout = get_ci(config, "s3.connect_timeout", 300)
    read_timeout = get_ci(config, "s3.read_timeout", 300)

    # Default retry policy: makes the S3 client resilient to transient
    # network errors during writes (connection resets, read/connect
    # timeouts, 5xx, throttling). Note this does NOT cover S3's
    # "IncompleteBody" error -- botocore never treats it as retryable
    # regardless of this config (verified against botocore's retry
    # conditions).
    retries_max_attempts = get_ci(config, "s3.retries_max_attempts")
    if retries_max_attempts is None:
        retries_max_attempts = int(os.environ.get("AWS_MAX_ATTEMPTS", "6"))
        retries_max_attempts = retries_max_attempts - 1  # With env variable, initial request counts as 1 attempt, so subtract 1 to get max retries
    retries_mode = get_ci(config, "s3.retries_mode", os.environ.get("AWS_RETRY_MODE", "adaptive"))

    # Ensure client_kwargs exists
    config_kwargs = storage_options.get("config_kwargs", {})
    config_kwargs.setdefault("connect_timeout", connect_timeout)
    config_kwargs.setdefault("read_timeout", read_timeout)
    config_kwargs.setdefault(
        "retries", {"max_attempts": retries_max_attempts, "mode": retries_mode}
    )
    config_kwargs.setdefault(
        "request_checksum_calculation",
        get_ci(
            config,
            "s3.request_checksum_calculation",
            os.environ.get("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required"),
        ),
    )
    config_kwargs.setdefault(
        "response_checksum_validation",
        get_ci(
            config,
            "s3.response_checksum_validation",
            os.environ.get("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required"),
        ),
    )
    storage_options["config_kwargs"] = config_kwargs

    # Ensure authentication
    if "anon" not in storage_options:
        storage_options["anon"] = False

    s3_storage_class = get_ci(config, "s3_storage_class")
    if s3_storage_class:
        s3_additional_kwargs = storage_options.get("s3_additional_kwargs", {})
        s3_additional_kwargs.setdefault("StorageClass", s3_storage_class)
        storage_options["s3_additional_kwargs"] = s3_additional_kwargs

    return storage_options


def get_s3_filesystem(config, path=None):
    # Goes through fsspec's registry (rather than instantiating
    # s3fs.S3FileSystem directly) so this also benefits from the
    # --s3-upload-stats instrumentation registered in kazarr/s3/upload_stats.py.
    return fsspec.filesystem("s3", **get_s3_storage_options(config, path))


# Load JSON file
def load_json(path="datasets.json", config=None):
    config = config or {}
    if path.startswith(S3_PREFIX):
        path = path[5:]
        fs = get_s3_filesystem(config, path)
        bucket = os.getenv(BUCKET_NAME_ENV_VAR)
        if bucket is None:
            raise MissingEnvironmentVariableError(BUCKET_NAME_ENV_VAR)
        try:
            with fs.open(os.path.join(bucket, path), "r") as f:
                datasets = json.load(f)
        except NoCredentialsError:
            raise ConfigurationError("S3 credentials not found.")
        except Exception as e:
            raise ConfigurationError("Unable to access S3: " + str(e))
    else:
        try:
            with open(path, "r") as f:
                datasets = json.load(f)
        except Exception as e:
            raise ConfigurationError("Unable to access local file: " + str(e))
    return datasets


# Load dataset configuration by name
def load_dataset_config(
    dataset_name, datasets_path="datasets.json", template_path="templates.json"
):
    datasets = load_json(datasets_path)

    if dataset_name not in datasets:
        raise DatasetError(f"Dataset {dataset_name} not found.")

    template = datasets[dataset_name].get("template")
    if template:
        templates = load_json(template_path)
        if template in templates:
            datasets[dataset_name] = merge(templates[template], datasets[dataset_name])
    return datasets[dataset_name]


# Deep merge two dicts
def merge(src, dest):
    for key, value in src.items():
        if isinstance(value, dict):
            # get node or create one
            node = dest.setdefault(key, {})
            merge(value, node)
        else:
            dest[key] = value
    return dest


# Convert camelCase to snake_case
def camel_to_snake(string):
    if not string:
        return string
    return "".join(["_" + char.lower() if char.isupper() else char for char in string])


# Convert snake_case to camelCase
def snake_to_camel(string):
    if not string:
        return string
    components = string.split("_")
    return components[0] + "".join(x.title() for x in components[1:])


# Deep get from nested dict (mimic lodash get)
def dget(d, key, default=None):
    keys = key.split(".")
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default.copy() if isinstance(default, dict) else default
    return d


# Get value (case insensitive) from dict with camelCase or snake_case key
def get_ci(d, key, default=None, message=None):
    value = dget(d, key)
    if value is not None:
        return value
    value = dget(d, snake_to_camel(key))
    if value is not None:
        return value
    if message is not None and default is None:
        raise ValueError(message)
    return default


# Print duration since start_time with message
def log_duration(start_time, message):
    duration = time.time() - start_time
    logger.info("{%s} %s", f"{duration:.2f}s", message)


def get_optimal_chunks_for_zarr(data_array, target_bytes, fixed_chunks=None):
    """Dask's automatic chunks of about target_bytes, for the variables without
    spatial dimensions. The dimensions of fixed_chunks keep their size."""
    fixed_chunks = fixed_chunks or {}
    sizes = dict(zip(data_array.dims, data_array.shape, strict=True))
    chunks = tuple(
        _clamp_chunk(fixed_chunks[dim], sizes[dim]) if dim in fixed_chunks else "auto"
        for dim in data_array.dims
    )
    dask_chunks = da.core.normalize_chunks(
        chunks,
        shape=data_array.shape,
        limit=target_bytes,
        dtype=data_array.dtype,
        previous_chunks=None,
    )
    return {dim: dask_chunks[i][0] for i, dim in enumerate(data_array.dims)}


def _clamp_chunk(size, dim_size):
    """-1 stands for the whole dimension."""
    return dim_size if size == -1 else min(size, dim_size)


def _variable_dims(dataset, config, key):
    """Dimensions of the variable that the config key (e.g. variables.lon)
    refers to, or [] if the config does not define it or the dataset lacks it."""
    if not config:
        return []
    try:
        name = get_dataset_config_value(dataset, config, key)
    except (ValueError, KeyError, DatasetError, DatasetConfigurationError):
        return []
    if isinstance(name, str) and name in dataset.variables:
        return list(dataset[name].dims)
    return []


def get_dimension_roles(dataset, config):
    """Spatial, time and level dimensions of the dataset, deduced from the lon,
    lat, time and level variables of the config. Spatial dimensions are the
    dimensions of lon and lat: (latitude, longitude) for a regular grid, (y, x)
    for a curvilinear grid, (node,) for an unstructured mesh."""
    spatial = list(
        dict.fromkeys(
            _variable_dims(dataset, config, LON_VARIABLE_KEY)
            + _variable_dims(dataset, config, LAT_VARIABLE_KEY)
        )
    )
    time = [
        d for d in _variable_dims(dataset, config, TIME_VARIABLE_KEY) if d not in spatial
    ]
    level = [
        d
        for d in _variable_dims(dataset, config, LEVEL_VARIABLE_KEY)
        if d not in spatial and d not in time
    ]
    return {"spatial": spatial, "time": time, "level": level}


def get_geospatial_chunks(variable, roles, target_bytes, fixed_chunks=None):
    """Chunks of about target_bytes suited to maps, which read one time and one
    level over a spatial window, or None if the variable has no spatial dimension.

    - When a map (the whole spatial extent at one time and one level) is larger
      than target_bytes, the other dimensions get chunks of 1 and the spatial
      extent is split into tiles of about target_bytes.
    - Otherwise, a chunk holds the whole spatial extent, and as many times then
      levels as fit in target_bytes, so that a time series reads few chunks.

    The dimensions of fixed_chunks keep their size (-1 for the whole dimension),
    and the other ones share what is left of target_bytes."""
    sizes = dict(zip(variable.dims, variable.shape, strict=True))
    spatial = [d for d in roles["spatial"] if d in sizes]
    if not spatial or 0 in sizes.values():
        return None

    chunks = {
        dim: _clamp_chunk(size, sizes[dim])
        for dim, size in (fixed_chunks or {}).items()
        if dim in sizes
    }
    fixed_bytes = variable.dtype.itemsize * math.prod(chunks.values())
    free_spatial = [d for d in spatial if d not in chunks]
    map_bytes = fixed_bytes * math.prod(sizes[d] for d in free_spatial)

    if free_spatial and map_bytes > target_bytes:
        # Tiles of about the same number of points along each spatial dimension,
        # with chunks of the same size along a dimension (except the last one)
        side = max((target_bytes / fixed_bytes) ** (1 / len(free_spatial)), 1)
        for dim in free_spatial:
            chunks[dim] = math.ceil(sizes[dim] / math.ceil(sizes[dim] / side))
    else:
        for dim in free_spatial:
            chunks[dim] = sizes[dim]
        count = max(1, int(target_bytes // map_bytes))
        others = roles["time"] + roles["level"] + list(variable.dims)
        for dim in dict.fromkeys(d for d in others if d in sizes and d not in chunks):
            chunks[dim] = min(sizes[dim], count)
            count = max(1, count // chunks[dim])

    return {dim: chunks.get(dim, 1) for dim in variable.dims}


def get_fixed_chunks(config):
    """Chunk size of some dimensions, from the 'chunks' config parameter, e.g.
    {"step": 1, "isobaricInhPa": 1}. -1 stands for the whole dimension."""
    chunks = get_ci(config, CHUNKS_KEY) if config else None
    if chunks is None:
        return {}
    if not isinstance(chunks, dict):
        raise ConfigurationError(
            f"Invalid '{CHUNKS_KEY}' config parameter: {chunks!r}. "
            'Expected a mapping from dimension names to chunk sizes, e.g. {"time": 1}.'
        )
    for dim, size in chunks.items():
        if isinstance(size, bool) or not isinstance(size, int) or (size < 1 and size != -1):
            raise ConfigurationError(
                f"Invalid '{CHUNKS_KEY}' config parameter for dimension '{dim}': {size!r}. "
                "Expected a positive integer, or -1 for the whole dimension."
            )
    return chunks


def get_chunk_size_mb(dataset, config):
    """Target size of the Zarr chunks in MiB, from the 'chunk_size' config
    parameter: a number of MiB (16) or a size string ("16MiB", "1GB")."""
    chunk_size = get_dataset_config_value(
        dataset, config, CHUNK_SIZE_KEY, default=DEFAULT_CHUNK_SIZE_MB
    )
    try:
        if isinstance(chunk_size, str):
            chunk_size_mb = parse_bytes(chunk_size) / (1024**2)
        else:
            chunk_size_mb = float(chunk_size)
    except (TypeError, ValueError) as e:
        raise ConfigurationError(
            f"Invalid '{CHUNK_SIZE_KEY}' config parameter: {chunk_size!r}. "
            'Expected a number of MiB (16) or a size ("16MiB", "1GB").'
        ) from e
    if chunk_size_mb <= 0:
        raise ConfigurationError(
            f"Invalid '{CHUNK_SIZE_KEY}' config parameter: {chunk_size!r}. It must be positive."
        )
    return chunk_size_mb


def rechunk_if_needed(
    dataset, target_size_mb=DEFAULT_CHUNK_SIZE_MB, tolerance=0.3, config=None
):
    """Rechunk the variables to chunks of about target_size_mb.

    The variables with spatial dimensions (see get_dimension_roles, which needs
    the config) get chunks suited to maps (see get_geospatial_chunks). The other
    ones are rechunked by Dask when their chunks are not uniform, or their size
    is not within target_size_mb +/- tolerance. The 'chunks' config parameter
    fixes the chunk size of some dimensions for all the variables."""
    roles = get_dimension_roles(dataset, config)
    fixed_chunks = get_fixed_chunks(config)
    target_bytes = int(target_size_mb * 1024**2)

    for var_name, variable in dataset.variables.items():
        if variable.chunks is None:
            continue

        current_chunks = {dim: c[0] for dim, c in zip(variable.dims, variable.chunks, strict=True)}
        # Last chunk is often smaller, so we ignore it for the uniformity check
        is_uniform = all(
            len(set(dim_chunks[:-1])) <= 1 for dim_chunks in variable.chunks
        )

        new_chunks = get_geospatial_chunks(variable, roles, target_bytes, fixed_chunks)
        if new_chunks is None:
            bytes_per_chunk = math.prod(current_chunks.values()) * variable.dtype.itemsize
            current_chunk_mb = bytes_per_chunk / (1024**2)
            # Small chunks can only be merged if the variable is split in several chunks
            is_split = any(len(dim_chunks) > 1 for dim_chunks in variable.chunks)
            chunks_too_small = is_split and current_chunk_mb < target_size_mb * (
                1 - tolerance
            )
            chunks_too_large = current_chunk_mb > target_size_mb * (1 + tolerance)
            sizes = dict(zip(variable.dims, variable.shape, strict=True))
            fixed_differ = any(
                current_chunks[dim] != _clamp_chunk(size, sizes[dim])
                for dim, size in fixed_chunks.items()
                if dim in sizes
            )
            if is_uniform and not (chunks_too_small or chunks_too_large or fixed_differ):
                continue
            new_chunks = get_optimal_chunks_for_zarr(variable, target_bytes, fixed_chunks)
        elif is_uniform and new_chunks == current_chunks:
            continue

        logger.info(
            "Rechunking variable '%s' to %s (%.1f MiB per chunk)",
            var_name,
            new_chunks,
            math.prod(new_chunks.values()) * variable.dtype.itemsize / 1024**2,
        )
        rechunked = variable.chunk(new_chunks)
        # Chunks inherited from a source Zarr store would conflict with the new ones
        rechunked.encoding.pop("chunks", None)
        dataset[var_name] = rechunked

    return dataset


def add_to_clean_config(config, clean_type, paths):
    if "clean" not in config:
        config["clean"] = {
            "used_paths": set(),
            "generated_paths": set(),
            "idx_folders": set(),
        }
        add_to_global_config_update(config, "clean")

    if clean_type not in ["used_paths", "generated_paths", "idx_folders"]:
        raise ValueError(f"Invalid clean type: {clean_type}")

    config["clean"][clean_type].update(paths if isinstance(paths, list) else [paths])
    return config


# Prefix of the files generated by merge_grib, never used as inputs of another merge
CONCATENATED_GRIB_PREFIX = "concatenated_"


def merge_grib(folder_path, output_filename, config, glob_search_pattern="*.grib2"):
    logger.info('Merging GRIB files in "%s" into "%s"', folder_path, output_filename)
    if os.path.exists(os.path.join(folder_path, output_filename)):
        os.remove(os.path.join(folder_path, output_filename))

    # Remove .idx files if they exist, as they are not needed for the merge and can cause issues
    for idx_file in Path(folder_path).glob(f"{output_filename}*.idx"):
        os.remove(idx_file)

    folder = Path(folder_path)
    # Skip files generated by previous merges, which would duplicate the messages they contain
    files = sorted(
        file
        for file in folder.glob(glob_search_pattern)
        if not file.name.startswith(CONCATENATED_GRIB_PREFIX)
    )

    if not files:
        return config

    config = add_to_clean_config(config, "used_paths", [str(file) for file in files])

    with open(folder / output_filename, "wb") as output_file:
        for file in files:
            with open(file, "rb") as input_file:
                shutil.copyfileobj(input_file, output_file)

    config = add_to_clean_config(
        config, "generated_paths", os.path.join(folder_path, output_filename)
    )
    config = add_to_clean_config(config, "idx_folders", folder_path)

    logger.info(
        '> Completed merging GRIB files (%d) into "%s"', len(files), output_filename
    )

    return config


def timestamp_to_datetime(timestamp):
    try:
        ts = float(timestamp)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid timestamp format: {timestamp}")

    if ts < 1e11:
        divisor = 1.0  # Seconds
    elif ts < 1e14:
        divisor = 1e3  # Milliseconds
    elif ts < 1e17:
        divisor = 1e6  # Microseconds
    else:
        divisor = 1e9  # Nanoseconds

    return datetime.fromtimestamp(ts / divisor, tz=UTC)


def parse_datetime(date_input, date_format=None):
    if isinstance(date_input, np.datetime64):
        return date_input

    if isinstance(date_input, (int, float)) and (
        date_format is None or date_format == "timestamp"
    ):
        dt_obj = timestamp_to_datetime(date_input)
        return np.datetime64(dt_obj)

    if isinstance(date_input, datetime):
        return np.datetime64(date_input)

    if isinstance(date_input, bytes):
        date_input = date_input.decode("utf-8")
    else:
        date_input = str(date_input)

    if date_format is None:
        try:
            dt_obj = datetime.fromisoformat(date_input).replace(tzinfo=UTC) # Set timezone to UTC as linter suggested
        except ValueError:
            raise ValueError(
                f"Invalid datetime string format: {date_input}. Please provide a valid date_format."
            )
    else:
        dt_obj = datetime.strptime(date_input, date_format).replace(tzinfo=UTC) # Set timezone to UTC as linter suggested

    # Remove timezone information to ensure compatibility with np.datetime64
    if dt_obj.tzinfo is not None:
        dt_obj = dt_obj.replace(tzinfo=None)

    return np.datetime64(dt_obj)


def init_store_as_secondary(dataset, new_dataset, config):
    store_as_secondary = get_ci(config, "store_as_secondary", default=False)
    secondary_tag = get_ci(config, "secondary_tag")

    if store_as_secondary:
        if "secondary_datasets" not in config:
            config["secondary_datasets"] = {}
            add_to_global_config_update(config, "secondary_datasets")
        if secondary_tag and secondary_tag in config["secondary_datasets"]:
            logger.warning(
                "Secondary dataset tag '%s' already exists in config. Overwriting it with the newly loaded dataset.",
                secondary_tag,
            )
        elif not secondary_tag:
            secondary_tag = f"secondary_{len(config.get('secondary_datasets', {})) + 1}"
            config["secondary_tag"] = secondary_tag

        config["secondary_datasets"][secondary_tag] = new_dataset
    else:
        dataset = new_dataset
    return dataset, config


def update_store_as_secondary(dataset, config):
    store_as_secondary = get_ci(config, "store_as_secondary", default=False)
    secondary_tag = get_ci(config, "secondary_tag")

    if store_as_secondary and secondary_tag:
        config["secondary_datasets"][secondary_tag] = dataset
    return dataset, config


def get_redundant_dimensions(dataset, variable, tolerance=1e-6):
    redundant_dims = []
    if variable not in dataset:
        return redundant_dims

    for dim in dataset[variable].dims:
        if dataset[variable].sizes[dim] == 1:
            redundant_dims.append(dim)
            continue

        data_slice = dataset[variable].isel({dim: 0})
        abs_diff = abs(dataset[variable] - data_slice)
        if float(abs_diff.max(skipna=True)) <= tolerance:
            redundant_dims.append(dim)
    return redundant_dims


def get_attr_value(dataset, key, variable=None):
    if not isinstance(key, str):
        raise TypeError("Attribute key must be a string.")

    if not key.startswith("ATTRS.") and not key.startswith("ATTRIBUTES."):
        return key

    key = key.split(".", 1)[1]
    if variable is not None and key in dataset[variable].attrs:
        return dataset[variable].attrs[key]
    elif key in dataset.attrs:
        return dataset.attrs[key]
    else:
        raise ValueError(
            f"Key '{key}' not found in variable '{variable}' or dataset attributes."
        )


def get_arg_value(config, key):
    if not isinstance(key, str):
        raise TypeError("Argument key must be a string.")

    if not key.startswith("ARGS."):
        return key

    arg = get_ci(config, key)
    if arg is not None:
        return arg
    else:
        raise ValueError(
            f"Key '{key}' not found in ARGS. You can pass additional arguments using the --args option in the command line."
        )


def resolve_args(data, config):
    if isinstance(data, dict):
        return {k: resolve_args(v, config) for k, v in data.items()}
    elif isinstance(data, list):
        return [resolve_args(v, config) for v in data]
    elif isinstance(data, str) and data.startswith("ARGS."):
        return get_arg_value(config, data)
    return data


def get_dataset_config_value(
    dataset, config, key, default=None, error_message=None, variable=None
):
    if not isinstance(key, str):
        raise TypeError("Config key must be a string.")

    value = get_ci(config, key, default=default, message=error_message)
    if value is not None and isinstance(value, str):
        value = get_arg_value(config, value)
        return get_attr_value(dataset, value, variable=variable)
    return value


def get_spatial_variables(dataset, config):
    lon_var = get_ci(config, LON_VARIABLE_KEY)
    lat_var = get_ci(config, LAT_VARIABLE_KEY)
    level_var = get_ci(config, LEVEL_VARIABLE_KEY)

    spatial_vars = set()
    for var in [lon_var, lat_var, level_var]:
        if isinstance(var, str):
            if var.startswith(("ATTRS.", "ATTRIBUTES.")):
                try:
                    target = get_attr_value(dataset, var)
                    spatial_vars.add(target)
                except ValueError:
                    spatial_vars.update(get_attr_value_over_all_variables(dataset, var))
            elif var in dataset:
                spatial_vars.add(var)
            else:
                raise DatasetError(
                    f"Spatial variable '{var}' not found in dataset variables."
                )
        else:
            raise DatasetConfigurationError(
                f"Spatial variable '{var}' must be a string referencing a variable name or an attribute (e.g., 'ATTRS.lon') in the dataset."
            )
    return spatial_vars


def get_attr_value_over_all_variables(dataset, key):
    values = []
    for var in dataset.variables:
        try:
            value = get_attr_value(dataset, key, variable=var)
            if value is not None:
                values.append(value)
        except ValueError:
            continue
    return values


def add_to_global_config_update(config, key):
    if "global_config_update" not in config:
        config["global_config_update"] = []
    if key not in config["global_config_update"]:
        config["global_config_update"].append(key)
    return config


def get_valid_template_args(template_args):
    valid_args = {}
    for arg in template_args:
        if "=" in arg:
            key, value = arg.split("=", 1)

            # Try to convert value to int or float if possible
            try:
                if "." in value:
                    value = float(value)
                else:
                    value = int(value)
            except ValueError:
                pass  # Keep as string if conversion fails

            # Test if the value is a list or dictionary, and display warning message
            # as it is not supported in the current implementation
            try:
                parsed_value = json.loads(value)
                if isinstance(parsed_value, (list, dict)):
                    logger.warning(
                        "Template argument '%s' has a value that is a list or dictionary. This is not supported. Ignoring.",
                        arg,
                    )
                    continue
            except (ValueError, TypeError):
                pass  # Not a JSON string, continue

            valid_args[key] = value
        else:
            logger.warning(
                "Invalid template argument '%s'. Expected format 'key=value'. Ignoring.",
                arg,
            )
    return valid_args


def load_custom_eccodes(custom_codes_path=None):
    if eccodes is None:
        logger.debug("ecCodes not installed; skipping custom ecCodes loading.")
        return

    codes_env_var = "ECCODES_DEFINITION_PATH"
    codes_env_var_value = os.getenv(codes_env_var)
    if custom_codes_path is None:
        custom_codes_path = os.getenv("CUSTOM_ECCODES_PATH")

    if custom_codes_path and not os.path.isdir(custom_codes_path):
        # Explicitly provided path does not exist or is not a directory, log a warning and ignore it
        logger.warning(
            "Custom ecCodes path '%s' does not exist or is not a directory. Ignoring.",
            custom_codes_path,
        )
        return
    elif not custom_codes_path:
        # Fallback to passive default custom codes path if env var not provided
        custom_codes_path = "./custom_eccodes/"

    if os.path.isdir(custom_codes_path):
        abs_custom_path = os.path.abspath(custom_codes_path)

        def add_path_to_env_var(env_var_value, new_path):
            if env_var_value is None:
                return new_path
            elif new_path not in env_var_value.split(":"):
                return f"{new_path}:{env_var_value}"
            return env_var_value

        if codes_env_var_value is None:
            default_path = eccodes.codes_definition_path()
            codes_env_var_value = add_path_to_env_var(default_path, abs_custom_path)
        elif abs_custom_path not in codes_env_var_value.split(":"):
            codes_env_var_value = add_path_to_env_var(
                codes_env_var_value, abs_custom_path
            )
    if codes_env_var_value:
        os.environ[codes_env_var] = codes_env_var_value
        if hasattr(eccodes, "codes_set_definitions_path"):
            eccodes.codes_set_definitions_path(codes_env_var_value)


CONVERSION_START_TIME_KEY = "conversion_start_time"


def _peak_rss_mib():
    """Peak resident memory of the current process since it started, in MiB,
    or None when it cannot be measured (Windows)."""
    # On Linux, ru_maxrss is kept across fork and exec: a Dask worker would
    # report the peak of the process that spawned it. VmHWM is not.
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024  # KiB
    except OSError:
        pass
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, KiB on Linux
    return peak / 1024**2 if sys.platform == "darwin" else peak / 1024


def get_conversion_metrics(config, save_start_time):
    """Duration and peak memory of the conversion, stored in the history of
    the dataset. The duration runs from the start of the pipeline (or of the
    save when it is unknown) to now. The memory is the peak of the process
    since it started, plus the peak of each Dask worker when a distributed
    client runs (an upper bound, since they may not peak at the same time)."""
    now = time.time()
    start_time = config.get(CONVERSION_START_TIME_KEY, save_start_time)
    metrics = {
        "duration_s": round(now - start_time, 2),
        "save_duration_s": round(now - save_start_time, 2),
    }
    peak = _peak_rss_mib()
    if peak is not None:
        try:
            from distributed import get_client

            workers = get_client().run(_peak_rss_mib)
            peak += sum(v for v in workers.values() if v is not None)
        except (ImportError, ValueError):  # No distributed client
            pass
        except Exception as e:
            logger.debug("Could not read the peak memory of Dask workers: %s", e)
        metrics["peak_memory_mib"] = round(peak, 1)
    return metrics


def dataset_exists(path, config):
    if path.startswith(S3_PREFIX):
        target_fs = get_s3_filesystem(config, path)
        return target_fs.exists(path)
    return os.path.exists(path)


def get_dataset_history(path, config):
    try:
        if path.startswith(S3_PREFIX):
            fs = get_s3_filesystem(config, path)
            s3_store = s3fs.S3Map(root=path, s3=fs, check=False)
            store = zarr.open_group(store=s3_store, mode="r")
        else:
            store = zarr.open_group(store=path, mode="r")
        return store.attrs.get("kazarr", {}).get("history", [])
    except Exception as e:
        logger.debug("Could not read history from %s: %s", path, e)
        return []


def update_dataset_history(path, config, history):
    try:
        if path.startswith(S3_PREFIX):
            fs = get_s3_filesystem(config, path)
            s3_store = s3fs.S3Map(root=path, s3=fs, check=False)
            store = zarr.open_group(store=s3_store, mode="a")
        else:
            store = zarr.open_group(store=path, mode="a")
        existing_kazarr = store.attrs.get("kazarr", {})
        existing_kazarr["history"] = history
        store.attrs["kazarr"] = existing_kazarr
    except Exception as e:
        logger.warning("Could not update history for %s: %s", path, e)
