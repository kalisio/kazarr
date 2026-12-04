import asyncio
import copy
import datetime
import json
import os
import threading
import time
from functools import lru_cache

import s3fs
import xarray as xr
import zarr
from botocore.exceptions import NoCredentialsError
from diskcache import Cache
from loguru import logger as log
from zarr.abc.store import Store
from zarr.core.buffer import Buffer, BufferPrototype

from src import exceptions
from src.utils.data import dget, get_dataset_level_vars

ZARR_EXTENSION = ".zarr"
S3_PREFIX = "s3://"
BUCKET_NAME_ENV_VAR = "BUCKET_NAME"
CACHE_LIMIT_MARGIN = 0.9  # 90% of the specified cache size limit
LRU_CACHE_SIZE_ENV_VAR = "LRU_CACHE_SIZE"
DEFAULT_LRU_CACHE_SIZE = 5
DASK_CHUNKS_ENV_VAR = "DASK_CHUNKS"
# Duration, in seconds, during which the last modification date of a dataset
# stored on S3 is reused instead of being requested again (0 disables it).
# A dataset updated on S3 is then seen by the API after at most this delay.
DATASET_VERSION_TTL_ENV_VAR = "DATASET_VERSION_TTL"
DEFAULT_DATASET_VERSION_TTL = 5
# Above this number of entries, expired versions are purged from the cache
DATASET_VERSION_CACHE_PURGE_SIZE = 1000
# Max total size of the coordinates (lon, lat, time, level) of a dataset loaded in
# memory when the dataset is opened, so that they are not read again from the
# storage on each request (0 disables it)
COORDS_PRELOAD_MAX_SIZE_ENV_VAR = "COORDS_PRELOAD_MAX_SIZE"
DEFAULT_COORDS_PRELOAD_MAX_SIZE = "256MB"

# S3 roots (bucket + datasets path) for which the access has been confirmed.
# Only a success is kept: a failed check (e.g. a transient network error) is
# done again on the next request.
_s3_access_confirmed = set()
# dataset_id -> (expiration time, last modification date)
_dataset_versions = {}
_dataset_versions_lock = threading.Lock()


def get_lru_cache_size():
    cache_size = os.getenv(LRU_CACHE_SIZE_ENV_VAR, str(DEFAULT_LRU_CACHE_SIZE))
    try:
        return max(0, int(cache_size))
    except ValueError:
        return DEFAULT_LRU_CACHE_SIZE


def get_dask_chunks():
    """Dask chunking of opened datasets. By default the zarr chunks are kept
    ("native"): reading a value only loads the zarr chunk containing it, while
    "auto" merges them into blocks of ~128MB that are loaded entirely."""
    if os.getenv(DASK_CHUNKS_ENV_VAR, "native").lower() == "auto":
        return "auto"
    return {}


def get_datasets_path():
    return os.getenv("DATASETS_PATH", "/")


# S3 filesystem of the process, see get_s3_filesystem()
_s3_filesystem: tuple[int, s3fs.S3FileSystem] | None = None
_s3_filesystem_lock = threading.Lock()


def get_s3_filesystem():
    """Return the S3 filesystem used to access datasets.

    fsspec caches filesystem instances per process and, by default, each
    instance caches directory listings forever (``use_listings_cache=True``,
    ``listings_expiry_time=None``). With several replicas, each process would
    then keep the bucket tree it saw first, so datasets added or removed later
    would show up on some replicas only. Listings are therefore always fetched
    from S3; dataset contents remain cached by ``_load_versioned`` and
    ``S3CachedStore``.

    fsspec also caches one instance per thread, and never releases them. Each
    instance creates its own S3 client, which loads the botocore service models
    (about 13 MB). Requests run in threads that are regularly replaced (idle
    anyio workers, dask pools), so the memory grew with every new thread. A
    single instance is shared by all the threads of the process instead: its
    calls run in the event loop thread of fsspec, whatever the calling thread.
    """
    global _s3_filesystem
    pid = os.getpid()
    with _s3_filesystem_lock:
        if _s3_filesystem is None or _s3_filesystem[0] != pid:
            _s3_filesystem = (
                pid,
                s3fs.S3FileSystem(
                    anon=False, use_listings_cache=False, skip_instance_cache=True
                ),
            )
        return _s3_filesystem[1]


def get_dataset_version_ttl():
    ttl = os.getenv(DATASET_VERSION_TTL_ENV_VAR, str(DEFAULT_DATASET_VERSION_TTL))
    try:
        return max(0.0, float(ttl))
    except ValueError:
        return DEFAULT_DATASET_VERSION_TTL


def s3_credentials_exists():
    bucket = os.getenv(BUCKET_NAME_ENV_VAR)
    if bucket is None:
        return False
    s3_root = os.path.join(bucket, get_datasets_path())
    if s3_root in _s3_access_confirmed:
        return True
    s3_store = get_s3_filesystem()
    try:
        s3_store.ls(s3_root)
    except NoCredentialsError:
        return False
    except Exception:
        return False
    _s3_access_confirmed.add(s3_root)
    return True


def get_coords_preload_max_size():
    max_size = os.getenv(
        COORDS_PRELOAD_MAX_SIZE_ENV_VAR, DEFAULT_COORDS_PRELOAD_MAX_SIZE
    )
    if max_size.strip() == "0":
        return 0
    size = get_cache_size_bytes(max_size)
    return (
        size
        if size is not None
        else get_cache_size_bytes(DEFAULT_COORDS_PRELOAD_MAX_SIZE)
    )


def preload_coordinates(dataset):
    """Load the lon, lat, time and level variables of a dataset in memory.

    Opened with dask, these variables are otherwise read again from the
    storage on each request (e.g. 2D lon/lat arrays of curvilinear grids, or a
    time coordinate that is not an index, read several times per request when
    selecting the time).
    Index coordinates are already in memory. Variables are loaded in this
    order until the size limit is reached.
    """
    max_size = get_coords_preload_max_size()
    if max_size <= 0:
        return dataset
    config = dataset.attrs.get("kazarr", {})
    names = [
        dget(config, "variables.lon"),
        dget(config, "variables.lat"),
        dget(config, "variables.time"),
    ]
    level_vars = get_dataset_level_vars(dataset, config)
    if isinstance(level_vars, str):
        names.append(level_vars)
    elif isinstance(level_vars, dict):
        names.extend(level_vars.keys())

    loaded_coords, loaded_vars = {}, {}
    total_size = 0
    for name in dict.fromkeys(names):
        if name is None or name not in dataset or name in dataset.indexes:
            continue
        nbytes = dataset[name].nbytes
        if total_size + nbytes > max_size:
            log.info(
                "[KAZARR] Variable {name} ({size} bytes) not preloaded: size limit reached",
                name=name,
                size=nbytes,
            )
            continue
        target = loaded_coords if name in dataset.coords else loaded_vars
        target[name] = dataset[name].compute()
        total_size += nbytes
    if loaded_coords:
        dataset = dataset.assign_coords(loaded_coords)
    if loaded_vars:
        dataset = dataset.assign(loaded_vars)
    return dataset


# Internal cached loader — keyed by (path, version) so that updating a dataset
# on S3 (which changes its last_modified timestamp) automatically creates a new
# lru_cache entry and discards the stale xarray Dataset object.
@lru_cache(maxsize=get_lru_cache_size())
def _load_versioned(path, version):
    if not s3_credentials_exists():
        try:
            dataset = xr.open_zarr(
                os.path.join(get_datasets_path().rstrip("/"), path),
                chunks=get_dask_chunks(),
            )
        except Exception:
            raise exceptions.DatasetNotFound(path.replace(ZARR_EXTENSION, ""))
        return preload_coordinates(dataset)

    bucket = os.getenv(BUCKET_NAME_ENV_VAR)
    if bucket is None:
        raise exceptions.GenericInternalError(
            f"{BUCKET_NAME_ENV_VAR} environment variable not set."
        )
    try:
        cache_size = os.getenv("CACHE_SIZE", "512MB")
        cache_path = os.getenv("CACHE_DIR")
        use_cache = (
            cache_path is not None
            and cache_path != ""
            and get_cache_size_bytes(cache_size) is not None
        )
        if not use_cache:
            store = s3fs.S3Map(
                root=os.path.join(
                    bucket, get_datasets_path(), path.replace(S3_PREFIX, "")
                ),
                s3=get_s3_filesystem(),
            )
        else:
            dataset_id = path.replace(S3_PREFIX, "")
            # Use version (last_modified) to salt the diskcache namespace so
            # stale chunks from a previous dataset version are never returned.
            cache_namespace = f"{dataset_id}_{version}" if version else dataset_id
            store = S3CachedStore(
                s3_root=os.path.join(bucket, get_datasets_path(), dataset_id),
                cache_dir=cache_path,
                dataset_id=cache_namespace,
                expiry_seconds=60 * 60 * 24 * 7 * 4,
            )

        # Will try to open consolidated metadata first (https://docs.xarray.dev/en/latest/generated/xarray.open_zarr.html#xarray.open_zarr)
        # Will try to determine zarr_format (v2 or v3) automatically
        # chunks must be defined to enable dask lazy loading
        dataset = preload_coordinates(xr.open_zarr(store, chunks=get_dask_chunks()))
    except NoCredentialsError:
        raise exceptions.GenericInternalError("S3 credentials not found.")
    except zarr.errors.GroupNotFoundError:
        raise exceptions.DatasetNotFound(path.replace(ZARR_EXTENSION, ""))
    except Exception as e:
        raise exceptions.GenericInternalError("Unable to access S3: " + str(e))
    return dataset


def load(path):
    """Open a Zarr dataset, using last_modified as a version key to invalidate
    the in-memory lru_cache whenever the dataset is updated on S3."""
    dataset_id = path.replace(ZARR_EXTENSION, "").replace(S3_PREFIX, "")
    version = get_dataset_last_modified(dataset_id)
    return _load_versioned(path, version)


# Load JSON file from S3
def load_json(path):
    s3_store = get_s3_filesystem()
    bucket = os.getenv(BUCKET_NAME_ENV_VAR)
    if bucket is None:
        raise exceptions.GenericInternalError(
            f"{BUCKET_NAME_ENV_VAR} environment variable not set."
        )
    try:
        with s3_store.open(os.path.join(bucket, path), "r") as f:
            datasets = json.load(f)
    except NoCredentialsError:
        raise exceptions.GenericInternalError("S3 credentials not found.")
    except Exception as e:
        raise exceptions.GenericInternalError("Unable to access S3: " + str(e))
    return datasets


# Datasets are identified by their path relative to the datasets folder, without leading slash,
# eg 'forecasts/arpege/0.25', which is also accepted with a leading slash
def get_dataset_id(dataset_path):
    return dataset_path.lstrip("/")


def find_datasets(path="/"):
    if not s3_credentials_exists():
        datasets = []
        full_path = (
            os.path.join(get_datasets_path().rstrip("/"), path.lstrip("/")) or "."
        )
        log.info("[KAZARR] Searching datasets in path: {path}", path=full_path)
        for root, dirs, _ in os.walk(full_path):
            for dirname in dirs:
                if dirname.endswith(ZARR_EXTENSION):
                    found_path = os.path.join(root, dirname)
                    datasets.append(
                        get_dataset_id(
                            found_path.replace(get_datasets_path(), "").replace(
                                ZARR_EXTENSION, ""
                            )
                        )
                    )
        return datasets

    # Search all folders recursively that ends with .zarr
    s3_store = get_s3_filesystem()
    bucket = os.getenv(BUCKET_NAME_ENV_VAR)
    if bucket is None:
        raise exceptions.GenericInternalError(
            f"{BUCKET_NAME_ENV_VAR} environment variable not set."
        )
    datasets = []
    try:
        for root, dirs, _ in s3_store.walk(
            os.path.join(bucket, get_datasets_path().rstrip("/"), path.lstrip("/"))
        ):
            for dirname in dirs[:]:
                if dirname.endswith(ZARR_EXTENSION):
                    found_path = f"{root}/{dirname}"
                    datasets.append(
                        get_dataset_id(
                            found_path.replace(
                                os.path.join(bucket, get_datasets_path().rstrip("/")),
                                "",
                            ).replace(ZARR_EXTENSION, "")
                        )
                    )
                    dirs.remove(dirname)
    except NoCredentialsError:
        raise exceptions.GenericInternalError("S3 credentials not found.")
    except Exception as e:
        raise exceptions.GenericInternalError("Unable to access S3: " + str(e))
    return datasets


def load_datasets(search_path=None):
    search_path = search_path if search_path is not None else ""
    return find_datasets(search_path)


# Load a dataset and its configuration from its ID
def load_dataset(dataset_path):
    dataset = load(get_dataset_id(dataset_path) + ZARR_EXTENSION)
    config = copy.deepcopy(dataset.attrs.get("kazarr", {}))
    return dataset, config


def get_dataset_last_modified(dataset_id: str) -> os.stat_result | str | None:
    dataset_id = get_dataset_id(dataset_id)
    path = dataset_id + ZARR_EXTENSION
    if not s3_credentials_exists():
        full_path = os.path.join(get_datasets_path().rstrip("/"), path)
        try:
            return datetime.datetime.fromtimestamp(
                os.path.getmtime(full_path), tz=datetime.UTC
            )
        except Exception:
            return None

    bucket = os.getenv(BUCKET_NAME_ENV_VAR)
    if bucket is None:
        return None

    ttl = get_dataset_version_ttl()
    now = time.monotonic()
    with _dataset_versions_lock:
        cached = _dataset_versions.get(dataset_id)
    if cached is not None and cached[0] > now:
        return cached[1]

    try:
        last_modified = _get_s3_dataset_last_modified(bucket, path)
    except FileNotFoundError:
        log.info(
            f"[Kazarr] Could not get last modified date for {dataset_id}: dataset not found on S3."
        )
        last_modified = None
    except Exception as e:
        # Not cached: the date is requested again on the next call
        log.warning(f"[Kazarr] Could not get last modified date for {dataset_id}: {e}")
        return None

    if ttl > 0:
        with _dataset_versions_lock:
            if len(_dataset_versions) >= DATASET_VERSION_CACHE_PURGE_SIZE:
                for key in [k for k, v in _dataset_versions.items() if v[0] <= now]:
                    del _dataset_versions[key]
            _dataset_versions[dataset_id] = (now + ttl, last_modified)
    return last_modified


def _get_s3_dataset_last_modified(bucket, path):
    s3_store = get_s3_filesystem()
    s3_path = os.path.join(bucket, get_datasets_path().lstrip("/"), path)
    # Often .zmetadata is updated when dataset changes.
    # refresh=True bypasses the s3fs listings cache, which could hold an
    # outdated date once the dataset directory has been listed.
    try:
        info = s3_store.info(os.path.join(s3_path, ".zmetadata"), refresh=True)
    except FileNotFoundError:
        # Fallback to the directory itself
        info = s3_store.info(s3_path, refresh=True)
    return info.get("LastModified")


# Convert cache size string (e.g., "1024MB") to bytes
def get_cache_size_bytes(cache_size_str):
    size_unit = cache_size_str[-2:].upper()
    size_value = cache_size_str[:-2]
    try:
        size = int(size_value)
    except ValueError:
        return None
    if size_unit == "KB":
        size_bytes = size * 1024
    elif size_unit == "MB":
        size_bytes = size * 1024 * 1024
    elif size_unit == "GB":
        size_bytes = size * 1024 * 1024 * 1024
    else:
        return None
    return size_bytes


class S3CachedStore(Store):
    def __init__(
        self,
        s3_root: str,
        cache_dir: str,
        dataset_id: str = "",
        expiry_seconds: int = 60 * 60 * 24 * 7 * 4,
    ):
        super().__init__(read_only=True)
        self.s3_root = s3_root.rstrip("/")
        self.s3 = get_s3_filesystem()
        self.expiry_seconds = expiry_seconds
        self.dataset_id = dataset_id.strip("/")

        cache_size_str = os.getenv("CACHE_SIZE", "512MB")
        max_size_bytes = get_cache_size_bytes(cache_size_str) or (512 * 1024 * 1024)

        # To avoid overflow, we set the cache size limit to 90% of the specified size
        max_size_bytes = int(max_size_bytes * CACHE_LIMIT_MARGIN)

        self.cache = Cache(
            directory=cache_dir,
            size_limit=max_size_bytes,
            eviction_policy="least-recently-used",
        )

    def __dask_tokenize__(self):
        # xarray tokenizes the store when opening a dataset. By default dask
        # pickles it, and unpickling the S3 filesystem creates a new instance
        # (with its own S3 client) cached by fsspec for the current thread.
        return (type(self).__name__, self.s3_root, self.cache.directory, self.dataset_id)

    @property
    def supports_writes(self) -> bool:
        return False

    @property
    def supports_deletes(self) -> bool:
        return False

    @property
    def supports_listing(self) -> bool:
        return True

    def _cache_key(self, key: str) -> str:
        return f"{self.dataset_id}/{key}" if self.dataset_id else key

    async def _fetch(self, key: str) -> bytes:
        c_key = self._cache_key(key)
        data = self.cache.get(c_key)

        if data is None:
            log.debug("[Kazarr - Cache] MISS for key: {key}", key=c_key)
            s3_path = f"{self.s3_root}/{key}"
            try:
                data = await asyncio.to_thread(self.s3.cat, s3_path)
            except FileNotFoundError:
                raise KeyError(key)

            self.cache.set(c_key, data, expire=self.expiry_seconds)
        else:
            log.debug("[Kazarr - Cache] HIT for key: {key}", key=c_key)

        return data

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, S3CachedStore)
            and self.s3_root == other.s3_root
            and self.cache.directory == other.cache.directory
            and self.dataset_id == getattr(other, "dataset_id", "")
        )

    async def get(
        self, key: str, prototype: BufferPrototype, byte_range=None
    ) -> Buffer | None:
        try:
            data = await self._fetch(key)
            if byte_range is not None:
                start = byte_range.start or 0
                end = byte_range.stop or len(data)
                data = data[start:end]
            return prototype.buffer.from_bytes(data)
        except KeyError:
            return None

    async def get_partial_values(self, prototype: BufferPrototype, key_ranges):
        tasks = [self.get(key, prototype, byte_range) for key, byte_range in key_ranges]
        return list(await asyncio.gather(*tasks))

    async def set(self, key: str, value: Buffer, byte_range=None) -> None:
        raise NotImplementedError("Read-only store")

    async def delete(self, key: str) -> None:
        raise NotImplementedError("Read-only store")

    async def exists(self, key: str) -> bool:
        if self._cache_key(key) in self.cache:
            return True
        return self.s3.exists(f"{self.s3_root}/{key}")

    async def list(self):
        for entry in self.s3.ls(self.s3_root, detail=False):
            yield os.path.relpath(entry, self.s3_root)

    async def list_prefix(self, prefix: str):
        s3_path = f"{self.s3_root}/{prefix}".rstrip("/")
        for entry in self.s3.ls(s3_path, detail=False):
            yield os.path.relpath(entry, self.s3_root)

    async def list_dir(self, prefix: str):
        s3_path = f"{self.s3_root}/{prefix}".rstrip("/")
        for entry in self.s3.ls(s3_path, detail=False):
            yield os.path.relpath(entry, self.s3_root)
