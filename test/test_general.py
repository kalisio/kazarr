"""
test_general.py — General API tests (health, dataset listing, dataset metadata).
"""

import os

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient


@pytest.mark.General
class TestGeneral:
    def test_health(self, client: TestClient):
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_list_datasets(self, client: TestClient):
        response = client.get("/datasets")

        assert response.status_code == 200
        data = response.json()
        assert "datasets" in data
        assert isinstance(data["datasets"], list)

    def test_dataset_ids(self, client: TestClient):
        # Dataset in a subfolder so that its ID contains a slash
        folder = os.path.join(os.environ["TEST_TMP_FOLDER"], "general")
        os.makedirs(folder, exist_ok=True)
        dataset = xr.Dataset(
            {"value": (("lat", "lon"), np.zeros((2, 2)))},
            coords={"lat": [40.0, 41.0], "lon": [0.0, 1.0]},
        )
        dataset.attrs["kazarr"] = {"variables": {"lon": "lon", "lat": "lat"}}
        dataset.to_zarr(os.path.join(folder, "sample.zarr"), mode="w", zarr_format=2, consolidated=True)

        response = client.get("/datasets?search_path=general")

        assert response.status_code == 200
        # IDs are listed without leading slash so that they can be used as is in other endpoints
        assert response.json()["datasets"] == ["general/sample"]
        assert client.get("/datasets/general/sample/metadata").json()["id"] == "general/sample"
        # A leading slash is also accepted
        assert client.get("/datasets//general/sample/metadata").json()["id"] == "general/sample"

    def test_s3_listings_are_not_cached(self):
        # Directory listings must never be cached, otherwise each replica keeps
        # the bucket tree it saw first and /datasets differs between replicas.
        from src.utils.file import get_s3_filesystem

        fs = get_s3_filesystem()
        fs.dircache["bucket/datasets"] = [{"name": "bucket/datasets/a.zarr"}]

        assert "bucket/datasets" not in fs.dircache
        assert "bucket/datasets" not in get_s3_filesystem().dircache

    def test_s3_filesystem_is_shared_by_threads(self):
        # fsspec caches one instance per thread, each with its own S3 client
        # (about 13 MB): new request threads made the memory grow forever.
        from concurrent.futures import ThreadPoolExecutor

        from src.utils.file import get_s3_filesystem

        with ThreadPoolExecutor(4) as executor:
            instances = list(executor.map(lambda _: get_s3_filesystem(), range(8)))

        assert all(fs is get_s3_filesystem() for fs in instances)

    def test_list_datasets_with_search_path(self, client: TestClient):
        response = client.get("/datasets?search_path=/")

        assert response.status_code == 200

    def test_dataset_not_found(self, client: TestClient):
        response = client.get("/datasets/nonexistent_dataset_xyz/metadata")

        assert response.status_code in (400, 404, 500)

    def test_dataset_metadata_not_found(self, client: TestClient):
        response = client.get("/datasets/nonexistent_dataset_xyz/metadata")

        assert response.status_code != 200

    def test_extract_missing_variable(self, client: TestClient):
        """Calling extract without a variable parameter should return 400."""
        response = client.get("/datasets/some_dataset/extract")

        # FastAPI returns 422 for missing required query params
        assert response.status_code in (400, 422)

    def test_probe_missing_coordinates(self, client: TestClient):
        """Calling probe without lat/lon should return 422."""
        response = client.get("/datasets/some_dataset/probe?variables=Value")

        assert response.status_code in (400, 422)

    def test_probes_missing_points(self, client: TestClient):
        """Calling probes without points in body should return 422."""
        response = client.post("/datasets/some_dataset/probes?variables=Value", json={})

        assert response.status_code in (400, 422)


@pytest.mark.General
class TestCompression:
    @pytest.mark.parametrize(
        "value, expected",
        [(None, 1), ("6", 6), ("0", 0), ("12", 9), ("-1", 0), ("abc", 1)],
    )
    def test_gzip_compression_level(self, monkeypatch, value, expected):
        from src.api.api import (
            GZIP_COMPRESSION_LEVEL_ENV_VAR,
            get_gzip_compression_level,
        )

        if value is None:
            monkeypatch.delenv(GZIP_COMPRESSION_LEVEL_ENV_VAR, raising=False)
        else:
            monkeypatch.setenv(GZIP_COMPRESSION_LEVEL_ENV_VAR, value)
        assert get_gzip_compression_level() == expected

    def test_small_response_not_compressed(self, client: TestClient):
        response = client.get("/health", headers={"Accept-Encoding": "gzip"})
        assert response.status_code == 200
        assert "content-encoding" not in response.headers
