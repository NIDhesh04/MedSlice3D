from __future__ import annotations

from pathlib import Path
import struct
import sys

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.main import app  # noqa: E402


def test_health_and_volume_metadata() -> None:
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["threads"] >= 1
        assert "ct_abdo" in health["volumes_loaded"]
        assert "mr_gd" in health["volumes_loaded"]
        assert set(["fp32", "int8"]).issubset(set(health["onnx_models"]))

        r_vols = client.get("/api/volumes")
        assert r_vols.status_code == 200
        assert len(r_vols.json()) >= 2

        r_meta = client.get("/api/volume", params={"id": "ct_abdo"})
        assert r_meta.status_code == 200
        meta = r_meta.json()
        assert len(meta["dims"]) == 3
        assert len(meta["spacing_mm"]) == 3
        assert meta["modality_hint"] == "CT"


def test_binary_slice_mpr_and_mip() -> None:
    with TestClient(app) as client:
        meta = client.get("/api/volume", params={"id": "ct_abdo"}).json()
        nx, ny, nz = meta["dims"]

        expected_dims = {
            "axial": (nx, ny, nz // 2),
            "sagittal": (ny, nz, nx // 2),
            "coronal": (nx, nz, ny // 2),
        }

        for plane, (exp_w, exp_h, idx) in expected_dims.items():
            resp = client.get(
                "/api/slice",
                params={
                    "id": "ct_abdo",
                    "plane": plane,
                    "index": idx,
                    "ww": 400,
                    "wl": 40,
                    "mip": "false",
                },
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("application/octet-stream")
            w = int(resp.headers["x-slice-width"])
            h = int(resp.headers["x-slice-height"])
            compute_ms = float(resp.headers["x-compute-ms"])
            assert (w, h) == (exp_w, exp_h)
            assert len(resp.content) == w * h
            assert compute_ms > 0.0

        mip_resp = client.get(
            "/api/slice",
            params={
                "id": "ct_abdo",
                "plane": "axial",
                "index": nz // 2,
                "ww": 1500,
                "wl": -600,
                "mip": "true",
                "slab": 16,
            },
        )
        assert mip_resp.status_code == 200
        assert mip_resp.headers["x-mode"] == "MIP-16"
        assert len(mip_resp.content) == nx * ny


def test_binary_isosurface() -> None:
    with TestClient(app) as client:
        resp = client.get(
            "/api/isosurface",
            params={"id": "ct_abdo", "threshold": 300, "stride": 3, "max_points": 20000},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/octet-stream")
        pt_count = int(resp.headers["x-point-count"])
        assert pt_count > 0
        assert len(resp.content) == pt_count * 3 * 4
        # Verify valid float32 values
        x0, y0, z0 = struct.unpack("<fff", resp.content[:12])
        assert abs(x0) < 1000.0 and abs(y0) < 1000.0 and abs(z0) < 1000.0


def test_onnx_infer_fp32_and_int8() -> None:
    with TestClient(app) as client:
        meta = client.get("/api/volume", params={"id": "mr_gd"}).json()
        nx, ny, nz = meta["dims"]

        for prec in ("fp32", "int8"):
            resp = client.post(
                "/api/infer",
                json={
                    "volume_id": "mr_gd",
                    "plane": "axial",
                    "index": nz // 2,
                    "precision": prec,
                    "threshold": 0.5,
                },
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("application/octet-stream")
            w = int(resp.headers["x-mask-width"])
            h = int(resp.headers["x-mask-height"])
            infer_ms = float(resp.headers["x-infer-ms"])
            conf = float(resp.headers["x-confidence"])
            assert (w, h) == (nx, ny)
            assert len(resp.content) == w * h
            assert infer_ms > 0.0
            assert 0.0 <= conf <= 1.0
            assert resp.headers["x-precision"] == prec
