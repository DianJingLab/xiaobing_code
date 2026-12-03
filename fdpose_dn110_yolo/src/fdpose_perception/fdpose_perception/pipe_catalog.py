"""YOLO class order and the repository's eight millimetre SolidWorks PLY files."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path


MODEL_FILES = {
    "dn50mm-U031": "dn50mm-U031.PLY",
    "dn50mm-U014": "dn50mm-U014.PLY",
    "dn50mm-U010": "dn50mm-U010.PLY",
    "dn75*50mm-U004": "dn75x50mm-U004.PLY",
    "dn110mm-U031": "dn110mm-U031.PLY",
    "dn110mm-U009": "dn110mm-U009.PLY",
    "dn110mm-U033": "dn110mm-U033.PLY",
    "dn110mm-U030": "dn110mm-U030.PLY",
}


@dataclass(frozen=True)
class PipeTarget:
    class_id: int
    name: str
    mesh: Path
    units: str = "mm"


def load_catalog(classes_path, model_dir):
    names = Path(classes_path).read_text(encoding="utf-8-sig").splitlines()
    if names != list(MODEL_FILES):
        raise ValueError(f"Unexpected YOLO class order in {classes_path}; expected {list(MODEL_FILES)}")
    directory = Path(model_dir).resolve()
    targets = tuple(PipeTarget(i, name, directory / MODEL_FILES[name]) for i, name in enumerate(names))
    for target in targets:
        if not target.mesh.is_file():
            raise ValueError(f"Missing PLY for {target.name}: {target.mesh}")
    return targets


def load_pipe_mesh(target):
    """Read a SolidWorks PLY without mutating the source or decoding its binary data."""
    import numpy as np
    import trimesh

    # SolidWorks wrote the Chinese unit comment in GBK; PLY readers expect ASCII.
    header = []
    millimetres = False
    with target.mesh.open("rb") as source:
        for _ in range(256):
            line = source.readline(4096)
            if not line or not line.endswith(b"\n"):
                raise ValueError(f"Invalid PLY header: {target.mesh}")
            if line.startswith(b"comment "):
                if b"length unit =" in line:
                    unit = line.split(b"length unit =", 1)[1].strip()
                    millimetres = unit in (b"mm", "毫米".encode("gbk"), "毫米".encode("utf-8"))
                continue
            header.append(line)
            if line.strip() == b"end_header":
                break
        else:
            raise ValueError(f"PLY header is too long: {target.mesh}")
        if not millimetres:
            raise ValueError(f"Expected a millimetre SolidWorks PLY: {target.mesh}")
        payload = source.read()
    mesh = trimesh.load(BytesIO(b"".join(header) + payload), file_type="ply", force="mesh")
    mesh.apply_scale(0.001)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or not (mesh.extents > 0).all():
        raise ValueError(f"Invalid mesh geometry: {target.mesh}")
    return mesh
