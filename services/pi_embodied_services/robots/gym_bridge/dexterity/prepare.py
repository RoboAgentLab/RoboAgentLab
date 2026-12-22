"""Extract metric visual meshes and collision profiles from Real2Worlds2Real USDZ examples."""

import json
import zipfile
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def cup(points):
    rings = np.unique(
        np.column_stack((np.linalg.norm(points[:, :2], axis=1), points[:, 2])).round(6),
        axis=0,
    )
    rings = rings[rings[:, 0] > 0.001]
    rings = sorted(list(rings.astype(float)), key=lambda x: x[0])
    if len(rings) != 4:
        raise ValueError("Expected four cup radii")
    return dict(rings=np.array(rings).tolist())


def post(points):
    # The USDZ stores a horizontal peg along X. Center it and rotate its axis to Z.
    return (points - (points.max(0) + points.min(0)) * 0.5)[:, [2, 1, 0]] * [1, 1, -1]


def socket(points):
    height = float(points[:, 2].max())
    floor = float(points[points[:, 2] > 0.0001, 2].min())
    side = float(np.max(np.abs(points[:, :2])))
    top = points[points[:, 2] > height - 0.0001, :2]
    radius = np.linalg.norm(top, axis=1)
    bore = float(np.median(radius[radius < 0.020]))
    perimeter = top[radius > 0.020].astype(float)
    angles = np.arctan2(perimeter[:, 1], perimeter[:, 0])
    # Intersect 64 radial rays with the rounded outer faces of the housing.
    order = np.argsort(angles)
    ends = np.vstack([perimeter[order[-1]], perimeter[order], perimeter[order[0]]])
    radial = []
    for theta in np.linspace(-np.pi, np.pi, 64, endpoint=False):
        k = np.searchsorted(angles[order], theta)
        p, q = ends[k : k + 2]
        u = [np.cos(theta), np.sin(theta)]
        r = np.linalg.solve(np.column_stack([u, p - q]), p)[0]
        radial.append(float(r))
    return dict(height=height, floor=floor, halfwidth=side, bore=bore, outer=radial)


def extract(source: Path, target: Path, names):
    target.mkdir(exist_ok=True, parents=True)
    stage = Usd.Stage.Open(str(source.resolve()))
    if (
        UsdGeom.GetStageMetersPerUnit(stage) != 1
        or UsdGeom.GetStageUpAxis(stage) != "Z"
    ):
        raise ValueError("Expected a metric Z-up scene")
    for name in names:
        root = stage.GetPrimAtPath("/World/Objects/" + name)
        visual = UsdGeom.Mesh(root.GetChild("look"))
        col = UsdGeom.Mesh(root.GetChild("collision").GetChild("part_0"))
        vertices = np.array(visual.GetPointsAttr().Get())
        uv = np.array(UsdGeom.PrimvarsAPI(visual).GetPrimvar("st").ComputeFlattened())
        tri = np.array(visual.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if len(vertices) != len(uv) or set(visual.GetFaceVertexCountsAttr().Get()) != {
            3
        }:
            raise ValueError("Expected triangles with vertex UVs")
        cp = np.array(col.GetPointsAttr().Get())
        if name == "peg":
            if not np.allclose(
                vertices.min(0), cp.min(0), atol=1e-5
            ) or not np.allclose(vertices.max(0), cp.max(0), atol=1e-5):
                raise ValueError("Peg display and collision extents differ")
            vertices = post(vertices)
            verts = post(cp)
            shape = dict(
                points=verts.tolist(),
                radius=float(np.max(np.linalg.norm(verts[:, :2], axis=1))),
                half=float(np.max(verts[:, 2])),
            )
        elif name == "hole_block":
            shape = socket(cp)
        else:
            shape = cup(cp)
        filename = name.removesuffix("_cup")
        with (target / (filename + ".obj")).open("w") as f:
            for v in vertices:
                f.write("v %.9g %.9g %.9g\n" % tuple(v))
            for v in uv:
                f.write("vt %.9g %.9g\n" % tuple(v))
            for t in tri + 1:
                f.write("f " + " ".join(f"{i}/{i}" for i in t) + "\n")
        mass = UsdPhysics.MassAPI(root).GetMassAttr().Get()
        tr = list(root.GetAttribute("xformOp:translate").Get())
        orient = root.GetAttribute("xformOp:orient").Get()
        texture = stage.GetPrimAtPath("/World/Looks/obj_" + name + "/tex")
        path = texture.GetAttribute("inputs:file").Get().path
        with zipfile.ZipFile(source) as archive:
            (target / (filename + ".png")).write_bytes(archive.read(path))
        data = dict(
            mass=mass,
            origin=tr,
            quat=[orient.GetReal(), *list(orient.GetImaginary())],
            **shape,
        )
        (target / (filename + ".json")).write_text(json.dumps(data, indent=2) + "\n")
