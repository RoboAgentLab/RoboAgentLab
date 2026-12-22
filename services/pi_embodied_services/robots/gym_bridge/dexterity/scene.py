"""D01-S with articulated W01 hands, hollow cups and native MuJoCo tactile sensors."""

import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TABLE = 0.735
BLUE = np.array([0.475, -0.170, TABLE])
TIP = ["right_" + f + "_elastomer" for f in FINGERS]
STEP = 8
N = 240 // STEP
PARTS = 32


def fmt(vec):
    return " ".join(f"{v:.10g}" for v in np.ravel(vec))


def visual(asset, body, folder, filename, name):
    tex = str((folder / (filename + ".png")).resolve())
    obj = str((folder / (filename + ".obj")).resolve())
    ET.SubElement(asset, "mesh", name=name, file=obj, inertia="shell")
    ET.SubElement(asset, "texture", name=name, type="2d", file=tex)
    ET.SubElement(
        asset, "material", name=name, texture=name, specular=".16", shininess=".3"
    )
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        material=name,
        group="2",
        contype="0",
        conaffinity="0",
    )


def cups(root, folder):
    asset = root.find("asset")
    world = root.find("worldbody")
    cups = {}
    for color in ("blue", "white"):
        meta = json.loads((folder / (color + ".json")).read_text())
        cups[color] = meta
        name = color + "_cup"
        pos = BLUE + np.subtract(meta["origin"], cups["blue"]["origin"])
        pos[2] = TABLE + 0.0001
        body = ET.SubElement(
            world, "body", name=name, pos=fmt(pos), quat=fmt(meta["quat"])
        )
        ET.SubElement(body, "freejoint", name=name)
        rings = np.array(meta["rings"])
        (r0, h0), (r1, _), (r2, h), (r3, _) = rings
        mass = meta["mass"]
        # Use a centered frustum shell and a bottom disk for the inertia estimate.
        r = (r1 + r3) / 2
        ix = mass * (0.5 * r * r + h * h / 12)
        ET.SubElement(
            body,
            "inertial",
            pos=fmt([0, 0, 0.47 * h]),
            mass=str(mass),
            diaginertia=fmt([ix, ix, mass * r * r]),
        )
        visual(asset, body, folder, color, name)
        # A single convex collision hull fills the mouth. Use convex sectors that keep the original four ring dimensions.
        a = np.pi / PARTS
        pts = np.array(
            [
                [rad * np.cos(t), rad * np.sin(t), max(0.00028, z)]
                for rad, z in rings
                for t in (-a, a)
            ]
        )
        ET.SubElement(asset, "mesh", name=name + "_wall", vertex=fmt(pts))
        collision = dict(
            group="3",
            contype="1",
            conaffinity="262143",
            solref=".004 1",
            solimp=".95 .99 .0005",
            friction="1 .001 .0001",
            condim="3",
        )
        ET.SubElement(
            body,
            "geom",
            name=name + "_base",
            type="cylinder",
            size=fmt([r1, h0 / 2]),
            pos=fmt([0, 0, h0 / 2]),
            **collision,
        )
        for i in range(PARTS):
            ET.SubElement(
                body,
                "geom",
                name=name + f"_s{i}",
                type="mesh",
                mesh=name + "_wall",
                euler=fmt([0, 0, 2 * a * i]),
                **collision,
            )
    return [color + "_cup_wall" for color in cups]


# Reset with an upright peg in the open right hand. Rotate the pair on the tabletop so that
# moving towards robot-left approaches the socket. Only the cylinder starts reoriented.
PEG_CENTER = np.array([0.495970253463, -0.152373098815])


def insertion(root, folder):
    asset = root.find("asset")
    world = root.find("worldbody")
    peg = json.loads((folder / "peg.json").read_text())
    block = json.loads((folder / "hole_block.json").read_text())
    geom = dict(
        group="3",
        solref=".003 1",
        solimp=".97 .99 .00025",
        friction="1.1 .001 .0001",
        contype="1",
        conaffinity="262143",
        condim="4",
    )
    mass = peg["mass"]
    r = peg["radius"]
    half = peg["half"]
    iv = mass * (half * half / 3 + r * r / 4)
    p = ET.SubElement(
        world, "body", name="peg", pos=fmt([*PEG_CENTER, TABLE + 0.0001 + half])
    )
    ET.SubElement(p, "freejoint", name="peg")
    ET.SubElement(
        p,
        "inertial",
        pos="0 0 0",
        mass=str(mass),
        diaginertia=fmt([iv, iv, mass * r * r / 2]),
    )
    visual(asset, p, folder, "peg", "peg")
    ET.SubElement(asset, "mesh", name="pin", vertex=fmt(peg["points"]))
    ET.SubElement(p, "geom", name="pin", type="mesh", mesh="pin", **geom)
    diff = np.subtract(block["origin"], peg["origin"])[:2]
    distance = float(np.linalg.norm(diff))
    b = ET.SubElement(
        world,
        "body",
        name="hole_block",
        pos=fmt([PEG_CENTER[0], PEG_CENTER[1] + distance, TABLE + 0.0001]),
    )
    ET.SubElement(b, "freejoint", name="hole_block")
    # Approximate the base as a solid plate and the sleeve as a hollow annulus.
    hw, h, z, bore = block["halfwidth"], block["height"], block["floor"], block["bore"]
    outer = block["outer"]
    radius = np.mean(outer)
    plate = 4 * hw**2 * z
    sleeve = np.pi * (radius**2 - bore**2) * (h - z)
    mp = block["mass"] * plate / (plate + sleeve)
    ms = block["mass"] - mp
    center = (z + ms * h / (ms + mp)) / 2
    vertical = 2 * mp * hw**2 / 3 + ms * (radius**2 + bore**2) / 2
    radial = (
        vertical / 2
        + mp * (z * z / 12 + (center - z / 2) ** 2)
        + ms * ((h - z) ** 2 / 12 + ((z + h) / 2 - center) ** 2)
    )
    ET.SubElement(
        b,
        "inertial",
        pos=fmt([0, 0, center]),
        mass=str(block["mass"]),
        diaginertia=fmt([radial, radial, vertical]),
    )
    visual(asset, b, folder, "hole_block", "hole_block")
    ET.SubElement(
        b,
        "geom",
        name="socket_floor",
        type="box",
        size=fmt([hw, hw, z / 2]),
        pos=fmt([0, 0, z / 2]),
        **geom,
    )
    # Preserve the open bore. Rotate a quarter of its convex sectors four times.
    names = ["pin"]
    for i in range(len(outer) // 4):
        name = "sleeve" + str(i)
        names.append(name)
        pts = []
        for j in (i, i + 1):
            t = 2 * np.pi * j / len(outer) - np.pi
            pts.extend(
                [
                    [rad * np.cos(t), rad * np.sin(t), high]
                    for high in [z, h]
                    for rad in [bore, outer[j]]
                ]
            )
        ET.SubElement(asset, "mesh", name=name, vertex=fmt(pts))
        for j in range(4):
            ET.SubElement(
                b,
                "geom",
                name=name + "_" + str(j),
                type="mesh",
                mesh=name,
                euler=fmt([0, 0, np.pi * j / 2]),
                **geom,
            )
    return names


def taxels(spec, folder):
    mask = {}
    for kind in ["TH", "4F"]:
        points = (
            np.load(folder / f"tactileSensor_map_{kind}_point.npy")[
                STEP // 2 :: STEP, STEP // 2 :: STEP
            ].astype(float)
            / 1000
        )
        norm = np.load(folder / f"tactileSensor_map_{kind}_normal.npy")[
            STEP // 2 :: STEP, STEP // 2 :: STEP
        ].astype(float)
        valid = np.linalg.norm(norm, axis=2) > 0.8
        mask[kind] = valid
        normals = norm[valid]
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        forward = np.where(
            (np.abs(normals[:, 0]) > 0.9)[:, None], [0, 1.0, 0], [1.0, 0, 0]
        )
        ax = forward - (normals * forward).sum(1, keepdims=True) * normals
        ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
        frames = np.stack([normals, ax, np.cross(normals, ax)], axis=1)
        ix = np.full(valid.shape, -1)
        ix[valid] = np.arange(valid.sum())
        p, q, r, s = ix[:-1, :-1], ix[1:, :-1], ix[:-1, 1:], ix[1:, 1:]
        tris = np.stack([np.stack([p, q, r], -1), np.stack([r, q, s], -1)]).reshape(
            -1, 3
        )
        tris = tris[np.all(tris >= 0, axis=1)]
        spec.add_mesh(
            name="surface_" + kind,
            uservert=points[valid].ravel().tolist(),
            usernormal=frames.ravel().tolist(),
            userface=tris.ravel().tolist(),
            inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
    for i, tip in enumerate(TIP):
        meshname = "surface_" + ("4F" if i else "TH")
        geom = tip + "_sensor"
        spec.body(tip).add_geom(
            name=geom,
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=meshname,
            contype=0,
            conaffinity=0,
            density=0,
            rgba=(0, 0, 0, 0),
            group=5,
        )
        spec.add_sensor(
            name=FINGERS[i],
            type=mj.mjtSensor.mjSENS_TACTILE,
            objtype=mj.mjtObj.mjOBJ_MESH,
            objname=meshname,
            reftype=mj.mjtObj.mjOBJ_GEOM,
            refname=geom,
        )
    return mask


def build(folder, tactile=True, assembly=False):
    file = next(folder.glob("models/d01/ha2.0/d01-s-w01/mjcf/*-precise-collision.xml"))
    root = ET.parse(file).getroot()
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str((file.parent / mesh.get("file")).resolve()))
    world = root.find("worldbody")
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".20 .26 .35",
        rgb2=".09 .12 .18",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "texture",
        name="surface",
        type="2d",
        builtin="checker",
        mark="edge",
        rgb1=".28 .33 .39",
        rgb2=".28 .33 .39",
        markrgb=".365 .405 .46",
        width="128",
        height="128",
    )
    ET.SubElement(
        asset,
        "material",
        name="desk",
        texture="surface",
        texuniform="true",
        texrepeat="10 10",
        specular=".05",
        shininess=".13",
    )
    for g in root.findall(".//geom"):
        name = g.get("name", "")
        if "elastomer__visual" in name:
            g.set("rgba", ".1 .54 .57 1")
        elif "arm_cam_link__visual" in name:
            g.set("rgba", ".15 .19 .25 1")
        elif "visual" in name and g.get("rgba") == "1 1 1 1":
            g.set("rgba", ".85 .88 .91 1")
        elif "visual" in name and g.get("rgba") == "0.792 0.82 0.933 1":
            g.set("rgba", ".80 .84 .88 1")
    # Suppress the adjacent base/link overlap in this fixed-base D01-S mesh configuration.
    ET.SubElement(
        root.find("contact"),
        "exclude",
        body1="lower_body_base_link",
        body2="lower_body_link_1",
    )
    option = root.find("option")
    option.set("timestep", ".001")
    option.set("iterations", "60")
    option.set("noslip_iterations", "0")
    option.set("impratio", "60")
    option.find("flag").set("nativeccd", "enable")
    ET.SubElement(
        world,
        "geom",
        type="box",
        name="table",
        pos=fmt([0.57, -0.04, TABLE - 0.024]),
        size=".31 .43 .024",
        material="desk",
        friction="1 .001 .0001",
        contype="1",
        conaffinity="262143",
        solref=".004 1",
    )
    ET.SubElement(
        world,
        "geom",
        type="plane",
        name="ground",
        size="0 0 .1",
        rgba=".17 .205 .257 1",
        contype="0",
        conaffinity="0",
    )
    visuals = ET.SubElement(root, "visual")
    ET.SubElement(visuals, "global", offwidth="1024", offheight="768", fovy="38")
    ET.SubElement(visuals, "quality", offsamples="4", shadowsize="2048")
    ET.SubElement(visuals, "map", znear=".003", zfar="7", fogstart="1", fogend="4")
    ET.SubElement(visuals, "rgba", fog=".10 .14 .20 1", haze=".085 .11 .16 1")
    ET.SubElement(
        visuals,
        "headlight",
        ambient=".435 .445 .465",
        diffuse=".235 .235 .24",
        specular=".15 .15 .15",
    )
    ET.SubElement(
        world,
        "light",
        pos="1 -.6 2.2",
        dir="-.45 .45 -1",
        diffuse=".55 .54 .525",
        specular=".22 .21 .2",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos="-.5 .8 1.6",
        dir=".8 -.9 -.6",
        diffuse=".34 .365 .4",
        specular=".08 .08 .09",
        castshadow="false",
    )
    surfaces = (
        insertion(root, folder / "insertion")
        if assembly
        else cups(root, folder / "cups")
    )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    masks = {}
    if tactile:
        for name in surfaces:
            spec.mesh(name).needsdf = True
        masks = taxels(spec, folder / "sensor" / "W01")
    model = spec.compile()
    if (
        tactile
        and list(model.sensor_dim)
        != [3 * masks["TH"].sum()] + [3 * masks["4F"].sum()] * 4
    ):
        raise ValueError("Unexpected W01 sensor layout")
    return model, masks
