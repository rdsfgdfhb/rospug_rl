"""Bind browser geometry to the joints of the running MuJoCo model."""

from copy import deepcopy

import mujoco
import numpy as np


def body_joint(model, body_id):
    """Represent colocated serial hinges by their exact combined rotation."""
    start = int(model.body_jntadr[body_id])
    count = int(model.body_jntnum[body_id])
    if count == 0:
        return None
    joint_type = mujoco.mjtJoint(int(model.jnt_type[start]))
    if joint_type == mujoco.mjtJoint.mjJNT_FREE and count == 1:
        kind = "free"
    elif joint_type == mujoco.mjtJoint.mjJNT_HINGE:
        kind = "hinge"
        for index in range(start, start + count):
            if (model.jnt_type[index] != mujoco.mjtJoint.mjJNT_HINGE
                    or not np.allclose(model.jnt_pos[index], model.jnt_pos[start], atol=1e-12, rtol=0)
                    or not np.allclose(model.jnt_axis[index], model.jnt_axis[start], atol=1e-12, rtol=0)):
                raise ValueError(
                    f"Browser serial hinges must share a pivot and axis: {model.body(body_id).name}"
                )
    else:
        raise ValueError(f"Unsupported browser joint type: {joint_type.name}")
    addresses = model.jnt_qposadr[start:start + count]
    return {
        "name": model.joint(start).name,
        "type": kind,
        "position": model.jnt_pos[start].tolist(),
        "axis": model.jnt_axis[start].tolist(),
        "qpos_address": int(addresses[0]),
        "qpos_addresses": addresses.tolist(),
        "reference": float(model.qpos0[addresses].sum()) if kind == "hinge" else 0.,
    }


def bind_model_kinematics(tree, model):
    """Bind the shared display rig to the running joints and contact meshes."""
    tree = deepcopy(tree)
    if tree["version"] != 1:
        raise ValueError("Unsupported browser kinematics format")
    root = model.body(tree["root_free_joint"]["body"]).id
    robot_bodies = {root}
    for index in range(root + 1, model.nbody):
        if int(model.body_parentid[index]) in robot_bodies:
            robot_bodies.add(index)
    bodies = {model.body(index).name: index for index in robot_bodies}
    rendered = {body["name"] for body in tree["bodies"]}
    if rendered - bodies.keys():
        raise ValueError("Browser asset has bodies absent from the running model")
    for name in sorted(bodies.keys() - rendered):
        body_id = bodies[name]
        if (model.body_jntnum[body_id] or model.body_geomnum[body_id]
                or any(model.body_parentid[index] == body_id for index in robot_bodies)):
            raise ValueError(f"Browser asset is missing body {name}")
        tree["bodies"].append({
            "name": name,
            "parent": model.body(int(model.body_parentid[body_id])).name,
            "position": model.body_pos[body_id].tolist(),
            "quaternion": model.body_quat[body_id].tolist(),
            "joint": None,
            "geometries": [],
        })
    for body in tree["bodies"]:
        body_id = model.body(body["name"]).id
        parent_id = int(model.body_parentid[body_id])
        parent = model.body(parent_id).name if parent_id else None
        if (body["parent"] != parent
                or not np.allclose(body["position"], model.body_pos[body_id], atol=1e-8, rtol=0)
                or not np.allclose(body["quaternion"], model.body_quat[body_id], atol=1e-8, rtol=0)):
            raise ValueError(f"Browser asset body transform differs: {body['name']}")
        joint = body_joint(model, body_id)
        frozen_joint = body["joint"]
        if ((joint is None) != (frozen_joint is None)
                or (joint is not None and any(
                    joint[key] != frozen_joint[key] for key in ("name", "type")))):
            raise ValueError(f"Browser asset joint differs: {body['name']}")
        if joint is not None and any(
                not np.allclose(joint[key], frozen_joint[key], atol=1e-8, rtol=0)
                for key in ("position", "axis")):
            raise ValueError(f"Browser asset joint transform differs: {body['name']}")
        body["joint"] = joint
        for geometry in body["geometries"]:
            # Contact review assets also contain display-only union surfaces.
            # Their explicit aliases remain independent of live geom names.
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geometry["name"])
            if geometry["collision_only"] and geom_id >= 0:
                if (model.geom_bodyid[geom_id] != body_id
                        or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH):
                    raise ValueError(f"Browser collision geometry differs: {geometry['name']}")
                # A task can select a split/combined mesh with another compiled
                # centre and orientation. Bind all three together; changing only
                # the mesh name would draw it at the old mesh frame.
                geometry["mesh"] = model.mesh(int(model.geom_dataid[geom_id])).name
                geometry["position"] = model.geom_pos[geom_id].tolist()
                geometry["quaternion"] = model.geom_quat[geom_id].tolist()
    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    if ball_id >= 0:
        geom = model.geom("ball_geom")
        tree["bodies"].append({
            "name": "ball",
            "parent": None,
            "position": model.body_pos[ball_id].tolist(),
            "quaternion": model.body_quat[ball_id].tolist(),
            "joint": body_joint(model, ball_id),
            "geometries": [{
                "name": geom.name,
                "primitive": "sphere",
                "radius": float(geom.size[0]),
                "position": geom.pos.tolist(),
                "quaternion": geom.quat.tolist(),
                "appearance_rgba": geom.rgba.tolist(),
                "collision_only": False,
            }],
        })
    tree["nq"] = int(model.nq)
    tree["qpos0"] = model.qpos0.tolist()
    joint = body_joint(model, root)
    if joint is None or joint["type"] != "free":
        raise ValueError("Browser kinematics requires a root free joint")
    tree["root_free_joint"]["qpos_address"] = joint["qpos_address"]
    return tree
