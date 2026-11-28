import * as THREE from "three";

// Annotations are children of the existing CAD rig, never physics objects.
export function addModelInspection(bodyContents, inspection) {
  const attach = (body, object) => {
    const parent = bodyContents.get(body);
    if (!parent) throw new Error(`确认标注缺少刚体：${body}`);
    parent.add(object);
  };
  for (const frame of inspection.frames) {
    const group = new THREE.Group();
    group.position.fromArray(frame.position);
    const [w, x, y, z] = frame.quaternion;
    group.quaternion.set(x, y, z, w).normalize();
    for (const [direction, color] of [
      [[1, 0, 0], 0xef4444], [[0, 1, 0], 0x22c55e], [[0, 0, 1], 0x3b82f6],
    ]) {
      const arrow = new THREE.ArrowHelper(new THREE.Vector3(...direction),
        new THREE.Vector3(), .035, color, .008, .004);
      arrow.traverse((object) => {
        if (object.material) {
          object.material.depthTest = false;
          object.material.depthWrite = false;
          object.renderOrder = 12;
        }
      });
      group.add(arrow);
    }
    attach(frame.body, group);
  }
  for (const point of inspection.points) {
    const marker = new THREE.Mesh(new THREE.SphereGeometry(point.radius_m ?? .0015, 16, 12),
      new THREE.MeshBasicMaterial({ color: point.color, depthTest: false, depthWrite: false }));
    marker.position.fromArray(point.position);
    marker.renderOrder = 15;
    attach(point.body, marker);
    if (point.label) {
      const surface = document.createElement("canvas");
      surface.width = 64 * point.label.length;
      surface.height = 64;
      const context = surface.getContext("2d");
      context.fillStyle = "#ffffffee";
      context.fillRect(0, 0, surface.width, 64);
      context.fillStyle = point.color;
      context.font = "bold 48px sans-serif";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(point.label, surface.width / 2, 34);
      const label = new THREE.Sprite(new THREE.SpriteMaterial({
        map: new THREE.CanvasTexture(surface), depthTest: false, depthWrite: false,
      }));
      label.position.fromArray(point.position).add(new THREE.Vector3(...point.label_offset_m));
      const height = point.label_height_m ?? .004;
      label.scale.set(height * surface.width / surface.height, height, 1);
      label.renderOrder = 16;
      attach(point.body, label);
      if (point.leader_line) {
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(...point.position), label.position.clone(),
        ]), new THREE.LineBasicMaterial({ color: point.color, depthTest: false, depthWrite: false }));
        line.renderOrder = 15;
        attach(point.body, line);
      }
    }
  }
  for (const mesh of inspection.meshes) {
    if (mesh.kind === "display") {
      const originals = bodyContents.get(mesh.body)?.children.filter((object) => object.isMesh
        && (object.name === mesh.display_geom || object.name.startsWith(`${mesh.display_geom}:`)));
      if (!originals?.length) throw new Error(`完整嘴部缺少实际显示零件：${mesh.display_geom}`);
      originals.forEach((original) => {
        original.userData.inspectionSource = { body: mesh.body, geom: mesh.display_geom };
      });
    } else if (mesh.kind === "surface") {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(mesh.vertices, 3));
      geometry.setIndex(mesh.faces);
      const surface = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color: mesh.color, opacity: mesh.opacity, transparent: true, side: THREE.DoubleSide,
        depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
      }));
      surface.name = `inspection:${mesh.name}`;
      surface.renderOrder = 8;
      attach(mesh.body, surface);
    } else if (mesh.kind === "raw") {
      // Historical reference geometry is retained in metadata, never overlaid.
      continue;
    } else {
      throw new Error(`未知确认网格来源：${mesh.kind}`);
    }
  }
}
