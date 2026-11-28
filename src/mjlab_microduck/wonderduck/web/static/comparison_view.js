import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// Normalized rectangles, top-left origin; shared by labels, cameras and input.
export function comparisonLayout(count) {
  if (!Number.isInteger(count) || count < 1) throw new Error("Invalid panel count");
  if (count <= 3) {
    return Array.from({ length: count }, (_, i) => [i / count, 0, 1 / count, 1]);
  }
  if (count === 5) {
    return [[0, 0, 1 / 3, .5], [1 / 3, 0, 1 / 3, .5],
      [0, .5, 1 / 3, .5], [1 / 3, .5, 1 / 3, .5], [2 / 3, 0, 1 / 3, 1]];
  }
  const columns = count === 4 ? 2 : 3;
  const rows = Math.ceil(count / columns);
  return Array.from({ length: count }, (_, i) => [
    (i % columns) / columns, Math.floor(i / columns) / rows, 1 / columns, 1 / rows,
  ]);
}

export class ComparisonView {
  constructor(renderer, canvas) {
    this.renderer = renderer;
    this.canvas = canvas;
    this.panels = new Map();
    this.container = document.createElement("div");
    this.container.id = "comparison-panels";
    document.querySelector("#simulator").append(this.container);
    this.rootWorld = new THREE.Vector3();
    this.delta = new THREE.Vector3();
  }

  configure(robots) {
    this.panels.forEach((panel) => panel.controls.dispose());
    this.panels.clear();
    this.container.replaceChildren();
    const layout = robots.length ? comparisonLayout(robots.length) : [];
    robots.forEach((robot, index) => {
      const [x, y, width, height] = layout[index];
      const element = document.createElement("section");
      element.className = "comparison-panel";
      element.dataset.robotId = robot.id;
      element.setAttribute("aria-label", robot.label);
      Object.assign(element.style, {
        left: `${100 * x}%`, top: `${100 * y}%`,
        width: `${100 * width}%`, height: `${100 * height}%`,
      });
      const title = document.createElement("strong");
      title.className = "comparison-title";
      title.textContent = robot.label;
      const metric = document.createElement("div");
      metric.className = "comparison-metric";
      element.append(title, metric);
      const selection = document.createElement("output");
      if (robot.inspection?.allow_point_pick) {
        Object.assign(selection.style, {
          position: "absolute", bottom: "12px", left: "12px", right: "12px",
          whiteSpace: "pre-line", background: "#ffffffeb", color: "#18232b",
          padding: "8px", borderRadius: "6px", fontSize: "12px", pointerEvents: "none",
        });
        selection.textContent = "Alt＋单击上下喙的彩色表面以查看候选坐标；不会写入模型。";
        element.append(selection);
        element.addEventListener("pointerup", (event) => {
          if (!event.altKey || event.button !== 0) return;
          this.pickPoint(robot.id, event);
        });
      }
      this.container.append(element);
      const camera = new THREE.PerspectiveCamera(45, 1, .005, 50);
      const controls = new OrbitControls(camera, element);
      controls.enableDamping = true;
      controls.dampingFactor = .08;
      controls.minDistance = robot.inspection ? .04 : .18;
      controls.maxDistance = 3;
      controls.maxPolarAngle = Math.PI * .495;
      this.panels.set(robot.id, {
        element, metric, camera, controls, initialized: false, rootWorld: new THREE.Vector3(),
        focusBody: robot.inspection?.focus_body, selection,
      });
    });
  }

  pickPoint(robotId, event) {
    const rig = this.rigs?.get(robotId);
    const panel = this.panels.get(robotId);
    if (!rig || !panel) return;
    const bounds = panel.element.getBoundingClientRect();
    const point = new THREE.Vector2(
      2 * (event.clientX - bounds.left) / bounds.width - 1,
      1 - 2 * (event.clientY - bounds.top) / bounds.height,
    );
    const ray = new THREE.Raycaster();
    ray.setFromCamera(point, panel.camera);
    rig.rootPose.updateWorldMatrix(true, true);
    const hit = ray.intersectObject(rig.rootPose, true)
      .find((row) => row.object.userData.inspectionSource);
    if (!hit) {
      panel.selection.textContent = "未选中上下喙或所属头部显示零件，请旋转视角后重试。";
      return;
    }
    const source = hit.object.userData.inspectionSource;
    const parent = rig.bodyContents.get(source.body);
    const local = parent.worldToLocal(hit.point.clone());
    const mouth = rig.bodyContents.get("mouth").worldToLocal(hit.point.clone());
    const head = rig.bodyContents.get("head_roll").worldToLocal(hit.point.clone());
    if (!panel.selectionMarker) {
      panel.selectionMarker = new THREE.Mesh(new THREE.SphereGeometry(.0015, 16, 12),
        new THREE.MeshBasicMaterial({ color: 0xff6a00, depthTest: false, depthWrite: false }));
      panel.selectionMarker.renderOrder = 16;
    }
    parent.add(panel.selectionMarker);
    panel.selectionMarker.position.copy(local);
    const mm = (vector) => vector.toArray().map((value) => (value * 1000).toFixed(6)).join(", ");
    panel.selection.textContent = `选中 ${source.geom}\n所属刚体 ${source.body}\n`
      + `mouth局部 XYZ/mm：${mm(mouth)}\nhead_roll局部 XYZ/mm：${mm(head)}\n`
      + "橙点仅为浏览器候选；确认后再写入模型。";
  }

  setStatus(robotId, status) {
    const panel = this.panels.get(robotId);
    if (!panel) return;
    if (status.inspection_summary) {
      panel.metric.textContent = status.inspection_summary;
      return;
    }
    if (status.joint_limit) {
      const joint = status.joint_limit;
      panel.metric.textContent = `${joint.label} · ${joint.name}\n`
        + `${joint.range_deg.map((v) => Number(v).toFixed(6)).join(" ～ ")}°\n`
        + `预览 ${Number(joint.preview_deg).toFixed(6)}° · 编码器 ${joint.encoder_count}`
        + (joint.limited ? " · 已到限位" : "");
      return;
    }
    const vector = (values) => (values || []).map((value) => Number(value).toFixed(2)).join(" / ");
    panel.metric.textContent = `${status.policy || "--"}${status.enabled === false ? " · 策略关闭" : ""}${status.simulation_paused ? " · 仿真暂停" : ""}\n`
      + `指令 ${vector(status.command)}\n速度 ${vector(status.body_velocity)}\n`
      + `高度 ${Number(status.trunk_height_mm || 0).toFixed(1)} mm\n`
      + `RPY ${(status.rpy_deg || []).map((value) => `${Number(value).toFixed(1)}°`).join(" / ")}`;
  }

  reset() {
    this.panels.forEach((panel) => { panel.initialized = false; });
  }

  panelContext(element) {
    const panelElement = element.closest?.(".comparison-panel");
    if (!panelElement) return null;
    const panel = this.panels.get(panelElement.dataset.robotId);
    return panel ? {
      robotId: panelElement.dataset.robotId,
      element: panelElement,
      camera: panel.camera,
      controls: panel.controls,
    } : null;
  }

  render(scene, rigs, focusGround) {
    this.rigs = rigs;
    const canvasBounds = this.canvas.getBoundingClientRect();
    const renderer = this.renderer;
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, canvasBounds.width, canvasBounds.height);
    renderer.clear(true, true, true);
    renderer.setScissorTest(true);
    this.panels.forEach((panel, robotId) => {
      const rig = rigs.get(robotId);
      if (!rig) return;
      const bounds = panel.element.getBoundingClientRect();
      const x = bounds.left - canvasBounds.left;
      const y = canvasBounds.bottom - bounds.bottom;
      const { width, height } = bounds;
      const { camera, controls } = panel;
      rig.rootPose.getWorldPosition(this.rootWorld);
      if (!panel.initialized) {
        if (panel.focusBody) {
          rig.bodyContents.get(panel.focusBody).getWorldPosition(controls.target);
        } else {
          controls.target.copy(this.rootWorld).add(new THREE.Vector3(-.025, -.125, 0));
        }
        // Keep the full robot visible in narrow three-column panels.
        const distance = Math.max(1, .75 / (width / height));
        const offset = panel.focusBody ? new THREE.Vector3(.18, .08, .23) : new THREE.Vector3(.525, .35, .7);
        camera.position.copy(controls.target).addScaledVector(offset, distance);
        panel.rootWorld.copy(this.rootWorld);
        panel.initialized = true;
      } else {
        this.delta.copy(this.rootWorld).sub(panel.rootWorld);
        camera.position.add(this.delta);
        controls.target.add(this.delta);
        panel.rootWorld.copy(this.rootWorld);
      }
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      controls.update();
      focusGround(controls.target);
      const hidden = [];
      rigs.forEach((otherRig, otherId) => {
        if (otherId === robotId) return;
        for (const object of [otherRig.rootPose, otherRig.forceGroup, otherRig.bodyContents.get("ball")].filter(Boolean)) {
          hidden.push([object, object.visible]);
          object.visible = false;
        }
      });
      try {
        // Three.js applies devicePixelRatio; viewport/scissor use CSS pixels.
        renderer.setViewport(x, y, width, height);
        renderer.setScissor(x, y, width, height);
        renderer.clear(true, true, true);
        renderer.render(scene, camera);
      } finally {
        hidden.forEach(([object, visible]) => { object.visible = visible; });
      }
    });
    renderer.setScissorTest(false);
  }
}
