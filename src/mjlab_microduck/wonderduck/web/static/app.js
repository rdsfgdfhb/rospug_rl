import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { ExternalConsole } from "./external_console.js";
import { ComparisonView } from "./comparison_view.js";
import { PoseEditor } from "./pose_editor.js";
import { HeadCommandPanel } from "./head_commands.js";
import { JointLimitEditor } from "./joint_limits.js";
import { addModelInspection } from "./model_inspection.js";

const canvas = document.querySelector("#viewport");
const controlsPanel = document.querySelector(".controls");
const stabilizeDisplay = document.querySelector("#stabilize-display");
const speedSlider = document.querySelector("#simulation-speed");
const speedValue = document.querySelector("#simulation-speed-value");
const speedControl = speedSlider.closest(".speed-control");
let pendingSpeed = null;

function showSimulationSpeed(speed) {
  speedSlider.value = String(speed);
  speedValue.textContent = `${Number(speedSlider.value).toFixed(2).replace(/0$/, "")}x`;
}
const connection = document.querySelector("#connection");
const connectionLabel = document.querySelector("#connection-label");
const loading = document.querySelector("#loading");
const policyLabel = document.querySelector("#policy");
const commandLabel = document.querySelector("#command");
const bodyVelocityLabel = document.querySelector("#body-velocity");
const trunkHeightLabel = document.querySelector("#trunk-height");
const rpyLabel = document.querySelector("#rpy");
const pauseButton = document.querySelector('[data-command="pause"]');
const holdPoseControl = document.querySelector("#hold-pose-control");
const recoveryPoseControl = document.querySelector("#recovery-pose-control");
const recoveryPoseSelect = document.querySelector("#recovery-pose");
const repeatRecoveryPose = document.querySelector("#repeat-recovery-pose");
const singleLegControl = document.querySelector("#single-leg-control");
const precisionControl = document.querySelector("#precision-control");
const precisionButtons = [...precisionControl.querySelectorAll("[data-precision-axis]")];
const precisionCancel = document.querySelector("#precision-cancel");
const precisionMessage = document.querySelector("#precision-message");
let precisionStatus = null;
let precisionEnabled = false;
let precisionPending = false;

function updatePrecisionButtons() {
  const connected = socket?.readyState === WebSocket.OPEN;
  precisionButtons.forEach((button) => {
    button.disabled = !connected || !precisionEnabled || !precisionStatus?.ready
      || precisionStatus.active || precisionPending;
  });
  precisionCancel.disabled = !connected;
}

function formatPrecisionPose(values) {
  if (values === null) return "--";
  return `X ${formatSigned(values[0] * 1000)} mm / Y ${formatSigned(values[1] * 1000)} mm / 偏航 ${formatSigned(values[2] * 180 / Math.PI)}°`;
}

function updatePrecision(status) {
  precisionStatus = status.precision || null;
  precisionEnabled = status.enabled === true;
  if (!precisionStatus || precisionStatus.active || !precisionStatus.ready) precisionPending = false;
  precisionControl.hidden = !precisionStatus;
  document.querySelector("#motion-control").hidden = Boolean(precisionStatus);
  document.querySelector("#motion-limits-control").hidden = Boolean(precisionStatus);
  updatePrecisionButtons();
  if (!precisionStatus) return;
  const phases = {
    idle: "空闲",
    teacher_stand: "教师站稳 · 0.8s",
    precision_go: "学生命令 · 0.5s",
    precision_zero: "学生收步 · 1.3s",
    teacher_handback: "教师接管 · 0.5s",
  };
  document.querySelector("#precision-phase").textContent = phases[precisionStatus.phase];
  for (const name of ["target", "moved", "error"]) {
    document.querySelector(`#precision-${name}`).textContent = formatPrecisionPose(precisionStatus[name]);
  }
  precisionMessage.textContent = precisionStatus.message || (precisionPending ? "微动指令已发送…"
    : !precisionEnabled ? "请先启用策略" : "每次点击完成一次微动");
}

precisionButtons.forEach((button) => {
  button.addEventListener("keydown", (event) => {
    if (event.repeat && [" ", "Enter"].includes(event.key)) event.preventDefault();
  });
  button.addEventListener("click", () => {
    updatePrecisionButtons();
    if (button.disabled) return;
    const axis = button.dataset.precisionAxis;
    const input = document.querySelector(axis === "yaw" ? "#precision-angle" : "#precision-distance");
    if (!input.reportValidity()) return;
    const value = input.valueAsNumber * Number(button.dataset.precisionSign)
      * (axis === "yaw" ? Math.PI / 180 : 1 / 1000);
    if (!Number.isFinite(value)) {
      precisionMessage.textContent = "请输入有效的微动步长";
      return;
    }
    precisionPending = true;
    updatePrecisionButtons();
    precisionMessage.textContent = "微动指令已发送…";
    socket.send(JSON.stringify({ type: "precision", axis, value }));
  });
});
const poseEditor = new PoseEditor((payload) => {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    poseEditor.showMessage("未连接，指令未发送", true);
    return;
  }
  socket.send(JSON.stringify(payload));
});
const jointLimitEditor = new JointLimitEditor((payload) => {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    jointLimitEditor.showMessage("未连接，指令未发送", true);
    return;
  }
  socket.send(JSON.stringify(payload));
});
const headCommandPanel = new HeadCommandPanel((payload) => {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    headCommandPanel.disconnected();
    return;
  }
  socket.send(JSON.stringify(payload));
});
const imuAngularVelocityLabel = document.querySelector("#imu-angular-velocity");
const projectedGravityLabel = document.querySelector("#projected-gravity");
const runtimeLabel = document.querySelector("#runtime");
const forceForm = document.querySelector("#force-form");
const forceStatus = document.querySelector("#force-status");
const forceInputs = [...forceForm.querySelectorAll("input")];
const motionForm = document.querySelector("#motion-form");
const motionInputs = [...motionForm.querySelectorAll("input")];
const motionStatus = document.querySelector("#motion-status");
let motionEdited = false;
let pendingMotionLimits = null;
motionForm.addEventListener("input", () => {
  motionEdited = true;
  motionStatus.textContent = "待应用 · Enter 或点击应用";
});
const forceDirection = new THREE.Vector3();
const forcePoint = new THREE.Vector3();
let showForceArrow = true;
let forcePreview;

function updateForcePreview() {
  const [magnitude, height, direction, duration] = forceInputs.map((input) => input.valueAsNumber);
  forcePreview = forceInputs.every((input) => input.validity.valid) ? {
    force_n: magnitude,
    height_m: height / 100,
    direction_deg: direction,
    duration_s: duration / 1000,
  } : null;
}

forceForm.addEventListener("input", updateForcePreview);
// The reset event fires before the browser restores the default input values.
forceForm.addEventListener("reset", () => queueMicrotask(updateForcePreview));
updateForcePreview();

new ResizeObserver(([entry]) => {
  document.documentElement.style.setProperty("--controls-height", `${entry.target.offsetHeight}px`);
}).observe(controlsPanel);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.autoClear = false;
const comparisonView = new ComparisonView(renderer, canvas);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xd5dbe2);

const camera = new THREE.PerspectiveCamera(
  45,
  window.innerWidth / window.innerHeight,
  0.005,
  50,
);
// MuJoCo overview camera (0.5, -0.7, 0.35), converted from Z-up to Y-up.
const homeCamera = new THREE.Vector3(0.5, 0.35, 0.7);
const homeTarget = new THREE.Vector3(-0.025, 0, 0);
camera.position.copy(homeCamera);

function configureOrbitControls(orbitControls) {
  orbitControls.enableDamping = true;
  orbitControls.dampingFactor = 0.08;
  orbitControls.minDistance = 0.18;
  orbitControls.maxDistance = 2.2;
  orbitControls.maxPolarAngle = Math.PI * 0.495;
}

const controls = new OrbitControls(camera, canvas);
configureOrbitControls(controls);
controls.target.copy(homeTarget);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8190a0, .95));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.6);
keyLight.position.set(2, 4, 2);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xffffff, .9);
fillLight.position.set(-2, 2, 1.5);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xe3edff, .8);
rimLight.position.set(0, 3, -2);
scene.add(rimLight);

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(30, 30),
  new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    extensions: { derivatives: true },
    uniforms: {
      uFocus: { value: new THREE.Vector3() },
      uCellColor: { value: new THREE.Color(0x94a0ad) },
      uSectionColor: { value: new THREE.Color(0x64748b) },
    },
    vertexShader: `
      varying vec2 vWorld;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vWorld = world.xz;
        gl_Position = projectionMatrix * viewMatrix * world;
      }
    `,
    fragmentShader: `
      varying vec2 vWorld;
      uniform vec3 uCellColor, uSectionColor, uFocus;

      float gridLine(vec2 point, float size) {
        vec2 coordinate = point / size;
        vec2 distanceToLine = abs(fract(coordinate - 0.5) - 0.5) / fwidth(coordinate);
        float distanceToEdge = min(distanceToLine.x, distanceToLine.y);
        float core = 1.0 - smoothstep(0.0, 1.8, distanceToEdge);
        float halo = 1.0 - smoothstep(0.0, 7.0, distanceToEdge);
        return core + halo * halo * 0.22;
      }

      void main() {
        float cell = gridLine(vWorld, 0.1);
        float section = gridLine(vWorld + 0.3, 0.6);
        float fade = pow(clamp(1.0 - distance(vWorld, uFocus.xz) / 3.0, 0.0, 1.0), 1.6);
        float alpha = min(max(section * 0.35, cell * 0.22) * fade, 1.0);
        if (alpha < 0.004) discard;
        gl_FragColor = vec4(mix(uCellColor, uSectionColor, clamp(section, 0.0, 1.0)), alpha);
      }
    `,
  }),
);
ground.rotation.x = -Math.PI / 2;
scene.add(ground);

function focusGround(target) {
  ground.position.set(target.x, 0, target.z);
  ground.material.uniforms.uFocus.value.copy(target);
}

const coordinateRoot = new THREE.Group();
coordinateRoot.rotation.x = -Math.PI / 2;
scene.add(coordinateRoot);

const collisionMaterials = {
  visual: new THREE.MeshStandardMaterial({
    color: 0xffffff,
    transparent: false,
    opacity: 1,
    depthWrite: true,
    roughness: 0.56,
    metalness: 0.04,
    side: THREE.DoubleSide,
  }),
  self: new THREE.MeshStandardMaterial({
    color: 0x9440e6,
    emissive: 0x2c0c51,
    emissiveIntensity: 0.42,
    roughness: 0.5,
    metalness: 0.04,
    side: THREE.DoubleSide,
  }),
  ground: new THREE.MeshStandardMaterial({
    color: 0xff9c14,
    emissive: 0x542900,
    emissiveIntensity: 0.4,
    roughness: 0.5,
    metalness: 0.04,
    side: THREE.DoubleSide,
  }),
  shin: new THREE.MeshStandardMaterial({
    color: 0xff1f14,
    emissive: 0x580400,
    emissiveIntensity: 0.42,
    roughness: 0.48,
    metalness: 0.04,
    side: THREE.DoubleSide,
  }),
  foot: new THREE.MeshStandardMaterial({
    color: 0x1ad466,
    emissive: 0x06441d,
    emissiveIntensity: 0.38,
    roughness: 0.54,
    metalness: 0.02,
    side: THREE.DoubleSide,
  }),
  added: new THREE.MeshStandardMaterial({
    color: 0x17e6e0,
    emissive: 0x074743,
    emissiveIntensity: 0.42,
    roughness: 0.5,
    metalness: 0.04,
    side: THREE.DoubleSide,
  }),
};
const collisionContextMaterial = new THREE.MeshStandardMaterial({
  color: 0x7e8792, transparent: true, opacity: .18, depthWrite: false,
  roughness: .7, side: THREE.DoubleSide,
});
const appearanceSpecs = {
  shell: { color: [0.888, 0.86, 0.798], roughness: 0.35, metalness: 0 },
  face: { color: [0.328, 0.312, 0.283], roughness: 0.35, metalness: 0 },
  orange: { color: [1, 0.144, 0.008], roughness: 0.45, metalness: 0 },
  // These are the exact material values in
  // wonderduck_final_description_v5/urdf/wonderduck.urdf.
  // URDF RGB values are sRGB; tell Three.js explicitly so they are not
  // interpreted as already-linear values and rendered too bright.
  yellow: {
    color: [1, 209 / 255, 0], colorSpace: THREE.SRGBColorSpace,
    roughness: 0.4, metalness: 0,
  },
  deep_blue: {
    color: [16 / 255, 54 / 255, 104 / 255], colorSpace: THREE.SRGBColorSpace,
    roughness: 0.35, metalness: 0,
  },
  blue: {
    color: [16 / 255, 54 / 255, 104 / 255], colorSpace: THREE.SRGBColorSpace,
    roughness: 0.35, metalness: 0,
  },
  // Charcoal lets diffuse lighting reveal surfaces on otherwise pure-black brackets.
  black: {
    color: [48 / 255, 55 / 255, 64 / 255], colorSpace: THREE.SRGBColorSpace,
    roughness: 0.55, metalness: 0,
  },
  dark: { color: [0.012, 0.012, 0.014], roughness: 0.55, metalness: 0.3 },
  gray: { color: [0.256, 0.256, 0.279], roughness: 0.5, metalness: 0.35 },
  lens: { color: [0.01, 0.012, 0.02], roughness: 0.05, metalness: 0 },
};
const appearanceMaterials = Object.fromEntries(Object.entries(appearanceSpecs).map(([name, spec]) => [
  name,
  new THREE.MeshStandardMaterial({
    color: new THREE.Color().setRGB(...spec.color, spec.colorSpace),
    roughness: spec.roughness,
    metalness: spec.metalness,
    side: THREE.DoubleSide,
  }),
]));
// Current robot palettes share materials across rigs and delayed asset loads.
// Collision and official-reference materials remain independent.
const currentPaletteMaterials = {
  yellow: appearanceMaterials.yellow.clone(),
  deep_blue: appearanceMaterials.deep_blue.clone(),
  black: appearanceMaterials.black,
  face: appearanceMaterials.deep_blue.clone(),
  footPlate: appearanceMaterials.yellow.clone(),
};
const palettePartMaterials = new Map([
  ["p_head_roll_01", currentPaletteMaterials.face],
  ["p_left_ankle_01", currentPaletteMaterials.footPlate],
  ["p_right_ankle_01", currentPaletteMaterials.footPlate],
]);
const appearancePalettes = new Map([
  ["yellow-black", {
    accent: appearanceMaterials.black.color,
    shell: appearanceMaterials.yellow.color,
    face: appearanceMaterials.black.color,
    footPlate: appearanceMaterials.yellow.color,
  }],
  ["blue-yellow", {
    accent: appearanceMaterials.yellow.color,
    shell: appearanceMaterials.deep_blue.color,
  }],
  ["white-orange", {
    accent: new THREE.Color(0xff7a14),
    shell: new THREE.Color(0xf2f3f5),
  }],
]);
function setAppearancePalette(value) {
  const palette = appearancePalettes.get(value);
  if (!palette) {
    throw new Error(`未知外观配色: ${value}`);
  }
  currentPaletteMaterials.yellow.color.copy(palette.accent);
  currentPaletteMaterials.deep_blue.color.copy(palette.shell);
  currentPaletteMaterials.face.color.copy(palette.face ?? palette.shell);
  currentPaletteMaterials.footPlate.color.copy(palette.footPlate ?? palette.accent);
}
setAppearancePalette(document.querySelector("#appearance-palette").value);
document.querySelector("#appearance-palette").addEventListener("change", (event) => {
  setAppearancePalette(event.target.value);
});

const officialPartColors = {
  top_head_shell: "shell", bottom_head_shell: "orange", face_part: "face",
  noenoeil: "yellow", lens: "lens", m12_lens_holder: "dark",
  soft_mouth_top: "yellow", jaw: "orange", jaw_soft: "yellow",
  trunk_base: "shell", left_shell: "shell", right_shell: "shell",
  upper_leg_left: "shell", upper_leg_right: "shell", hip_l: "gray",
  foot_left: "orange", foot_right: "orange",
  ankle_left: "orange", ankle_right: "orange",
  sole_left: "yellow", sole_right: "yellow",
  xl330: "dark", leg: "gray", seeed_bearing__configuration_default: "dark",
  yaw2roll: "dark", bearing_roll: "dark", neck: "gray", np_f970: "dark",
  pcb__raspberry_pi_zero_2_w: "dark", elec_rpi_robot_hat_pcb: "dark",
  banana_pcb_locker: "dark", speaker: "dark",
  upper_leg_rigidity_plate: "gray", yaw_roll_motion: "gray",
  neck_pitch: "gray", motor_support: "gray", power_support: "gray",
  seeed_bearing__configuration__22x16x4: "gray",
};

const currentPartColors = {
  trunk_base: "yellow",
  left_hip_yaw: "black", right_hip_yaw: "black",
  left_hip_roll: "black", right_hip_roll: "black",
  left_hip_pitch: "black", right_hip_pitch: "black",
  left_knee: "black", right_knee: "black",
  left_ankle: "yellow", right_ankle: "yellow",
  left_sole_collision: "yellow", right_sole_collision: "yellow",
  head_pitch: "black", head_yaw: "black", head_roll: "black",
  mouth: "black", neck_pitch: "black",
};

function appearanceMaterial(meshName, isCurrentRobot, rgba) {
  const partMaterial = isCurrentRobot && palettePartMaterials.get(meshName);
  if (partMaterial) return partMaterial;
  if (rgba) {
    if (isCurrentRobot) {
      const rgb = rgba.slice(0, 3);
      if (Math.max(...rgb) < 0.1) return currentPaletteMaterials.black;
      for (const name of ["yellow", "deep_blue"]) {
        if (rgb.every((value, index) => Math.abs(value - appearanceSpecs[name].color[index]) < 1e-4)) {
          return currentPaletteMaterials[name];
        }
      }
    }
    return new THREE.MeshStandardMaterial({
      // Frozen CAD models also encode black brackets as near-black RGB values.
      color: isCurrentRobot && Math.max(...rgba.slice(0, 3)) < 0.1
        ? appearanceMaterials.black.color
        : new THREE.Color().setRGB(...rgba.slice(0, 3), THREE.SRGBColorSpace),
      opacity: rgba[3],
      transparent: rgba[3] < 1,
      roughness: 0.55,
      metalness: 0,
      side: THREE.DoubleSide,
    });
  }
  const colors = isCurrentRobot ? currentPartColors : officialPartColors;
  return appearanceMaterials[colors[meshName] || (isCurrentRobot ? "black" : "gray")];
}

const appearancePartPattern = /^__appearance__(.+)__(black|deep_blue|yellow)$/;

function appearanceParts(meshGeometries) {
  const parts = new Map();
  meshGeometries.forEach((geometry, name) => {
    const match = name.match(appearancePartPattern);
    if (!match) return;
    const list = parts.get(match[1]) || [];
    list.push({ geometry, color: match[2], name });
    parts.set(match[1], list);
  });
  return parts;
}

// Collision hulls share some faces with the opaque CAD visuals. Prefer their
// colour on coincident surfaces without drawing hidden contacts through shells.
Object.entries(collisionMaterials).forEach(([category, material]) => {
  if (category === "visual") return;
  material.polygonOffset = true;
  material.polygonOffsetFactor = -1;
  material.polygonOffsetUnits = -4;
});

let socket;
let reconnectTimer;
let manifest;
const robotRigs = new Map();
const robotAssets = new Map();
function configureComparison() {
  if (!manifest) return;
  const robots = manifest.robots.map(robot => isPoseMode() && robot.id === 'current'
    ? {...robot, label: '本机姿态仿真'} : robot);
  const live = robotRigs.get('live-console');
  if (live) robots.push({id: live.id, label: live.label});
  const comparison = (!isFrozenHome() || isJointLimitMode() || isInspectionMode()) && robots.length >= 2;
  document.body.dataset.comparison = comparison ? 'true' : 'false';
  document.body.dataset.comparisonCount = String(comparison ? robots.length : 0);
  comparisonView.configure(comparison ? robots : []);
}
const externalConsole = new ExternalConsole({
  scene,
  onModel: rig => { robotRigs.set(rig.id, rig); configureComparison(); },
  onRemove: () => { robotRigs.delete('live-console'); configureComparison(); },
  onStatus: message => {
    document.querySelector('#console-status').textContent = message;
    comparisonView.setStatus('live-console', {inspection_summary: message});
  },
});
let consoleAttempt = 0;
document.querySelector('#console-connect-form').addEventListener('submit', async event => {
  event.preventDefault();
  const attempt = ++consoleAttempt;
  const button = document.querySelector('#console-connect');
  button.disabled = true;
  document.querySelector('#console-disconnect').disabled = false;
  try {
    await externalConsole.connect(document.querySelector('#console-address').value);
  } catch (error) {
    if (attempt === consoleAttempt) {
      externalConsole.disconnect();
      document.querySelector('#console-status').textContent = `连接失败：${error.message}`;
      document.querySelector('#console-disconnect').disabled = true;
    }
  } finally {
    if (attempt === consoleAttempt) button.disabled = false;
  }
});
document.querySelector('#console-disconnect').addEventListener('click', () => {
  consoleAttempt++;
  externalConsole.disconnect();
  document.querySelector('#console-connect').disabled = false;
  document.querySelector('#console-disconnect').disabled = true;
});
const displayGeometriesByScene = new WeakMap();
const pendingStates = new Map();
let modelReady = false;
let modelLoading = false;
let lastSequence = -1;
let followInitialized = false;
let collisionDisplayMode = "appearance";
let hideHeadShell = false;
const headShellMeshes = new Set([
  "v_head_roll_2", "v_head_roll_3", "head_roll",
  "upper_head_collision", "lower_head_collision",
  "top_head_shell", "bottom_head_shell", "face_part",
]);

function isHeadShellGeometry(geometry) {
  return headShellMeshes.has(geometry.mesh)
    || geometry.name === "head_roll_ground_collision"
    || geometry.name === "head_bottom_ground_collision"
    || /_(top_head_shell|bottom_head_shell|face_part|upper_head_collision|lower_head_collision|head_roll|head_roll_ground_collision|head_bottom_ground_collision|head_roll_full_face_collision)$/.test(geometry.mesh);
}
let activeCollisionProfile = null;
let activeContactView = null;
let contactViewGeneration = 0;

function isComparisonView() {
  return modelReady && document.body.dataset.comparison === "true";
}

function isInspectionMode() {
  return manifest?.mode === "inspection";
}

function isJointLimitMode() {
  return manifest?.mode === "joint-limits";
}

function isFrozenHome() {
  return manifest?.mode === "home" || manifest?.mode === "home-collisions" || isJointLimitMode() || isInspectionMode();
}

function isPoseMode() {
  return manifest?.mode === "pose";
}

function isFixedContactComparison() {
  return manifest?.mode === "home-collisions"
    && (!manifest.initial_collision_profile || manifest.collision_profile_labels);
}

function configureCollisionLegend() {
  let legend = document.querySelector("#collision-legend");
  if (!legend) {
    legend = document.createElement("div");
    legend.id = "collision-legend";
    Object.assign(legend.style, {display: "flex", gap: "12px", flexWrap: "wrap", fontSize: "12px"});
    document.querySelector(".display-controls").append(legend);
    const labels = {
      ground: "接地", shin: "小腿接地", foot: "足底接地", self: "仅自身碰撞",
    };
    if (manifest.robots.some((robot) => robot.collision_profiles?.ground_extra
        || robot.collision_profiles?.ground_torso_extra)) {
      labels.added = "新增碰撞（实验：接地及自身碰撞）";
    }
    for (const [category, label] of Object.entries(labels)) {
      const item = document.createElement("span");
      item.textContent = `● ${label}`;
      item.style.color = `#${collisionMaterials[category].color.getHexString()}`;
      legend.append(item);
    }
    legend.append("灰色：外观参考 · 彩色：当前任务碰撞体");
  }
  legend.hidden = !isFixedContactComparison();
  legend.style.display = legend.hidden ? "none" : "flex";
}

function setConnection(state, label) {
  connection.dataset.state = state;
  connectionLabel.textContent = label;
}

const taskKeys = ["g", "r", "i", "j", "y", "k", "l"];

function connect() {
  clearTimeout(reconnectTimer);
  setConnection("connecting", "连接中");
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${window.location.host}/ws`);
  socket.addEventListener("open", () => setConnection("connected", "已连接"));
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "manifest") {
      manifest = message;
      for (const key of taskKeys) {
        document.querySelectorAll(`[data-command="${key}"]`).forEach((button) => {
          button.style.display = message.velocity_only && key !== message.task_command ? "none" : "";
        });
      }
      poseEditor.configure(isPoseMode());
      jointLimitEditor.configure(isJointLimitMode());
      headCommandPanel.configure(message.head_controls);
      recoveryPoseControl.hidden = !message.recovery_poses;
      recoveryPoseSelect.disabled = !message.recovery_poses;
      repeatRecoveryPose.disabled = !message.recovery_poses;
      document.body.dataset.viewerMode = message.mode || "inference";
      document.title = isPoseMode() ? "姿态仿真" : "Robot Simulator";
      if (isJointLimitMode()) document.title = "关节限位确认 · 完整有色模型";
      if (isInspectionMode()) document.title = "IMU与嘴尖位置确认 · 只读";
      policyLabel.previousElementSibling.textContent = isPoseMode() ? "姿态" : "策略";
      commandLabel.parentElement.hidden = isPoseMode();
      forceStatus.parentElement.hidden = false;
      motionInputs.forEach((input, index) => {
        input.value = String(Math.max(...message.motion_limits[index].map(Math.abs)));
        input.disabled = false;
      });
      motionEdited = false;
      pendingMotionLimits = null;
      motionStatus.textContent = "已应用 · 按方向键行走";
      if (!modelReady) activeCollisionProfile = message.initial_collision_profile || null;
      if (!modelReady) setCollisionDisplayMode(
        message.mode === "home-collisions" ? "hull" : "appearance",
      );
      const profileSwitch = document.querySelector("#collision-profile-switch");
      profileSwitch.hidden = message.mode !== "home-collisions" || !activeCollisionProfile;
      document.querySelector("#collision-display-switch").hidden = message.mode !== "home-collisions";
      document.querySelector("#toggle-collision-display").hidden = message.mode === "home-collisions" || isJointLimitMode();
      if (message.collision_profile_labels) {
        profileSwitch.replaceChildren();
        Object.entries(message.collision_profile_labels).forEach(([profile, label]) => {
          const button = document.createElement("button");
          button.type = "button";
          button.dataset.collisionProfile = profile;
          button.textContent = label;
          profileSwitch.append(button);
        });
      }
      profileSwitch.querySelectorAll("button").forEach((button) => {
        button.setAttribute("aria-pressed", String(button.dataset.collisionProfile === activeCollisionProfile));
      });
      document.querySelector('#console-connect-form').hidden = !isPoseMode();
      configureComparison();
      renderer.toneMappingExposure = manifest.mode === "home" ? 0.72 : 1.05;
      controlsPanel.style.display = manifest.mode === "home" ? "none" : "";
      controlsPanel.querySelectorAll(".control-group").forEach((group) => {
        group.style.display = (isFrozenHome() && !group.contains(document.querySelector("#reset-camera")))
          || (isPoseMode() && !group.matches("#hold-pose-control, .display-controls, #pose-reset-control, .force-controls"))
          ? "none" : "";
      });
      document.querySelector("#toggle-force-arrow").style.display = isFrozenHome() ? "none" : "";
      document.querySelector(".telemetry").style.display = isFrozenHome() ? "none" : "";
      configureCollisionLegend();
      if (message.contact_views) configureContactViews(message.contact_views);
      loadRobots(message);
    } else if (message.type === "state") {
      receiveState(message);
    } else if (message.type === "error") {
      console.error(message.message);
      forceStatus.textContent = `指令错误：${message.message}`;
      motionStatus.textContent = `指令错误：${message.message}`;
      pendingMotionLimits = null;
      precisionPending = false;
      updatePrecisionButtons();
      precisionMessage.textContent = `指令错误：${message.message}`;
      if (isPoseMode()) poseEditor.showMessage(message.message, true);
      if (isJointLimitMode()) jointLimitEditor.showMessage(message.message, true);
      if (manifest?.head_controls) headCommandPanel.showMessage(message.message);
    }
  });
  socket.addEventListener("close", () => {
    recoveryPoseSelect.disabled = true;
    repeatRecoveryPose.disabled = true;
    poseEditor.disconnected();
    headCommandPanel.disconnected();
    jointLimitEditor.disconnected();
    endRobotGrab();
    setConnection("disconnected", "已断开");
    pendingSpeed = null;
    precisionEnabled = false;
    precisionPending = false;
    updatePrecisionButtons();
    precisionMessage.textContent = "未连接，微动不可用";
    reconnectTimer = window.setTimeout(connect, 1000);
  });
  socket.addEventListener("error", () => socket.close());
}

function setMujocoPose(object, position, quaternion) {
  object.position.fromArray(position);
  object.quaternion.set(
    quaternion[1],
    quaternion[2],
    quaternion[3],
    quaternion[0],
  );
}

function buildRobotRig(gltf, nextKinematics, robotManifest) {
  let meshGeometries = displayGeometriesByScene.get(gltf.scene);
  if (!meshGeometries) {
    meshGeometries = new Map();
    const collisionMeshes = robotManifest.collision_meshes || {};
    const profileMeshes = Object.values(robotManifest.collision_profiles || {});
    const neededMeshes = new Set();
    const neededHulls = new Set();
    nextKinematics.bodies.forEach((body) => body.geometries.forEach((geometry) => {
      if (geometry.primitive === "sphere") return;
      const key = `${body.name}/${geometry.mesh}`;
      const isContact = Boolean(collisionMeshes[key] || profileMeshes.some((meshes) => meshes[key]));
      if (!geometry.collision_only || isContact) neededMeshes.add(geometry.mesh);
      if (isContact) neededHulls.add(`${geometry.mesh}__convex`);
    }));
    const splitMeshes = new Set();
    gltf.scene.traverse((object) => {
      if (object.isMesh) {
        const match = object.name.match(appearancePartPattern);
        if (match) splitMeshes.add(match[1]);
      }
    });
    gltf.scene.traverse((object) => {
      if (!object.isMesh || !object.name) return;
      if (object.name.endsWith("__convex")) {
        if (neededHulls.has(object.name)) meshGeometries.set(object.name, object.geometry);
        return;
      }
      const split = object.name.match(appearancePartPattern);
      if (split ? !neededMeshes.has(split[1])
        : !neededMeshes.has(object.name) || splitMeshes.has(object.name)) return;
      if (!object.geometry.attributes.normal) {
        throw new Error(`GLB 缺少预计算法线: ${object.name}`);
      }
      meshGeometries.set(object.name, object.geometry);
    });
    displayGeometriesByScene.set(gltf.scene, meshGeometries);
  }
  const colorOverlays = appearanceParts(meshGeometries);

  const bodyContents = new Map();
  const bodyNodes = new Map();
  const jointNodes = [];
  const freeNodes = [];
  let rootPose;
  let rootQposAddress;

  nextKinematics.bodies.forEach((body) => {
    const bodyNode = new THREE.Group();
    bodyNode.name = `body:${body.name}`;
    const joint = body.joint;
    let content = bodyNode;
    if (joint?.type === "free") {
      freeNodes.push({object: bodyNode, qposAddress: joint.qpos_address});
      if (body.name === nextKinematics.root_free_joint.body) {
        rootPose = bodyNode;
        rootQposAddress = joint.qpos_address;
      }
    } else {
      setMujocoPose(bodyNode, body.position, body.quaternion);
    }

    if (joint?.type === "hinge") {
      const pivot = new THREE.Group();
      pivot.position.fromArray(joint.position);
      const motion = new THREE.Group();
      const offset = new THREE.Group();
      offset.position.fromArray(joint.position).multiplyScalar(-1);
      bodyNode.add(pivot);
      pivot.add(motion);
      motion.add(offset);
      content = offset;
      jointNodes.push({
        motion,
        axis: new THREE.Vector3().fromArray(joint.axis).normalize(),
        qposAddresses: joint.qpos_addresses,
        reference: joint.reference,
      });
    } else if (joint && joint.type !== "free") {
      throw new Error(`不支持的 MuJoCo 关节类型: ${joint.type}`);
    }

    bodyNodes.set(body.name, bodyNode);
    bodyContents.set(body.name, content);
  });

  nextKinematics.bodies.forEach((body) => {
    const parent = body.parent
      ? bodyContents.get(body.parent)
      : coordinateRoot;
    if (!parent) throw new Error(`运动学文件缺少父 body: ${body.parent}`);
    parent.add(bodyNodes.get(body.name));
  });
  if (!rootPose || !Number.isInteger(rootQposAddress)) {
    throw new Error("运动学文件缺少根部 free joint");
  }

  nextKinematics.bodies.forEach((body) => {
    const content = bodyContents.get(body.name);
    const collisionMeshes = robotManifest.collision_meshes || {};
    const profileMeshes = robotManifest.collision_profiles;
    body.geometries.forEach((geometry) => {
      if (manifest?.mode === "home" && geometry.collision_only) return;
      const key = `${body.name}/${geometry.mesh}`;
      if (geometry.collision_only && !collisionMeshes[key]
          && !Object.values(profileMeshes || {}).some((meshes) => meshes[key])) return;
      const overlays = colorOverlays.get(geometry.mesh);
      if (overlays) {
        if (geometry.collision_only || collisionMeshes[key]
            || Object.values(profileMeshes || {}).some((meshes) => meshes[key])) {
          throw new Error(`分色可视网格不能用作碰撞网格: ${geometry.mesh}`);
        }
        overlays.forEach((overlay) => {
          const overlayMaterial = robotManifest.id === "current" || isJointLimitMode() || isInspectionMode()
            ? currentPaletteMaterials[overlay.color] : appearanceMaterials[overlay.color];
          const overlayMesh = new THREE.Mesh(overlay.geometry, overlayMaterial);
          overlayMesh.name = `${geometry.name}:${overlay.name}`;
          overlayMesh.userData.contactDisplay = {
            visualOverlay: true,
            isHeadShell: isHeadShellGeometry(geometry),
            appearance: overlayMaterial,
          };
          setMujocoPose(overlayMesh, geometry.position, geometry.quaternion);
          content.add(overlayMesh);
        });
        return;
      }
      const source = geometry.primitive === "sphere"
        ? new THREE.SphereGeometry(geometry.radius, 24, 16)
        : meshGeometries.get(geometry.mesh);
      if (!source) throw new Error(`GLB 缺少网格: ${geometry.mesh}`);
      const mesh = new THREE.Mesh(
        source,
        collisionMaterials.visual,
      );
      mesh.name = geometry.name;
      const isContact = Boolean(collisionMeshes[key]);
      const hull = meshGeometries.get(`${geometry.mesh}__convex`);
      if ((isContact || Object.values(profileMeshes || {}).some((meshes) => meshes[key])) && !hull) {
        throw new Error(`GLB 缺少碰撞凸包: ${geometry.mesh}`);
      }
      mesh.userData.contactDisplay = {
        isContact, category: collisionMeshes[key], surface: source, hull, key,
        collisionOnly: geometry.collision_only,
        isHeadShell: isHeadShellGeometry(geometry),
        isFootSole: geometry.mesh === "left_sole_collision" || geometry.mesh === "right_sole_collision",
        appearance: appearanceMaterial(geometry.mesh, robotManifest.id === "current" || isJointLimitMode() || isInspectionMode(),
                                       geometry.appearance_rgba),
      };
      applyCollisionDisplay(mesh);
      setMujocoPose(mesh, geometry.position, geometry.quaternion);
      content.add(mesh);
    });
  });
  return {
    jointNodes, freeNodes, rootPose, rootQposAddress, bodyContents,
    collisionProfiles: robotManifest.collision_profiles || null,
    collisionMeshes: robotManifest.collision_meshes || {},
  };
}

function applyQpos(rig, qpos) {
  rig.freeNodes.forEach(({object, qposAddress: address}) => {
    object.position.set(qpos[address], qpos[address + 1], qpos[address + 2]);
    object.quaternion.set(qpos[address + 4], qpos[address + 5],
                          qpos[address + 6], qpos[address + 3]);
  });
  rig.jointNodes.forEach(({ motion, axis, qposAddresses, reference }) => {
    const angle = qposAddresses.reduce((sum, address) => sum + qpos[address], -reference);
    motion.quaternion.setFromAxisAngle(axis, angle);
  });
}

function applyCollisionDisplay(mesh) {
  const display = mesh.userData.contactDisplay;
  if (!display) return;
  if (hideHeadShell && display.isHeadShell) {
    mesh.visible = false;
    return;
  }
  if (display.visualOverlay) {
    mesh.visible = collisionDisplayMode === "appearance";
    mesh.material = display.appearance;
    return;
  }
  const context = isFixedContactComparison() && !display.isContact && !display.collisionOnly;
  mesh.visible = collisionDisplayMode === "appearance" ? (!display.collisionOnly || display.isFootSole)
    : display.isContact || context;
  mesh.geometry = collisionDisplayMode === "hull" && display.isContact
    ? display.hull : display.surface;
  mesh.material = collisionDisplayMode === "appearance"
    ? display.appearance : context ? collisionContextMaterial
      : collisionMaterials[display.isAddedContact ? "added" : display.category || "visual"];
}

function applyCollisionProfile(rig) {
  const categories = rig.collisionProfiles
    ? rig.collisionProfiles[activeCollisionProfile] : rig.collisionMeshes;
  if (!categories) throw new Error(`缺少碰撞类型: ${activeCollisionProfile}`);
  rig.rootPose.traverse((object) => {
    if (!object.isMesh || !object.userData.contactDisplay) return;
    const display = object.userData.contactDisplay;
    const category = categories[display.key];
    display.isContact = Boolean(category);
    display.category = category;
    display.isAddedContact = ["ground_extra", "ground_torso_extra"].includes(activeCollisionProfile)
      && Boolean(category) && category !== rig.collisionProfiles.ground[display.key];
    applyCollisionDisplay(object);
  });
}

function createHomeLabel(label) {
  const surface = document.createElement("canvas");
  surface.width = 512;
  surface.height = 128;
  const context = surface.getContext("2d");
  context.fillStyle = "#ffffff";
  context.font = "600 44px system-ui";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.shadowColor = "#07121b";
  context.shadowBlur = 10;
  context.fillText(label, 256, 64);
  const texture = new THREE.CanvasTexture(surface);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false }));
  sprite.position.set(0, 0, .22);
  sprite.scale.set(.25, .063, 1);
  sprite.renderOrder = 20;
  return sprite;
}

async function loadRobotAssets(robotManifest) {
  const loader = new GLTFLoader();
  const [gltf, response] = await Promise.all([
    loader.loadAsync(robotManifest.asset),
    fetch(robotManifest.kinematics, { cache: "no-store" }),
  ]);
  if (!response.ok) throw new Error(`运动学文件加载失败: HTTP ${response.status}`);
  return [gltf, await response.json()];
}

async function loadRobot(robotManifest) {
  try {
    const assetKey = `${robotManifest.asset}|${robotManifest.kinematics}`;
    if (!robotAssets.has(assetKey)) robotAssets.set(assetKey, loadRobotAssets(robotManifest));
    const [gltf, kinematics] = await robotAssets.get(assetKey);
    if (kinematics.version !== 1 || kinematics.nq !== robotManifest.nq) {
      throw new Error("GLB、运动学文件和 MuJoCo 模型不匹配");
    }
    const rig = buildRobotRig(gltf, kinematics, robotManifest);
    rig.id = robotManifest.id;
    if (robotManifest.inspection) addModelInspection(rig.bodyContents, robotManifest.inspection);
    if (activeCollisionProfile) applyCollisionProfile(rig);
    rig.label = robotManifest.label;
    rig.forceGroup = new THREE.Group();
    rig.forceGroup.visible = false;
    rig.forceArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), .15, 0xff7a00, .035, .022);
    rig.forcePoint = new THREE.Mesh(new THREE.SphereGeometry(.006, 12, 8), new THREE.MeshBasicMaterial({ color: 0xff7a00 }));
    rig.forceGroup.add(rig.forceArrow, rig.forcePoint);
    coordinateRoot.add(rig.forceGroup);
    rig.forceGroup.traverse((object) => {
      if (object.material) {
        object.material.transparent = true;
        object.material.depthTest = false;
        object.material.depthWrite = false;
        object.material.toneMapped = false;
        object.renderOrder = 10;
      }
    });
    if (isFrozenHome()) rig.rootPose.add(createHomeLabel(robotManifest.label));
    const pending = pendingStates.get(robotManifest.id);
    if (pending?.qpos?.length === kinematics.nq) {
      rig.qposCurrent = pending.qpos.slice();
      rig.qposTarget = pending.qpos.slice();
    } else {
      rig.qposCurrent = kinematics.qpos0.slice();
      rig.qposTarget = rig.qposCurrent.slice();
    }
    applyQpos(rig, rig.qposCurrent);
    robotRigs.set(robotManifest.id, rig);
  } catch (error) {
    throw new Error(`${robotManifest.label} 模型加载失败: ${error}`);
  }
}

async function loadRobots(nextManifest) {
  if (modelReady || modelLoading) return;
  modelLoading = true;
  try {
    if (nextManifest.protocol !== 3 || !Array.isArray(nextManifest.robots) || !nextManifest.robots.length) {
      throw new Error(`不支持的浏览器协议: ${nextManifest.protocol}`);
    }
    const selected = nextManifest.contact_views?.[activeContactView]?.archive_robot;
    const loads = nextManifest.robots.filter((robot) => !nextManifest.contact_views
      || ["current", "official", selected].includes(robot.id)).map(loadRobot);
    if (nextManifest.terrain) {
      loads.push(new GLTFLoader().loadAsync(nextManifest.terrain).then((gltf) => {
        coordinateRoot.add(gltf.scene);
        ground.visible = false;
      }));
    }
    await Promise.all(loads);
    modelReady = true;
    if (nextManifest.contact_views) document.querySelector("#contact-review-select").disabled = false;
    resetPresentationCamera();
    loading.hidden = true;
  } catch (error) {
    loading.textContent = "模型加载失败";
    console.error(error);
  } finally {
    modelLoading = false;
  }
}

function configureContactViews(views) {
  document.querySelector("#collision-profile-switch").hidden = true;
  let select = document.querySelector("#contact-review-select");
  if (!select) {
    const group = document.createElement("label");
    group.textContent = "任务／归档候选 ";
    select = document.createElement("select");
    select.id = "contact-review-select";
    select.setAttribute("aria-label", "任务与归档候选");
    group.append(select);
    const note = document.createElement("output");
    note.id = "contact-review-note";
    Object.assign(note.style, {display: "block", whiteSpace: "pre-wrap", maxWidth: "900px"});
    document.querySelector(".display-controls").append(group, note);
    select.addEventListener("change", () => selectContactView(select.value));
  }
  select.replaceChildren();
  Object.entries(views).forEach(([key, view]) => {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = view.label;
    select.append(option);
  });
  activeContactView = activeContactView && views[activeContactView]
    ? activeContactView : Object.keys(views)[0];
  select.value = activeContactView;
  select.disabled = !modelReady;
  activeCollisionProfile = views[activeContactView].profile;
  document.querySelector("#contact-review-note").textContent = views[activeContactView].note;
}

async function selectContactView(key) {
  const generation = ++contactViewGeneration;
  activeContactView = key;
  const view = manifest.contact_views[key];
  activeCollisionProfile = view.profile;
  document.querySelector("#contact-review-note").textContent = view.note;
  robotRigs.forEach((rig, id) => {
    rig.rootPose.visible = ["current", "official"].includes(id) || id === view.archive_robot;
    if (rig.rootPose.visible) applyCollisionProfile(rig);
  });
  if (!view.archive_robot) {
    loading.hidden = true;
    return;
  }
  if (!robotRigs.has(view.archive_robot)) {
    loading.hidden = false;
    loading.textContent = "正在加载所选归档模型";
    document.querySelector("#contact-review-select").disabled = true;
    try {
      await loadRobot(manifest.robots.find((robot) => robot.id === view.archive_robot));
    } catch (error) {
      loading.textContent = `归档模型加载失败：${error.message}`;
      return;
    } finally {
      document.querySelector("#contact-review-select").disabled = false;
    }
  }
  if (generation === contactViewGeneration) {
    loading.hidden = true;
    resetPresentationCamera();
  }
}

function receiveState(message) {
  if (message.sequence <= lastSequence || !message.robots) return;
  lastSequence = message.sequence;
  const statuses = [];
  manifest.robots.forEach((robot) => {
    const state = message.robots[robot.id];
    if (!state || !Array.isArray(state.qpos) || state.qpos.length !== robot.nq) {
      console.error(`收到 ${robot.id} 长度不匹配的 MuJoCo qpos`);
      return;
    }
    const qpos = state.qpos.map(Number);
    const previousStatus = pendingStates.get(robot.id)?.status;
    if (robot.id === "current" && previousStatus
      && previousStatus.reset_count !== state.status.reset_count) {
      endRobotGrab();
      forceForm.reset();
    }
    if (robot.id === "current" && Array.isArray(state.status.motion_limits)) {
      const limits = state.status.motion_limits.map((bounds) => Math.max(...bounds.map(Math.abs)));
      if (pendingMotionLimits && limits.every((value, index) => value === pendingMotionLimits[index])) {
        pendingMotionLimits = null;
        if (!motionEdited) motionStatus.textContent = "已应用 · 按方向键行走";
      }
      if (!motionEdited && !pendingMotionLimits && !motionInputs.includes(document.activeElement)) {
        motionInputs.forEach((input, index) => { input.value = String(limits[index]); });
      }
    }
    pendingStates.set(robot.id, { qpos, status: state.status || {}, receivedAt: performance.now() });
    const rig = robotRigs.get(robot.id);
    if (rig) {
      rig.qposTarget = qpos;
      if (rig.resetCount !== state.status.reset_count) {
        rig.resetCount = state.status.reset_count;
        rig.qposCurrent = qpos.slice();
        rig.displayFilter = null;
        applyQpos(rig, qpos);
      }
    }
    statuses.push({ label: robot.label, status: state.status || {} });
    comparisonView.setStatus(robot.id, state.status || {});
  });
  const joined = (formatter) => statuses
    .map(({ label, status }) => `${label} ${formatter(status)}`)
    .join("\n");
  policyLabel.textContent = joined((status) => `${status.policy || "--"}${status.enabled === false ? " / 策略关闭" : ""}${status.simulation_paused ? " / 仿真暂停" : ""}`);
  commandLabel.textContent = joined((status) => status.precision
    ? formatPrecisionPose(status.precision.target)
    : Array.isArray(status.command)
      ? status.command.map((value) => Number(value).toFixed(2)).join(" / ") : "--");
  bodyVelocityLabel.textContent = joined((status) => Array.isArray(status.body_velocity)
    ? status.body_velocity.map(formatSigned).join(" / ") : "--");
  trunkHeightLabel.textContent = joined((status) => Number.isFinite(status.trunk_height_mm)
    ? `${Number(status.trunk_height_mm).toFixed(1)} mm` : "--");
  rpyLabel.textContent = joined((status) => Array.isArray(status.rpy_deg)
    ? status.rpy_deg.map((value, index) => `${"RPY"[index]} ${Number(value).toFixed(1)}°`).join(" / ") : "--");
  imuAngularVelocityLabel.textContent = joined((status) => Array.isArray(status.imu_angular_velocity)
    ? formatVector(status.imu_angular_velocity) : "--");
  projectedGravityLabel.textContent = joined((status) => Array.isArray(status.projected_gravity)
    ? formatVector(status.projected_gravity) : "--");
  const currentStatus = pendingStates.get("current")?.status || {};
  if (currentStatus.reset_pose) recoveryPoseSelect.value = `reset_pose_${currentStatus.reset_pose}`;
  updatePrecision(currentStatus);
  holdPoseControl.hidden = !isPoseMode();
  poseEditor.update(currentStatus);
  jointLimitEditor.update(currentStatus);
  headCommandPanel.update(currentStatus.head_pose);
  holdPoseControl.querySelectorAll("[data-hold-pose]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.holdPose === currentStatus.hold_pose));
  });
  const singleLeg = currentStatus.single_leg;
  singleLegControl.hidden = !singleLeg;
  singleLegControl.querySelectorAll("[data-single-leg-posture]").forEach((button) => {
    button.setAttribute("aria-pressed", String(Boolean(
      singleLeg?.active && button.dataset.singleLegPosture === singleLeg.posture,
    )));
  });
  const paused = currentStatus.simulation_paused === true;
  pauseButton.disabled = typeof currentStatus.simulation_paused !== "boolean" || isFrozenHome();
  pauseButton.setAttribute("aria-pressed", String(paused));
  pauseButton.setAttribute("aria-label", paused ? "继续仿真" : "暂停仿真");
  pauseButton.title = isPoseMode()
    ? (paused ? "从当前状态继续物理仿真" : "暂停物理仿真，保留当前状态")
    : (paused ? "从当前状态继续物理与策略" : "暂停物理与策略，保留当前状态");
  pauseButton.querySelector("span").textContent = paused ? "继续" : "暂停";
  const jumpButton = document.querySelector('[data-command="j"]');
  const rollButton = document.querySelector('[data-command="r"]');
  rollButton.title = currentStatus.roulade?.repeat
    ? "按住连续前滚翻，松开完成当前圈并回HOME（R）" : "前滚翻（R）";
  jumpButton.disabled = !currentStatus.jump?.ready;
  jumpButton.title = !currentStatus.jump ? "未加载跳跃模型"
    : currentStatus.enabled === false ? "请先启用策略"
    : currentStatus.jump.ready ? "当前机器人单次向前跳（J）"
    : "等待站稳或本次跳跃结束";
  for (const [foot, key, label] of [["left", "k", "左"], ["right", "l", "右"]]) {
    const button = document.querySelector(`[data-command="${key}"]`);
    const kick = currentStatus.kicks?.[foot];
    button.disabled = !kick?.ready;
    button.title = !kick?.loaded ? `未加载${label}脚踢球模型`
      : kick.ready ? `${label}脚踢球（${key.toUpperCase()}）${manifest?.velocity_only ? "" : "，可先用鼠标拖动球摆位"}`
      : "请先松开球、启用策略并等待当前动作结束";
  }
  speedControl.hidden = !Number.isFinite(currentStatus.simulation_speed);
  if (Number.isFinite(currentStatus.simulation_speed)) {
    if (pendingSpeed === currentStatus.simulation_speed) pendingSpeed = null;
    if (pendingSpeed === null) showSimulationSpeed(currentStatus.simulation_speed);
  }
  const rtf = Number.isFinite(currentStatus.rtf) ? `${Number(currentStatus.rtf).toFixed(2)}x` : "--";
  const publishHz = Number.isFinite(currentStatus.publish_hz)
    ? `${Number(currentStatus.publish_hz).toFixed(1)} Hz` : "-- Hz";
  runtimeLabel.textContent = `${rtf} / ${publishHz}`;
  forceStatus.textContent = joined((status) => {
    const force = status.force;
    if (force?.active) return `施力中 ${force.force_n} N · 剩余 ${Math.round(force.remaining_s * 1000)} ms`;
    if (!showForceArrow) return "未施力 · 箭头已隐藏";
    return forcePreview ? "未施力 · 箭头为预览" : "未施力 · 参数待补全";
  });
}

function formatSigned(value) {
  return Number(value).toFixed(2).replace(/^(-?)/, (sign) => sign || "+");
}

function formatVector(values) {
  return values
    .map((value, index) => `${"XYZ"[index]} ${formatSigned(value)}`)
    .join(" / ");
}

function sendCommand(key) {
  if (isFrozenHome()) return;
  if (manifest?.velocity_only && taskKeys.includes(key) && key !== manifest.task_command) return;
  if (key === "p") {
    sendForce();
    return;
  }
  if (isPoseMode()) {
    if (!["pose_home", "pose_zero", "reset", "pause"].includes(key)) return;
    if (key === "reset") poseEditor.flush();
    if (key !== "pause") poseEditor.clearPending();
  }
  if (key === "reset" || key.startsWith("reset_pose_")) {
    forceForm.reset();
    headCommandPanel.clearPending();
  }
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  if (precisionStatus && ["clear_motion", "reset"].includes(key)) precisionPending = false;
  socket.send(JSON.stringify({ type: "command", key }));
}

recoveryPoseSelect.addEventListener("change", () => {
  sendCommand(recoveryPoseSelect.value);
});
repeatRecoveryPose.addEventListener("click", () => sendCommand(recoveryPoseSelect.value));

speedSlider.addEventListener("input", () => {
  showSimulationSpeed(speedSlider.value);
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    showSimulationSpeed(pendingStates.get("current")?.status?.simulation_speed ?? 1);
    return;
  }
  pendingSpeed = Number(speedSlider.value);
  socket.send(JSON.stringify({ type: "speed", speed: pendingSpeed }));
});

function sendForce() {
  if (isFrozenHome()) return;
  if (!forceForm.reportValidity()) return;
  updateForcePreview();
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    forceStatus.textContent = "未连接，未施力";
    return;
  }
  socket.send(JSON.stringify({
    type: "force",
    ...forcePreview,
  }));
}

forceForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendForce();
});

motionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (isPoseMode() || precisionStatus) return;
  if (!motionForm.reportValidity()) return;
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    motionStatus.textContent = "未连接，未应用速度上限";
    return;
  }
  pendingMotionLimits = motionInputs.map((input) => input.valueAsNumber);
  motionEdited = false;
  socket.send(JSON.stringify({ type: "motion_limits", limits: pendingMotionLimits }));
  motionStatus.textContent = "正在应用…";
});

document.querySelector("#toggle-force-arrow").addEventListener("click", (event) => {
  showForceArrow = !showForceArrow;
  event.currentTarget.setAttribute("aria-pressed", String(showForceArrow));
  event.currentTarget.title = `${showForceArrow ? "隐藏" : "显示"}扰动箭头（仅影响显示）`;
});

const keyMap = {
  ArrowUp: "up",
  ArrowDown: "down",
  ArrowLeft: "left",
  ArrowRight: "right",
  " ": " ",
  a: "a",
  e: "e",
  t: "t",
  g: "g",
  y: "y",
  p: "p",
  h: "h",
  b: "b",
  z: "z",
  s: "s",
  k: "k",
  l: "l",
  r: "r",
  i: "i",
  j: "j",
};

let rollHoldActive = false;
const releaseStop = document.querySelector("#release-stop");
const motionAxes = { up: "x", down: "x", left: "y", right: "y", a: "yaw", e: "yaw" };
const heldMotion = new Map();

function holdMotion(source, command) {
  if (heldMotion.has(source)) return;
  heldMotion.set(source, command);
  sendCommand(`motion_hold_${command}`);
}

function releaseMotion(source) {
  const command = heldMotion.get(source);
  if (!command) return;
  heldMotion.delete(source);
  const axis = motionAxes[command];
  const remaining = [...heldMotion.values()].filter((value) => motionAxes[value] === axis);
  if (remaining.length) sendCommand(`motion_hold_${remaining.at(-1)}`);
  else sendCommand(`motion_release_${axis}`);
}

function releaseAllMotion() {
  for (const source of [...heldMotion.keys()]) releaseMotion(source);
}

releaseStop.addEventListener("change", () => {
  if (!releaseStop.checked) releaseAllMotion();
});

function isContinuousRoll() {
  return pendingStates.get("current")?.status?.roulade?.repeat === true;
}

function setRollHeld(active) {
  if (rollHoldActive === active) return;
  rollHoldActive = active;
  sendCommand(active ? "roulade_hold" : "roulade_release");
  document.querySelector('[data-command="r"]')?.classList.toggle("active", active);
}

window.addEventListener("keydown", (event) => {
  if (isPoseMode() && event.key.toLowerCase() !== "p") return;
  if (event.target.closest("input, select, textarea, button, summary, [contenteditable]")) return;
  if (event.repeat) return;
  const command = keyMap[event.key] || keyMap[event.key.toLowerCase()];
  if (!command) return;
  event.preventDefault();
  if (precisionStatus && motionAxes[command]) {
    const sign = ["down", "right", "e"].includes(command) ? -1 : 1;
    precisionControl.querySelector(`[data-precision-axis="${motionAxes[command]}"][data-precision-sign="${sign}"]`).click();
    return;
  }
  if (releaseStop.checked && motionAxes[command]) holdMotion(`key:${event.code}`, command);
  else if (command === "r" && isContinuousRoll()) setRollHeld(true);
  else sendCommand(command);
  const button = document.querySelector(`[data-command="${CSS.escape(command)}"]`);
  button?.classList.add("active");
});

window.addEventListener("keyup", (event) => {
  const command = keyMap[event.key] || keyMap[event.key.toLowerCase()];
  if (!command) return;
  releaseMotion(`key:${event.code}`);
  if (command === "r" && rollHoldActive) setRollHeld(false);
  const button = document.querySelector(`[data-command="${CSS.escape(command)}"]`);
  button?.classList.remove("active");
});

document.querySelectorAll("[data-command]").forEach((button) => {
  button.addEventListener("click", () => {
    const command = button.dataset.command;
    if (button.dataset.motionHoldClick === "true") {
      delete button.dataset.motionHoldClick;
      return;
    }
    if (releaseStop.checked && motionAxes[command]) return;
    if (command === "r" && isContinuousRoll()) return;
    sendCommand(motionAxes[command] ? `motion_hold_${command}` : command);
  });
  if (motionAxes[button.dataset.command]) {
    button.addEventListener("pointerdown", (event) => {
      delete button.dataset.motionHoldClick;
      if (!releaseStop.checked || event.button !== 0) return;
      event.preventDefault();
      button.dataset.motionHoldClick = "true";
      button.setPointerCapture(event.pointerId);
      holdMotion(`pointer:${event.pointerId}`, button.dataset.command);
      button.classList.add("active");
    });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(event, (input) => {
        releaseMotion(`pointer:${input.pointerId}`);
        button.classList.remove("active");
      });
    }
    button.addEventListener("keydown", (event) => {
      if (!releaseStop.checked || ![" ", "Enter"].includes(event.key) || event.repeat) return;
      event.preventDefault();
      holdMotion(`button:${event.code}`, button.dataset.command);
      button.classList.add("active");
    });
    button.addEventListener("keyup", (event) => {
      if (![" ", "Enter"].includes(event.key)) return;
      releaseMotion(`button:${event.code}`);
      button.classList.remove("active");
    });
  }
  if (button.dataset.command === "r") {
    button.addEventListener("pointerdown", (event) => {
      if (!isContinuousRoll() || event.button !== 0) return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);
      setRollHeld(true);
    });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(event, () => setRollHeld(false));
    }
  }
});

window.addEventListener("blur", () => { setRollHeld(false); releaseAllMotion(); });
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { setRollHeld(false); releaseAllMotion(); }
});

function resetPresentationCamera() {
  const comparison = isComparisonView();
  controls.enabled = !comparison;
  if (comparison) {
    comparisonView.reset();
  } else {
    if (isFrozenHome()) {
      const aspect = window.innerWidth / window.innerHeight;
      const distance = Math.max(1.35, 1.0 / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * aspect));
      controls.target.set(-.025, .14, 0);
      camera.position.set(.5, .35, .7).normalize().multiplyScalar(distance).add(controls.target);
    } else {
      camera.position.copy(homeCamera);
      controls.target.copy(homeTarget);
    }
  }
  followInitialized = false;
  controls.update();
}

document.querySelector("#reset-camera").addEventListener("click", () => {
  resetPresentationCamera();
});

function setCollisionDisplayMode(mode) {
  collisionDisplayMode = mode;
  robotRigs.forEach((rig) => rig.rootPose.traverse((object) => {
    if (object.isMesh) applyCollisionDisplay(object);
  }));
  document.querySelectorAll("[data-display-mode]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.displayMode === mode));
  });
  const button = document.querySelector("#toggle-collision-display");
  const label = mode === "hull" ? "碰撞凸包" : "完整外观";
  button.querySelector("span").textContent = label;
  button.setAttribute("aria-pressed", String(mode === "hull"));
  button.title = `切换为${mode === "hull" ? "完整外观" : "碰撞凸包"}`;
  document.querySelector("#collision-display").textContent = {
    appearance: "完整外观",
    mesh: "碰撞网格",
    hull: "碰撞凸包",
  }[mode];
}

document.querySelector("#toggle-head-shell").addEventListener("click", (event) => {
  hideHeadShell = !hideHeadShell;
  const button = event.currentTarget;
  const label = hideHeadShell ? "显示头壳" : "隐藏头壳";
  button.querySelector("span").textContent = label;
  button.setAttribute("aria-pressed", String(hideHeadShell));
  button.setAttribute("aria-label", label);
  button.title = `${label}（仅影响显示）`;
  setCollisionDisplayMode(collisionDisplayMode);
});

document.querySelector("#toggle-collision-display").addEventListener("click", () => {
  setCollisionDisplayMode(collisionDisplayMode === "hull" ? "appearance" : "hull");
});

document.querySelector("#collision-display-switch").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-display-mode]");
  if (!button || manifest?.mode !== "home-collisions") return;
  setCollisionDisplayMode(button.dataset.displayMode);
});

document.querySelector("#collision-profile-switch").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-collision-profile]");
  if (!button || manifest?.mode !== "home-collisions") return;
  activeCollisionProfile = button.dataset.collisionProfile;
  document.querySelectorAll("[data-collision-profile]").forEach((option) => {
    option.setAttribute("aria-pressed", String(option === button));
  });
  robotRigs.forEach(applyCollisionProfile);
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  if (isFrozenHome()) resetPresentationCamera();
});

const clock = new THREE.Clock();
const focusWorld = new THREE.Vector3();
const rootWorld = new THREE.Vector3();
const previousFocusWorld = new THREE.Vector3();
const followDelta = new THREE.Vector3();
const targetRootPosition = new THREE.Vector3();
const targetRootQuaternion = new THREE.Quaternion();
const grabRaycaster = new THREE.Raycaster();
const grabNdc = new THREE.Vector2();
const grabPlane = new THREE.Plane();
const grabHit = new THREE.Vector3();
const grabCameraDirection = new THREE.Vector3();
const grabTarget = new THREE.Vector3();
const GRAB_TARGET_LIMIT = 1.45;
const GRAB_TARGET_MIN_HEIGHT = .02;
const GRAB_TARGET_MAX_HEIGHT = .45;
const GRAB_UPDATE_INTERVAL_MS = 50;
let robotGrab = null;

function grabContext(element) {
  if (isComparisonView()) return comparisonView.panelContext(element);
  if (element !== canvas || !manifest?.robots?.length) return null;
  return {
    robotId: manifest.robots[0].id,
    element: canvas,
    camera,
    controls,
  };
}

function setGrabRay(event, context) {
  const bounds = context.element.getBoundingClientRect();
  grabNdc.set(
    ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
    -((event.clientY - bounds.top) / bounds.height) * 2 + 1,
  );
  grabRaycaster.setFromCamera(grabNdc, context.camera);
}

function sendGrab(active) {
  if (!robotGrab || !socket || socket.readyState !== WebSocket.OPEN) return;
  const payload = { type: robotGrab.ball ? "ball_move" : "grab", robot_id: robotGrab.robotId, active };
  if (active) {
    if (robotGrab.ball) {
      payload.position_xy_m = [robotGrab.target.x, -robotGrab.target.z];
    } else {
      payload.target_world_m = [robotGrab.target.x, -robotGrab.target.z, robotGrab.target.y];
    }
  }
  socket.send(JSON.stringify(payload));
  robotGrab.lastSentAt = performance.now();
}

function updateGrabTarget() {
  if (!robotGrab || !grabRaycaster.ray.intersectPlane(grabPlane, grabHit)) return;
  grabHit.sub(robotGrab.surfaceOffset);
  robotGrab.target.set(
    THREE.MathUtils.clamp(grabHit.x, -GRAB_TARGET_LIMIT, GRAB_TARGET_LIMIT),
    THREE.MathUtils.clamp(grabHit.y, GRAB_TARGET_MIN_HEIGHT, GRAB_TARGET_MAX_HEIGHT),
    THREE.MathUtils.clamp(grabHit.z, -GRAB_TARGET_LIMIT, GRAB_TARGET_LIMIT),
  );
}

function endRobotGrab() {
  if (!robotGrab) return;
  if (robotGrab.ball) sendGrab(true);
  sendGrab(false);
  robotGrab.controls.enabled = true;
  try {
    robotGrab.element.releasePointerCapture(robotGrab.pointerId);
  } catch {
    // Pointer capture can already be released by the browser.
  }
  robotGrab.element.style.cursor = "";
  robotGrab = null;
}

window.addEventListener("pointerdown", (event) => {
  if (event.pointerType !== "mouse" || event.button !== 0 || robotGrab || isFrozenHome() || isPoseMode()) return;
  const context = grabContext(event.target);
  if (!context || !modelReady || !socket || socket.readyState !== WebSocket.OPEN) return;
  const rig = robotRigs.get(context.robotId);
  if (!rig) return;
  setGrabRay(event, context);
  const ball = manifest?.velocity_only ? null : rig.bodyContents.get("ball");
  const hits = grabRaycaster.intersectObjects([rig.rootPose, ...(ball ? [ball] : [])], true);
  const hit = hits[0];
  if (!hit) return;
  const draggingBall = Boolean(ball && (hit.object === ball || ball.getObjectById(hit.object.id)));
  const centre = (draggingBall ? ball : rig.rootPose).getWorldPosition(new THREE.Vector3());
  if (draggingBall) {
    grabPlane.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 1, 0), centre);
  } else {
    context.camera.getWorldDirection(grabCameraDirection);
    grabPlane.setFromNormalAndCoplanarPoint(grabCameraDirection.negate(), hit.point);
  }
  const surfaceOffset = hit.point.clone().sub(centre);
  if (draggingBall) {
    if (!grabRaycaster.ray.intersectPlane(grabPlane, grabHit)) return;
    surfaceOffset.copy(grabHit).sub(centre);
  }
  robotGrab = {
    ...context,
    pointerId: event.pointerId,
    ball: draggingBall,
    target: grabTarget.copy(draggingBall ? centre : hit.point),
    surfaceOffset,
    lastSentAt: 0,
  };
  updateGrabTarget();
  context.controls.enabled = false;
  context.element.style.cursor = "grabbing";
  try {
    context.element.setPointerCapture(event.pointerId);
  } catch {
    // Pointer capture is unavailable on a few embedded browsers.
  }
  sendGrab(true);
  event.preventDefault();
  event.stopPropagation();
}, true);

window.addEventListener("pointermove", (event) => {
  if (robotGrab && event.pointerId === robotGrab.pointerId) {
    setGrabRay(event, robotGrab);
    updateGrabTarget();
    event.preventDefault();
    return;
  }
  if (event.pointerType !== "mouse" || event.buttons || robotGrab || isFrozenHome() || isPoseMode()) return;
  const context = grabContext(event.target);
  if (!context || !modelReady) return;
  const rig = robotRigs.get(context.robotId);
  if (!rig) return;
  setGrabRay(event, context);
  const ball = manifest?.velocity_only ? null : rig.bodyContents.get("ball");
  context.element.style.cursor = grabRaycaster.intersectObjects(
    [rig.rootPose, ...(ball ? [ball] : [])], true).length ? "grab" : "";
});

window.addEventListener("pointerup", endRobotGrab);
window.addEventListener("pointercancel", endRobotGrab);
window.addEventListener("blur", endRobotGrab);

function renderScene() {
  if (isComparisonView()) {
    comparisonView.render(scene, robotRigs, focusGround);
  } else {
    focusGround(controls.target);
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, canvas.clientWidth, canvas.clientHeight);
    renderer.clear(true, true, true);
    renderer.render(scene, camera);
  }
}

function updateFollowFocus() {
  focusWorld.set(0, 0, 0);
  let count = 0;
  robotRigs.forEach((rig) => {
    rig.rootPose.getWorldPosition(rootWorld);
    focusWorld.add(rootWorld);
    count += 1;
  });
  if (!count) return false;
  focusWorld.multiplyScalar(1 / count);
  return true;
}

// The One Euro filter reduces small display jitter while following faster
// movement more closely. These values affect browser presentation only.
const DISPLAY_MIN_CUTOFF_HZ = 0.25;
const DISPLAY_DERIVATIVE_CUTOFF_HZ = 1;
const DISPLAY_ANGLE_BETA = 3;
const DISPLAY_POSITION_BETA = 25;

function displayAlpha(cutoff, dt) {
  return 1 - Math.exp(-2 * Math.PI * cutoff * dt);
}

function displayScalarBlend(filter, address, target, dt, beta) {
  if (dt <= 0) return 0;
  const velocity = (target - filter.previous[address]) / dt;
  filter.previous[address] = target;
  const alpha = displayAlpha(DISPLAY_DERIVATIVE_CUTOFF_HZ, dt);
  filter.velocity[address] += alpha * (velocity - filter.velocity[address]);
  return displayAlpha(DISPLAY_MIN_CUTOFF_HZ + beta * Math.abs(filter.velocity[address]), dt);
}

function displayRotationBlend(filter, target, dt) {
  if (dt <= 0) return 0;
  const velocity = filter.previousRotation.angleTo(target) / dt;
  filter.previousRotation.copy(target);
  const alpha = displayAlpha(DISPLAY_DERIVATIVE_CUTOFF_HZ, dt);
  filter.angularSpeed += alpha * (velocity - filter.angularSpeed);
  return displayAlpha(DISPLAY_MIN_CUTOFF_HZ + DISPLAY_ANGLE_BETA * filter.angularSpeed, dt);
}

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  if (robotGrab && performance.now() - robotGrab.lastSentAt >= GRAB_UPDATE_INTERVAL_MS) {
    sendGrab(true);
  }
  const blend = isJointLimitMode() ? 1 : 1 - Math.exp(-32 * dt);
  if (modelReady) {
    robotRigs.forEach((rig) => {
      if (rig.external) return;
      const stabilize = stabilizeDisplay.checked && !isFrozenHome();
      if (stabilize && !rig.displayFilter) {
        const address = rig.rootQposAddress;
        rig.displayFilter = {
          previous: rig.qposTarget.slice(),
          velocity: new Float64Array(rig.qposTarget.length),
          previousRotation: new THREE.Quaternion(
            rig.qposTarget[address + 4], rig.qposTarget[address + 5],
            rig.qposTarget[address + 6], rig.qposTarget[address + 3],
          ),
          angularSpeed: 0,
        };
      } else if (!stabilize) {
        rig.displayFilter = null;
      }
      rig.freeNodes.forEach(({ object, qposAddress: address }) => {
        targetRootPosition.set(rig.qposTarget[address], rig.qposTarget[address + 1],
                               rig.qposTarget[address + 2]);
        const filterRoot = stabilize && address === rig.rootQposAddress;
        if (filterRoot) {
          ["x", "y", "z"].forEach((axis, index) => {
            object.position[axis] += (targetRootPosition[axis] - object.position[axis])
              * displayScalarBlend(rig.displayFilter, address + index, targetRootPosition[axis],
                                   dt, DISPLAY_POSITION_BETA);
          });
        } else {
          object.position.lerp(targetRootPosition, blend);
        }
        targetRootQuaternion.set(
          rig.qposTarget[address + 4], rig.qposTarget[address + 5],
          rig.qposTarget[address + 6], rig.qposTarget[address + 3],
        );
        object.quaternion.slerp(targetRootQuaternion, filterRoot
          ? displayRotationBlend(rig.displayFilter, targetRootQuaternion, dt) : blend);
        rig.qposCurrent[address] = object.position.x;
        rig.qposCurrent[address + 1] = object.position.y;
        rig.qposCurrent[address + 2] = object.position.z;
        rig.qposCurrent[address + 3] = object.quaternion.w;
        rig.qposCurrent[address + 4] = object.quaternion.x;
        rig.qposCurrent[address + 5] = object.quaternion.y;
        rig.qposCurrent[address + 6] = object.quaternion.z;
      });
      rig.jointNodes.forEach(({ qposAddresses }) => {
        qposAddresses.forEach((address) => {
          rig.qposCurrent[address] += (
            rig.qposTarget[address] - rig.qposCurrent[address]
          ) * (stabilize ? displayScalarBlend(rig.displayFilter, address, rig.qposTarget[address],
                                               dt, DISPLAY_ANGLE_BETA) : blend);
        });
      });
      applyQpos(rig, rig.qposCurrent);
      const state = pendingStates.get(rig.id);
      if (isJointLimitMode()) {
        const joint = state?.status.joint_limit;
        rig.forceGroup.visible = Boolean(joint);
        if (joint) {
          rig.forcePoint.visible = false;
          rig.forceArrow.position.fromArray(joint.anchor_world);
          rig.forceArrow.setDirection(forceDirection.fromArray(joint.axis_world).normalize());
          rig.forceArrow.setColor(0x35bf75);
          rig.forceArrow.setLength(.055, .01, .006);
        }
        return;
      }
      const force = state?.status.force;
      const active = Boolean(force?.active && performance.now() - state.receivedAt < 1000);
      rig.forceGroup.visible = !isFrozenHome() && showForceArrow && (active || forcePreview !== null);
      if (rig.forceGroup.visible) {
        if (active) {
          forceDirection.fromArray(force.force_world_n).normalize();
          forcePoint.fromArray(force.point_world_m);
        } else {
          const { x, y, z, w } = rig.rootPose.quaternion;
          const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
          const angle = yaw + forcePreview.direction_deg * Math.PI / 180;
          forceDirection.set(Math.cos(angle), Math.sin(angle), 0);
          forcePoint.copy(rig.rootPose.position);
          forcePoint.z = forcePreview.height_m;
        }
        const length = Math.min(.4, .07 + .012 * (active ? force.force_n : forcePreview.force_n));
        rig.forcePoint.position.copy(forcePoint);
        rig.forceArrow.position.copy(forcePoint).addScaledVector(forceDirection, -length);
        rig.forceArrow.setDirection(forceDirection);
        rig.forceArrow.setLength(length, Math.min(.04, length * .25), .022);
        rig.forceGroup.traverse((object) => {
          if (object.material) object.material.opacity = active ? 1 : .75;
        });
      }
    });
    coordinateRoot.updateMatrixWorld(true);
    if (!isComparisonView() && !isFrozenHome() && updateFollowFocus()) {
      if (!followInitialized) {
        followInitialized = true;
        previousFocusWorld.copy(focusWorld);
        followDelta.set(focusWorld.x, 0, focusWorld.z);
        controls.target.add(followDelta);
        camera.position.add(followDelta);
      } else {
        followDelta.copy(focusWorld).sub(previousFocusWorld);
        followDelta.y = 0;
        controls.target.add(followDelta);
        camera.position.add(followDelta);
        previousFocusWorld.copy(focusWorld);
      }
    }
  }
  if (!isComparisonView()) controls.update();
  renderScene();
}

if (window.lucide) window.lucide.createIcons();
connect();
animate();
