import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export function validateConsoleConfig(config) {
  if (config.schema_version !== 2 || config.units !== 'm' ||
      config.quaternion_order !== 'wxyz' || config.quaternion_direction !== 'body_to_world' ||
      config.quaternion_frame !== 'body_forward_left_up' ||
      JSON.stringify(config.gltf_position_from_body) !== JSON.stringify(['x', 'z', '-y']) ||
      !/^[A-Za-z0-9_-]+\.glb$/.test(config.model) || !config.root_node ||
      !Number.isFinite(config.home_trunk_height_m) || !Array.isArray(config.joints) || !config.joints.length) {
    throw new Error('远端模型坐标或配置不受支持');
  }
  const names = new Set();
  for (const joint of config.joints) {
    if (names.has(joint.name) || !joint.name || !joint.node ||
        !Array.isArray(joint.axis) || joint.axis.length !== 3 || !joint.axis.every(Number.isFinite) ||
        Math.abs(Math.hypot(...joint.axis) - 1) > 1e-5 || !Number.isFinite(joint.home_radians)) {
      throw new Error('远端模型关节配置无效');
    }
    names.add(joint.name);
  }
  return config;
}

export function updateConsolePose(state, trunk, joints) {
  if (!state?.online || !Number.isFinite(state.age_ms) || state.age_ms < 0 || state.age_ms >= 500) {
    throw new Error('实机数据已过期或采集离线，保留最后姿态');
  }
  const q = state.imu?.quaternion_wxyz;
  if (!state.imu?.valid || !Array.isArray(q) || q.length !== 4 || !q.every(Number.isFinite) ||
      Math.abs(Math.hypot(...q) - 1) > .05 || !Array.isArray(state.servos)) {
    throw new Error('实机姿态数据无效，保留最后姿态');
  }
  const servos = new Map(state.servos.map(servo => [servo.name, servo]));
  const updates = [];
  for (const [name, joint] of joints) {
    const servo = servos.get(name);
    if (!servo?.valid || servo.online === false || !Number.isFinite(servo.radians)) {
      throw new Error(`舵机 ${name} 数据缺失或无效，保留最后姿态`);
    }
    updates.push([joint, servo.radians]);
  }
  const [w, x, y, z] = q;
  trunk.quaternion.set(x, y, z, w).normalize();
  for (const [joint, radians] of updates) joint.node.quaternion.setFromAxisAngle(joint.axis, radians);
}

export class ExternalConsole {
  constructor({scene, onModel, onRemove, onStatus}) {
    Object.assign(this, {scene, onModel, onRemove, onStatus});
    this.generation = 0;
  }

  async request(base, resource, signal, name) {
    const params = new URLSearchParams({base, resource});
    if (name) params.set('name', name);
    const response = await fetch(`/console-read?${params}`, {
      signal: AbortSignal.any([signal, AbortSignal.timeout(resource === 'model' ? 60000 : 8000)]), cache: 'no-store',
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.error || `控制台读取失败 HTTP ${response.status}`);
    }
    return response;
  }

  disconnect() {
    this.generation++;
    this.abort?.abort();
    clearTimeout(this.timer);
    if (this.rig) {
      this.scene.remove(this.rig.rootPose);
      this.rig.rootPose.traverse(object => {
        if (!object.isMesh) return;
        object.geometry.dispose();
        for (const material of Array.isArray(object.material) ? object.material : [object.material]) material.dispose();
      });
      this.scene.remove(this.rig.forceGroup);
      this.rig = null;
      this.onRemove();
    }
    this.onStatus('未连接实机');
  }

  async connect(address) {
    this.disconnect();
    const generation = this.generation;
    const url = new URL(address);
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password ||
        url.pathname !== '/' || url.search || url.hash) throw new Error('请输入控制台根地址，例如 http://192.168.34.152:8090/');
    this.abort = new AbortController();
    const signal = this.abort.signal;
    this.onStatus('正在连接实机…');
    const config = validateConsoleConfig(await (await this.request(url.href, 'config', signal)).json());
    if (generation !== this.generation) return;
    this.onStatus('正在下载实机3D模型…（最多等待60秒）');
    const response = await this.request(url.href, 'model', signal, config.model);
    const contents = await response.arrayBuffer();
    if (generation !== this.generation) return;
    this.onStatus('正在解析实机3D模型…');
    const gltf = await new GLTFLoader().parseAsync(contents, '');
    if (generation !== this.generation) return;
    const trunk = gltf.scene.getObjectByName(config.root_node);
    if (!trunk) throw new Error('远端模型缺少机身节点');
    const joints = new Map();
    for (const joint of config.joints) {
      const node = gltf.scene.getObjectByName(joint.node);
      if (!node) throw new Error(`远端模型缺少关节 ${joint.name}`);
      const axis = new THREE.Vector3(...joint.axis);
      node.quaternion.setFromAxisAngle(axis, joint.home_radians);
      joints.set(joint.name, {node, axis});
    }
    gltf.scene.position.y = config.home_trunk_height_m;
    const forceGroup = new THREE.Group();
    forceGroup.visible = false;
    this.rig = {id: 'live-console', label: '实机实时姿态（只读）', external: true,
      rootPose: gltf.scene, forceGroup};
    this.scene.add(gltf.scene, forceGroup);
    this.onModel(this.rig);
    const poll = async () => {
      if (generation !== this.generation) return;
      const started = performance.now();
      try {
        const state = await (await this.request(url.href, 'state', signal)).json();
        if (generation !== this.generation) return;
        state.age_ms += performance.now() - started;
        updateConsolePose(state, trunk, joints);
        this.onStatus('实机实时 · 只读 · 高度为显示值');
      } catch (error) {
        if (generation !== this.generation) return;
        this.onStatus(`实机未更新：${error.message}`);
      }
      if (generation === this.generation) this.timer = setTimeout(poll, 100);
    };
    await poll();
  }
}
