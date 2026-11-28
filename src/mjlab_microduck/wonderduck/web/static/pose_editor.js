// The controls edit encoder targets; physics remains owned by the simulation.
const JOINT_LABELS = {
  left_hip_yaw: "左髋偏航", left_hip_roll: "左髋侧摆", left_hip_pitch: "左髋俯仰",
  left_knee: "左膝", left_ankle: "左踝", right_hip_yaw: "右髋偏航",
  right_hip_roll: "右髋侧摆", right_hip_pitch: "右髋俯仰", right_knee: "右膝",
  right_ankle: "右踝", neck_pitch: "颈部俯仰", head_pitch: "头部俯仰",
  head_yaw: "头部偏航", head_roll: "头部侧摆",
};

export class PoseEditor {
  constructor(send) {
    this.send = send;
    this.active = false;
    this.rows = new Map();
    this.pending = new Map();
    this.unsent = new Map();
    this.timer = null;
    this.libraryKey = null;
    this.panel = document.querySelector("#joint-editor");
    this.select = document.querySelector("#saved-pose");
    this.message = document.querySelector("#pose-message");
    document.querySelector("#save-pose-form").addEventListener("submit", (event) => {
      event.preventDefault();
      const name = document.querySelector("#pose-name").value.trim();
      if (!name) return;
      this.flush();
      this.send({ type: "save_pose", name });
    });
    document.querySelector("#run-pose-form").addEventListener("submit", (event) => {
      event.preventDefault();
      if (!this.select.value) return;
      this.clearPending();
      this.send({ type: "run_pose", name: this.select.value });
    });
  }

  configure(active) {
    if (active && !this.active && window.matchMedia("(max-width: 700px)").matches) {
      this.panel.open = false;
    }
    this.active = active;
    this.panel.hidden = !active;
    document.querySelector("#pose-reset-control").hidden = !active;
  }

  clearPending() {
    clearTimeout(this.timer);
    this.timer = null;
    this.unsent.clear();
    this.pending.clear();
  }

  disconnected() {
    this.clearPending();
    this.rows.forEach(({ slider, input }) => {
      slider.disabled = true;
      input.disabled = true;
    });
  }

  flush() {
    clearTimeout(this.timer);
    this.timer = null;
    this.unsent.forEach((count, servo_id) => this.send({ type: "joint_target", servo_id, count }));
    this.unsent.clear();
  }

  edit(joint, value) {
    const row = this.rows.get(joint.id);
    row.slider.value = String(value);
    row.input.value = String(value);
    this.pending.set(joint.id, { value, since: performance.now() });
    this.unsent.set(joint.id, value);
    // Coalesce drag events at 50 Hz and always flush the final value.
    if (this.timer === null) this.timer = setTimeout(() => this.flush(), 20);
  }

  createRow(joint) {
    const row = document.createElement("label");
    row.className = "joint-row";
    const title = document.createElement("span");
    title.textContent = `ID ${joint.id} · ${JOINT_LABELS[joint.name]}`;
    title.title = `${joint.name} · ${joint.min}–${joint.max}`;
    const slider = document.createElement("input");
    const input = document.createElement("input");
    slider.type = "range";
    input.type = "number";
    slider.setAttribute("aria-label", `ID ${joint.id} 目标滑杆`);
    input.setAttribute("aria-label", `ID ${joint.id} 目标输入`);
    [slider, input].forEach((control) => {
      control.min = String(joint.min);
      control.max = String(joint.max);
      control.step = "1";
      control.value = String(joint.target);
    });
    input.required = true;
    const applyInput = () => {
      if (!input.reportValidity()) return;
      this.edit(joint, input.valueAsNumber);
      this.flush();
    };
    slider.addEventListener("input", () => this.edit(joint, slider.valueAsNumber));
    slider.addEventListener("change", () => this.flush());
    input.addEventListener("change", applyInput);
    input.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      applyInput();
    });
    const feedback = document.createElement("small");
    feedback.title = "仿真当前反馈编码器值";
    row.append(title, slider, input, feedback);
    document.querySelector("#joint-controls").append(row);
    this.rows.set(joint.id, { slider, input, feedback });
  }

  update(status) {
    if (!this.active || !Array.isArray(status.joints)) return;
    if (this.resetCount !== status.reset_count) {
      this.clearPending();
      this.resetCount = status.reset_count;
    }
    status.joints.forEach((joint) => {
      if (!this.rows.has(joint.id)) this.createRow(joint);
      const { slider, input, feedback } = this.rows.get(joint.id);
      slider.disabled = input.disabled = false;
      const pending = this.pending.get(joint.id);
      if (pending?.value === joint.target || performance.now() - pending?.since > 1500) {
        this.pending.delete(joint.id);
      }
      if (!this.pending.has(joint.id)) {
        slider.value = String(joint.target);
        if (document.activeElement !== input) input.value = String(joint.target);
      }
      feedback.textContent = `反馈 ${joint.measured}`;
    });
    const names = status.saved_poses;
    const key = JSON.stringify(names);
    if (key !== this.libraryKey) {
      const selected = this.select.value;
      const previousNames = JSON.parse(this.libraryKey || "[]");
      const added = names.filter((name) => !previousNames.includes(name));
      this.select.replaceChildren();
      (names.length ? names : [""]).forEach((name) => {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name || "暂无保存姿态";
        this.select.append(option);
      });
      this.select.value = added.at(-1) || (names.includes(selected) ? selected : names.at(-1) || "");
      this.select.disabled = !names.length;
      document.querySelector("#run-pose").disabled = !names.length;
      this.libraryKey = key;
    }
    this.showMessage(status.pose_message, status.pose_error);
  }

  showMessage(message, error = false) {
    this.message.textContent = message;
    this.message.dataset.error = String(error);
  }
}
