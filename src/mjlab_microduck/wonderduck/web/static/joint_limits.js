// Joint-limit controls share the inference viewer's full coloured robot rigs.
export class JointLimitEditor {
  constructor(send) {
    this.send = send;
    this.active = false;
    this.pending = null;
    this.requested = null;
    this.timer = null;
    this.joints = [];
  }

  configure(active) {
    this.active = active;
    if (!active) return;
    const panel = document.querySelector("#joint-editor");
    panel.hidden = false;
    panel.open = true;
    if (this.element) return;
    const stylesheet = document.createElement("link");
    stylesheet.rel = "stylesheet";
    stylesheet.href = "/joint_limits.css";
    document.head.append(stylesheet);
    panel.querySelector("summary").textContent = "关节限位确认 · A / B";
    ["#joint-controls", "#save-pose-form", "#pose-message"].forEach((id) => {
      document.querySelector(id).hidden = true;
    });
    this.element = document.createElement("div");
    this.element.className = "limit-controls";
    this.element.innerHTML = `
      <label>关节<select id="limit-joint" aria-label="选择关节"></select></label>
      <label>共同目标（度）<input id="limit-angle" type="number" step="any" required></label>
      <input id="limit-slider" type="range" step="0.001" aria-label="关节角度滑杆">
      <output id="limit-target"></output><small id="limit-axis"></small>
      <table><thead><tr><th>来源</th><th>范围（°）</th><th>预览（°）</th><th>编码器</th></tr></thead>
        <tbody><tr id="limit-A"><th>A 公共</th><td></td><td></td><td></td></tr>
          <tr id="limit-B"><th>B 历史Stand</th><td></td><td></td><td></td></tr></tbody></table>
      <div class="limit-buttons" id="limit-endpoints"></div>
      <div class="limit-buttons" id="limit-resets"></div>
      <div class="limit-buttons" id="limit-confirm"></div>
      <output id="limit-message" role="status"></output>
      <small>原有完整分色外观。绿色箭头为关节正轴。拖动旋转、滚轮缩放。
      静态姿态可能相互穿插，实物止挡需核对。</small>`;
    panel.querySelector(".joint-editor-body").append(this.element);
    this.select = this.element.querySelector("#limit-joint");
    this.angle = this.element.querySelector("#limit-angle");
    this.slider = this.element.querySelector("#limit-slider");
    this.message = this.element.querySelector("#limit-message");
    this.select.addEventListener("change", () => {
      this.flush();
      this.requested = null;
      this.showJoint();
      this.command("select");
    });
    this.slider.addEventListener("input", () => {
      this.angle.value = this.slider.value;
      this.edit(this.slider.valueAsNumber);
    });
    this.slider.addEventListener("change", () => this.flush());
    const setNumber = () => {
      if (!this.angle.reportValidity()) return;
      this.slider.value = this.angle.value;
      this.edit(this.angle.valueAsNumber);
      this.flush();
    };
    this.angle.addEventListener("change", setNumber);
    this.angle.addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); setNumber(); }
    });
    const button = (parent, title, callback) => {
      const element = document.createElement("button");
      element.type = "button";
      element.textContent = title;
      element.addEventListener("click", () => { this.flush(); this.requested = null; callback(); });
      this.element.querySelector(parent).append(element);
    };
    for (const side of ["A", "B"]) {
      for (const [endpoint, title] of [["min", "下限"], ["max", "上限"]]) {
        button("#limit-endpoints", `${side}${title}`, () => this.command("endpoint", { side, endpoint }));
      }
      button("#limit-confirm", `本关节选${side}`, () => this.command("confirm", { side }));
    }
    for (const [action, title] of [["home", "HOME"], ["zero", "零位"]]) {
      button("#limit-resets", `本关节${title}`, () => this.command(action));
      button("#limit-resets", `全部${title}`, () => this.command(action, { joint: "all" }));
    }
    button("#limit-confirm", "保存确认", () => this.send({ type: "joint_limit", action: "save" }));
  }

  command(action, fields = {}) {
    this.send({ type: "joint_limit", action, joint: this.select.value, ...fields });
  }

  edit(degrees) {
    this.requested = { joint: this.select.value, degrees, since: performance.now() };
    this.pending = { type: "joint_limit", action: "set", joint: this.select.value, degrees };
    if (this.timer === null) this.timer = setTimeout(() => this.flush(), 20);
  }

  flush() {
    clearTimeout(this.timer);
    this.timer = null;
    if (this.pending) this.send(this.pending);
    this.pending = null;
  }

  disconnected() {
    clearTimeout(this.timer);
    this.timer = this.pending = this.requested = null;
    this.element?.querySelectorAll("input, select, button").forEach((input) => { input.disabled = true; });
  }

  showMessage(message, error = false) {
    if (!this.message) return;
    this.message.textContent = message;
    this.message.dataset.error = String(error);
  }

  showJoint() {
    const joint = this.joints.find((entry) => entry.name === this.select.value);
    if (!joint) return;
    [this.angle, this.slider].forEach((input) => {
      [input.min, input.max] = joint.union_deg.map((value) => Number(value).toFixed(6));
      if (!this.requested && document.activeElement !== input) input.value = joint.target_deg;
    });
    const signed = (value) => `${value >= 0 ? "+" : ""}${Number(value).toFixed(6)}`;
    this.element.querySelector("#limit-target").textContent = `目标 ${signed(joint.target_deg)}° · ${signed(joint.target_rad)} rad · 编码器 ${joint.target_encoder_count}`;
    this.element.querySelector("#limit-axis").textContent = `ID ${joint.servo_id} · ${joint.name} · 局部轴 (${joint.axis.join(", ")})`;
    for (const side of ["A", "B"]) {
      const row = joint[side];
      const values = [`${signed(row.range_deg[0])} ～ ${signed(row.range_deg[1])}`,
        `${signed(row.preview_deg)}${row.limited ? " ⏹" : ""}`, row.encoder_count];
      this.element.querySelectorAll(`#limit-${side} td`).forEach((cell, index) => { cell.textContent = values[index]; });
    }
  }

  update(status) {
    if (!this.active || !status.limit_editor) return;
    const state = status.limit_editor;
    this.joints = state.joints;
    if (!this.select.options.length) {
      for (const joint of this.joints) {
        const option = new Option(`${joint.label} · ${joint.name} · ID${joint.servo_id}`, joint.name);
        this.select.add(option);
      }
      this.select.value = state.selected;
    }
    const requested = this.requested;
    if (requested) {
      const row = this.joints.find((joint) => joint.name === requested.joint);
      if (Math.abs(row.target_deg - requested.degrees) < 0.000001 || performance.now() - requested.since > 1500) {
        this.requested = null;
      }
    }
    this.element.querySelectorAll("input, select, button").forEach((input) => { input.disabled = false; });
    this.showJoint();
    const confirmed = Object.entries(state.confirmations).map(([name, side]) => `${name}=${side}`).join("，");
    this.showMessage(`${state.message}${confirmed ? `\n已记录：${confirmed}` : ""}`, state.error);
  }
}
