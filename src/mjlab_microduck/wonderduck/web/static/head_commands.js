const JOINT_TARGET_HELP = "滑杆为关节目标；整体俯仰由颈部、头部两轴共同决定。";

export class HeadCommandPanel {
  constructor(send) {
    this.send = send;
    this.panel = document.querySelector("#head-command-panel");
    this.container = document.querySelector("#head-command-controls");
    this.message = document.querySelector("#head-command-message");
    this.homeButton = document.querySelector("#head-command-home");
    this.axes = null;
    this.rows = [];
    this.pending = null;
    this.warning = "";
    this.homeButton.addEventListener("click", () => {
      this.values = this.axes.map((axis) => axis.home_deg);
      this.renderTargets();
      this.transmit();
    });
  }

  configure(axes) {
    this.axes = axes;
    this.panel.hidden = !axes;
    this.pending = null;
    this.warning = "";
    this.container.replaceChildren();
    this.rows = [];
    if (!axes) return;
    this.values = axes.map((axis) => axis.home_deg);
    axes.forEach((axis, index) => {
      const label = document.createElement("label");
      label.className = "joint-row head-command-row";
      const title = document.createElement("span");
      title.textContent = `ID ${axis.id} · ${axis.label}`;
      const slider = document.createElement("input");
      const input = document.createElement("input");
      slider.type = "range";
      input.type = "number";
      [slider, input].forEach((element) => {
        element.min = axis.min_deg;
        element.max = axis.max_deg;
        element.step = element === input ? "any" : "0.1";
        element.disabled = true;
        element.setAttribute("aria-label", `${axis.label}目标角度`);
        element.addEventListener("input", () => {
          const value = element.valueAsNumber;
          if (!Number.isFinite(value) || value < axis.min_deg || value > axis.max_deg) {
            this.showMessage(`${axis.label}须为 ${axis.min_deg}°～${axis.max_deg}° 内的有限角度`);
            return;
          }
          this.values[index] = value;
          slider.value = String(value);
          input.value = String(value);
          this.transmit();
        });
      });
      input.addEventListener("blur", () => this.renderTargets());
      const actual = document.createElement("output");
      actual.className = "head-command-actual";
      actual.textContent = "实际 --°";
      label.append(title, slider, input, actual);
      this.container.append(label);
      this.rows.push({ slider, input, actual });
    });
    this.renderTargets();
    this.homeButton.disabled = true;
    this.renderMessage();
  }

  renderTargets() {
    this.rows.forEach((row, index) => {
      row.slider.value = String(this.values[index]);
      row.input.value = this.values[index].toFixed(2);
    });
  }

  transmit() {
    this.pending = [...this.values];
    this.renderMessage("头部目标已发送");
    this.send({ type: "head_pose", angles_deg: [...this.values] });
  }

  update(state) {
    if (!this.axes || !state) return;
    const available = state.enabled === true;
    this.homeButton.disabled = !available;
    this.rows.forEach((row, index) => {
      row.slider.disabled = !available;
      row.input.disabled = !available;
      row.actual.textContent = `实际 ${Number(state.actual_deg[index]).toFixed(2)}°`;
    });
    if (state.message || !available) this.pending = null;
    if (this.pending && state.targets_deg.every((value, index) => Math.abs(value - this.pending[index]) < 0.001)) {
      this.pending = null;
    }
    if (!this.pending) {
      this.warning = state.warning || "";
      this.values = [...state.targets_deg];
      this.rows.forEach((row, index) => {
        if (document.activeElement !== row.input && document.activeElement !== row.slider) {
          row.slider.value = String(this.values[index]);
          row.input.value = this.values[index].toFixed(2);
        }
      });
    }
    if (state.message) this.renderMessage(state.message);
    else if (!available) this.renderMessage("当前动作不接受头部指令");
    else this.renderMessage(this.pending ? "头部目标已发送" : "");
  }

  clearPending() {
    this.pending = null;
    this.warning = "";
    this.renderMessage();
  }

  renderMessage(message = "") {
    this.message.textContent = [message, this.warning, JOINT_TARGET_HELP].filter(Boolean).join(" ");
  }

  showMessage(message) {
    this.pending = null;
    this.renderMessage(message);
  }

  disconnected() {
    this.pending = null;
    this.rows.forEach(({ slider, input }) => { slider.disabled = input.disabled = true; });
    this.homeButton.disabled = true;
    this.renderMessage("未连接");
  }
}
