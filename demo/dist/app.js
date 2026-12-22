"use strict";

const data = window.FER2013_DATA;
const names = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "中性"];
const modeNames = {equal: "等权模型", weighted: "类别加权模型"};
const element = id => document.getElementById(id);
const percent = value => `${(value * 100).toFixed(1)}%`;
const whole = value => value.toLocaleString("zh-CN");

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function option(value, text) {
  const result = node("option", text);
  result.value = value;
  return result;
}

function scoreRows(scores) {
  return scores.map((score, index) => ({score, index})).sort((a, b) => b.score - a.score)
    .map(({score, index}) => {
      const row = node("div", undefined, "score-row");
      row.append(node("span", names[index]), node("strong", percent(score)));
      return row;
    });
}

function buildPage() {
  const model = element("model");
  const trueFilter = element("true-label");
  const predFilter = element("pred-label");
  const errorsOnly = element("errors-only");
  const more = element("more");
  let visible = 12;
  let active = data.selected;
  let uploadToken = 0;
  let imageUrl = null;

  model.replaceChildren(...Object.keys(data.models).map(mode => option(
    mode, modeNames[mode] + (mode === data.selected ? "（验证集选定）" : "")
  )));
  model.value = active;
  for (const select of [trueFilter, predFilter]) {
    select.replaceChildren(option("", "全部"), ...names.map((label, index) => option(String(index), label)));
  }

  function renderComparison() {
    const rows = [node("tr")];
    ["模型", "准确率", "Macro-F1"].forEach(text => rows[0].append(node("th", text)));
    for (const [mode, report] of Object.entries(data.models)) {
      const row = node("tr");
      row.append(node("th", modeNames[mode]), node("td", percent(report.accuracy)),
                 node("td", report.macro_f1.toFixed(3)));
      rows.push(row);
    }
    element("comparison").replaceChildren(...rows);
  }

  function renderBenchmark() {
    const summary = data.benchmark.worker_medians;
    const max = Math.max(summary["1"].seconds, summary["2"].seconds);
    const blocks = ["1", "2"].map(count => {
      const row = node("div", undefined, "timing");
      const track = node("div", undefined, "track");
      const bar = node("div", undefined, "fill");
      bar.style.width = `${summary[count].seconds / max * 100}%`;
      track.append(bar);
      row.append(node("span", `${count} Worker`), track,
                 node("strong", `${summary[count].seconds.toFixed(2)} 秒`));
      return row;
    });
    element("performance").replaceChildren(...blocks,
      node("p", `加速比 ${data.benchmark.speedup.toFixed(2)}×`, "caption"));
  }

  function renderMatrix() {
    const matrix = data.models[active].confusion_matrix;
    const head = node("tr");
    head.append(node("th", "真实"));
    names.forEach(name => head.append(node("th", name)));
    const rows = matrix.map((values, actual) => {
      const row = node("tr");
      const total = values.reduce((sum, count) => sum + count, 0);
      row.append(node("th", names[actual]));
      values.forEach((count, predicted) => {
        const cell = node("td");
        const control = node("button", whole(count));
        const selected = trueFilter.value === String(actual) && predFilter.value === String(predicted);
        control.type = "button";
        control.setAttribute("aria-label", `真实${names[actual]}，预测${names[predicted]}，${count} 张`);
        control.setAttribute("aria-pressed", String(selected));
        control.style.backgroundColor = `rgba(7, 114, 111, ${.06 + .63 * count / Math.max(total, 1)})`;
        if (count / Math.max(total, 1) > .62) control.style.color = "#071e23";
        control.addEventListener("click", () => {
          trueFilter.value = selected ? "" : String(actual);
          predFilter.value = selected ? "" : String(predicted);
          errorsOnly.checked = false;
          visible = 12;
          renderSamples();
          if (!selected && count) element("inspect").scrollIntoView({block: "start"});
        });
        cell.append(control);
        row.append(cell);
      });
      return row;
    });
    element("matrix").replaceChildren(head, ...rows);
  }

  function renderSamples() {
    renderMatrix();
    const matches = data.samples[active].filter(row =>
      (trueFilter.value === "" || String(row.true) === trueFilter.value)
      && (predFilter.value === "" || String(row.predicted) === predFilter.value)
      && (!errorsOnly.checked || row.true !== row.predicted));
    const cards = matches.slice(0, visible).map(sample => {
      const button = node("button", undefined, "sample");
      button.type = "button";
      const image = node("img");
      image.src = data.images[sample.id];
      image.alt = `真实类别为${names[sample.true]}的测试图`;
      button.append(image, node("span", `真实 ${names[sample.true]}`),
                    node("span", `预测 ${names[sample.predicted]}`,
                         sample.true === sample.predicted ? "" : "incorrect"));
      button.addEventListener("click", () => {
        element("detail-image").src = image.src;
        element("detail-title").textContent = `${names[sample.true]} → ${names[sample.predicted]}`;
        element("detail-id").textContent = sample.id;
        element("detail-scores").replaceChildren(...scoreRows(sample.scores));
        element("detail").showModal();
      });
      return button;
    });
    element("samples").replaceChildren(...cards);
    more.hidden = matches.length <= visible;
    element("sample-count").textContent = matches.length
      ? `每种真实与预测类别组合最多展示 3 张。当前符合条件 ${matches.length} 张。`
      : "当前筛选没有可展示的样本。";
  }

  function renderModel() {
    active = model.value;
    visible = 12;
    const report = data.models[active];
    element("row-count").textContent = whole(report.rows);
    element("accuracy").textContent = percent(report.accuracy);
    element("macro-f1").textContent = report.macro_f1.toFixed(3);
    element("epoch").textContent = String(report.best_epoch);
    uploadToken += 1;
    element("upload").value = "";
    element("upload-result").hidden = true;
    element("upload-status").textContent = "";
    renderSamples();
  }

  model.addEventListener("change", renderModel);
  for (const input of [trueFilter, predFilter, errorsOnly]) {
    input.addEventListener("change", () => { visible = 12; renderSamples(); });
  }
  more.addEventListener("click", () => { visible += 12; renderSamples(); });

  const file = element("upload");
  if (location.protocol === "file:") {
    file.disabled = true;
    element("upload-status").textContent = "启动项目的本地服务后即可上传图片。";
  }
  file.addEventListener("change", async () => {
    const chosen = file.files[0];
    const token = ++uploadToken;
    const status = element("upload-status");
    element("upload-result").hidden = true;
    if (!chosen) return;
    if (chosen.size > 2 * 1024 * 1024) {
      status.textContent = "请上传 2 MB 以内的 JPEG 或 PNG 图片。";
      return;
    }
    status.textContent = "正在识别…";
    try {
      const response = await fetch(`/predict?model=${encodeURIComponent(active)}`,
        {method: "POST", body: chosen});
      const result = await response.json();
      if (token !== uploadToken) return;
      if (!response.ok) throw new Error(result.error || "识别失败。");
      if (imageUrl) URL.revokeObjectURL(imageUrl);
      imageUrl = URL.createObjectURL(chosen);
      element("upload-preview").src = imageUrl;
      element("upload-label").textContent = `预测 ${names[result.predicted]}`;
      element("upload-scores").replaceChildren(...scoreRows(result.scores));
      element("upload-result").hidden = false;
      status.textContent = "识别完成。";
    } catch (error) {
      if (token === uploadToken) status.textContent = error.message;
    }
  });

  renderComparison();
  renderBenchmark();
  renderModel();
  if (file.disabled) element("upload-status").textContent = "启动项目的本地服务后即可上传图片。";
}

if (data) {
  buildPage();
} else {
  const status = element("load-status");
  status.hidden = false;
  status.textContent = "演示数据尚未生成。请按项目说明运行模型评估。";
}
