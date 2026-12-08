"use strict";
const $ = id => document.getElementById(id);
const study = window.STAGED;
const byId = Object.fromEntries(study.rows.map(row => [row.id, row]));
const copy = {
  story: ["Can turbine sensors help monitor NOₓ?", "现有传感器能辅助监测 NOₓ 吗？"],
  motivation: ["An operator sees a spike in NOₓ. Do the same-hour turbine readings suggest a similar rise?", "排放仪显示 NOₓ 突然升高，同一小时的机组读数也支持这个变化吗？"],
  dataset: ["UCI provides 36,733 hourly records from one plant in northwestern Türkiye (2011–2015). Nine ambient and operating inputs estimate measured NOₓ. CO is excluded from the inputs.", "UCI 数据来自土耳其西北部一座电厂，包含 2011–2015 年的 36,733 条小时记录。九项环境与机组输入用来估计实测 NOₓ；原始 CO 列不参与预测。"],
  flow: ["Air intake → compression → combustion and turbine → exhaust monitoring", "进气 → 压缩 → 燃烧与涡轮 → 排气监测"],
  air: ["Air intake", "环境与进气"], compressor: ["Compressor", "压气机"],
  turbine: ["Combustion and turbine", "燃烧与涡轮"], exhaust: ["Exhaust measurement", "排气实测"],
  use: ["For each hour, compare the estimate with the exhaust monitor. If a gap persists, check sensor calibration and recent changes in operating conditions.", "逐小时比较估计值与排放仪读数。若差距持续，值班人员可检查传感器校准记录和近期工况变化。"],
  source: ["Open the UCI dataset ↗", "查看 UCI 原始数据集 ↗"],
  main: ["Historical scikit-learn experiment · Main experiment", "历史 scikit-learn 实验 · 主实验"], compare: ["Four models. Three training windows.", "四种模型，三个训练窗口。"],
  protocol: ["The three training windows share 3,692 test records from late 2015. We rank models by RMSE (mg/m³), which gives larger misses more weight.", "三个训练窗口共用 2015 年后半段的 3,692 条测试记录。按 RMSE（mg/m³）比较模型，它对大误差的惩罚更重。"],
  window: ["Training window", "训练窗口"], metric: ["Test metric", "测试指标"],
  ext1: ["Historical scikit-learn experiment · Extension 1", "历史 scikit-learn 实验 · 拓展实验 1"], architecture: ["Changing the MLP architecture", "改变MLP结构"],
  ext2: ["Historical scikit-learn experiment · Extension 2", "历史 scikit-learn 实验 · 拓展实验 2"], inputs: ["Feature selection", "特征选择"],
  ext3: ["Historical scikit-learn experiment · Extension 3", "历史 scikit-learn 实验 · 拓展实验 3"], l2: ["Can regularization improve performance?", "正则化是否能带来更好的表现"],
};
const windows = {
  expanded: ["2011–2014 + first half of 2015", "2011–2014 + 2015 前半段"],
  "2014": ["2011–2014", "2011–2014"], "2013": ["2011–2013", "2011–2013"],
};
const modelNames = {
  ols: ["Linear regression", "线性回归"], random_forest: ["Random forest", "随机森林"],
  gradient_boosting: ["Gradient boosting", "梯度提升"], mlp: ["MLP", "MLP"],
};
const layout = row => row.params.hidden_layer_sizes.join(" → ") + " → 1";
const score = value => value.toFixed(3);
const windowSelect = $("training-window");
const metricSelect = $("study-metric");
function renderStudy() {
  const zh = $("language").value === "zh";
  const tr = pair => pair[Number(zh)];
  document.querySelectorAll("[data-copy]").forEach(node => {
    node.textContent = tr(copy[node.dataset.copy]);
  });
  const selected = windowSelect.value || "expanded";
  windowSelect.replaceChildren(...["expanded", "2014", "2013"].map(key => new Option(tr(windows[key]), key)));
  windowSelect.value = selected;
  const metric = metricSelect.value;
  const main = study.rows.filter(row => row.stage === "main" && row.window === selected);
  const mainWinner = main.reduce((best, row) => row.rmse < best.rmse ? row : best);
  const domain = study.rows.filter(row => row.stage === "main").map(row => row[metric]);
  const low = Math.min(0, ...domain);
  const high = Math.max(0, ...domain);
  const position = value => 100 * (value-low)/(high-low || 1);
  function table(rows, winner, name) {
    return '<div class="scroll"><table class="study-table"><thead><tr><th>' +
      tr(["Configuration", "配置"]) + '</th><th>' + tr(["Train RMSE", "训练 RMSE"]) +
      '</th><th>'+tr(['Test MAE','测试 MAE'])+'</th><th>'+tr(['Test RMSE ↓','测试 RMSE ↓'])+'</th><th>'+tr(['Test R²','测试 R²'])+'</th></tr></thead><tbody>' +
      rows.map(row => '<tr class="'+ (row.id === winner ? "chosen" : "") +'"><td>'+name(row)+
        '</td>'+["train_rmse","mae","rmse","r2"].map(key => "<td>"+(row[key] == null ? "—" : score(row[key]))+"</td>").join("")+"</tr>").join("")+
      "</tbody></table></div>";
  }
  $("main-results").innerHTML = main.map(row => {
    const value = row[metric];
    return '<div class="barrow '+(row === mainWinner ? "chosen" : "")+'"><span class="name">'+tr(modelNames[row.model])+
      '</span><span class="bartrack"><span class="barfill" style="position:absolute;left:'+position(Math.min(value,0))+
      '%;width:'+Math.abs(position(value)-position(0))+'%"></span></span><strong>'+score(value)+'</strong></div>';
  }).join("") + '<details><summary>'+tr(["Full train and test metrics", "完整训练与测试指标"])+'</summary>'+
    table(main, mainWinner.id, row => tr(modelNames[row.model]))+'</details>';
  $("window-detail").textContent = tr([
    study.windows[selected].toLocaleString("en-US")+" training records. "+tr(modelNames[mainWinner.model])+" has the lowest test RMSE ("+score(mainWinner.rmse)+" mg/m³).",
    "训练 "+study.windows[selected].toLocaleString("en-US")+" 条。"+tr(modelNames[mainWinner.model])+" 的测试 RMSE 最低（"+score(mainWinner.rmse)+" mg/m³）。"
  ]);
  const base = byId[study.mlp_base], arch = byId[study.best_architecture], inputs = byId[study.best_inputs];
  $("architecture-copy").textContent = tr([
    "Starting from the best MLP window ("+tr(windows[base.window])+"), keep nine inputs and α = 0.01. The lowest test RMSE is "+score(arch.rmse)+" mg/m³ for "+layout(arch)+". The eight-unit model also led the year-by-year architecture comparison.",
    "采用 MLP 表现最好的窗口（"+tr(windows[base.window])+"），固定九项输入与 α = 0.01。"+layout(arch)+" 的测试 RMSE 最低，为 "+score(arch.rmse)+" mg/m³。留一年结构比较中也以 8 节点领先。"
  ]);
  $("architecture-results").innerHTML = table(study.rows.filter(row => row.stage === "architecture"), arch.id, layout);
  const inputsName = row => row.stage === "inputs" ? tr(["Drop ", "去掉 "])+row.label : tr(["All 9 inputs", "全部 9 项"]);
  $("inputs-copy").textContent = tr([
    "Keep the selected architecture. Refit nine eight-input variants and retain the full-input reference. Omitting filter pressure drop (AFDP) gives the lowest test RMSE. The same omission also leads on average across five held-out years.",
    "固定选出的结构，重训九种八输入组合，同时保留九输入参照。去掉空气过滤器压差（AFDP）时测试 RMSE 最低；该方案在五个留出年的平均结果上也领先。"
  ]);
  $("input-highlights").innerHTML = table([arch,inputs], inputs.id, inputsName);
  $("inputs-results").innerHTML = table([arch,...study.rows.filter(row => row.stage === "inputs")], inputs.id, inputsName);
  const sweep = window.WEAK_L2;
  const originalSeed = sweep.filter(row => row.seed === 276);
  const baseline = originalSeed.find(row => row.alpha === 0);
  const bestWeak = originalSeed.reduce((best, row) => row.rmse < best.rmse ? row : best);
  const originalPenalties = study.rows.filter(row => row.stage === "l2");
  const penalties = [
    ...originalPenalties,
    { ...bestWeak, id: "weak-l2-best", params: { alpha: bestWeak.alpha } },
  ].sort((left, right) => left.params.alpha - right.params.alpha);
  const bestPenalty = penalties.reduce((best, row) => row.rmse < best.rmse ? row : best);
  $("l2-copy").textContent = tr([
    "With the selected inputs and architecture fixed, α = "+bestPenalty.params.alpha+" gives the lowest test RMSE at the original seed (276).",
    "固定选出的输入与网络结构。在原项目种子 276 下，α = "+bestPenalty.params.alpha+" 的测试 RMSE 最低。"
  ]);
  $("l2-results").innerHTML = table(penalties, bestPenalty.id, row => "α = "+row.params.alpha);
  $("weak-l2-copy").textContent = tr([
    "With the original seed (276), α = "+bestWeak.alpha+" reduces test RMSE from "+score(baseline.rmse)+" to "+score(bestWeak.rmse)+" mg/m³. Seeds 277 and 278 slightly favor α = 0. Across five held-out years and three seeds, the wider search favors α = 0.5.",
    "采用原项目种子 276 时，α = "+bestWeak.alpha+" 将测试 RMSE 从 "+score(baseline.rmse)+" 降至 "+score(bestWeak.rmse)+" mg/m³。种子 277 和 278 下，α = 0 略优。留一年测试中扩大搜索后，五年、三个种子平均以 α = 0.5 领先。"
  ]);
  const alphas = [...new Set(sweep.map(row => row.alpha))];
  $("weak-l2-results").innerHTML = '<div class="scroll"><table class="study-table"><thead><tr><th>α</th>'+
    [276,277,278].map(seed => '<th>RMSE · '+tr(["Seed ", "种子 "])+seed+'</th>').join("")+
    '</tr></thead><tbody>'+alphas.map(alpha =>
      '<tr class="'+(alpha === bestWeak.alpha ? "chosen" : "")+'"><td>'+alpha+'</td>'+
      [276,277,278].map(seed => {
        const result = sweep.find(row => row.alpha === alpha && row.seed === seed);
        return '<td>'+(result ? result.rmse.toFixed(4) : "—")+'</td>';
      }).join("")+'</tr>'
    ).join("")+'</tbody></table></div>';

}
windowSelect.addEventListener("change", renderStudy);
metricSelect.addEventListener("change", renderStudy);
$("language").addEventListener("change", renderStudy);
renderStudy();

for (const button of document.querySelectorAll("[data-eval]")) {
  button.addEventListener("click", () => {
    for (const option of document.querySelectorAll("[data-eval]")) {
      const active = option === button;
      option.setAttribute("aria-pressed", String(active));
      $(option.dataset.eval).hidden = !active;
    }
  });
}
