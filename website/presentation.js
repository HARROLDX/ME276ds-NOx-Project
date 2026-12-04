(() => {
  "use strict";

  const site = "https://github.com/HARROLDX/ME276ds-NOx-Project";
  const uci = "https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set";
  const study = window.STAGED;
  const rows = new Map(study.rows.map(row => [row.id, row]));
  const archived = window.WEAK_L2.find(row => row.seed === 276 && row.alpha === 0.003);
  const score = number => number.toFixed(3);
  const el = id => document.getElementById(id);
  const lang = el("talk-language");
  lang.value = new URLSearchParams(location.search).get("lang") === "zh" ? "zh" : "en";
  const t = (en, zh) => lang.value === "zh" ? zh : en;
  const titles = () => [
    t("Gas turbine NOₓ prediction", "燃气轮机 NOₓ 排放预测"),
    t("Nine readings describe each operating hour", "用九项读数描述每小时工况"),
    t("Train on earlier records. Test on later ones.", "用早期记录训练，在后期记录上测试"),
    t("How do four models compare?", "四种模型表现如何？"),
    t("Which changes reduce MLP error?", "哪些改动能降低 MLP 的误差？"),
    t("How accurate is the final model?", "最终模型的误差有多大？"),
    t("What would it take to use this at a plant?", "怎样把模型用于电厂现场？")
  ];
  const subjects = () => [
    t("2026fall-ME276DS · 276ds-group3", "2026fall-ME276DS · 276ds-group3"),
    t("Data and target", "数据与目标"), t("Evaluation design", "评估设计"),
    t("Model comparison", "模型比较"), t("Model development", "模型改进"),
    t("Final test results", "最终测试结果"), t("Future work", "后续工作")
  ];
  const modelLabels = () => [
    t("Linear regression", "线性回归"),t("Random forest", "随机森林"),
    t("Gradient boosting", "梯度提升"), "MLP"
  ];
  const models = ["ols", "random_forest", "gradient_boosting", "mlp"];
  // Earlier fixed-parameter selection, results/expanded-s276/protocol.json → selected.
  const validation = [[7.97984778583471,8.189743487232475],[3.1023038936556007,9.933635293877296],
    [5.848912494415023,8.609127000589774],[4.741873421348613,8.304093616592786]];
  let phase = "validation";
  let page = readPage();

  function readPage() {
    const n = Number(location.hash.slice(1));
    return n >= 1 && n <= 7 && Number.isInteger(n) ? n : 1;
  }
  function steps(items) {
    return '<div class="steps">'+items.map(([title, description]) =>
      '<div class="step"><h2>'+title+'</h2><p>'+description+'</p></div>').join("")+'</div>';
  }
  const caption = content => '<p class="caption">'+content+'</p>';
  function cover() {
    return [t("An operator sees an unusually high exhaust reading. Could routine sensors help decide what to inspect?",
      "排放仪显示 NOₓ 突然升高。值班人员能否用机组已有的传感器读数，判断该从哪里查起？"),
      steps([
        [t("Read the sensors","读取工况"),t("Gather the ambient and turbine readings for that hour.","收集同一小时的环境与机组读数。")],
        [t("Estimate NOₓ","估计浓度"),t("Use the model to estimate the NOₓ concentration under those conditions.","用模型估计这一工况下的 NOₓ 浓度。")],
        [t("Cross-check the monitor","复核测量"),t("Compare the estimate with the monitor. A large gap gives the operator a reason to investigate.","将估计值与排放仪实测值比较。差距较大时，安排人工排查。")]
      ])+'<p class="authors-line">Jiawei Xia · Rongqian Zhang · Bowen Xie · Zhuoqun Yang</p>'];
  }
  function data() {
    const stations = [
      ["intake","<i></i><i></i><i></i>",t("Air intake","环境与进气"),t("AT temperature · AP pressure · AH humidity · AFDP filter pressure drop","AT 气温 · AP 气压 · AH 湿度 · AFDP 过滤器压差")],
      ["compressor",'<i class="rotor"></i>',t("Compressor","压气机"),t("CDP compressor discharge pressure","CDP 压气机排气压力")],
      ["combustion",'<i class="flame"></i><i class="rotor"></i>',t("Combustion and turbine","燃烧与涡轮"),t("TIT inlet temperature · TAT outlet temperature · GTEP exhaust pressure · TEY energy yield","TIT 入口温度 · TAT 出口温度 · GTEP 排气压力 · TEY 发电量")],
      ["exhaust","<i></i><i></i><i></i>",t("Exhaust monitor","排放仪"),t("Target: measured NOₓ concentration (mg/m³)","目标：实测 NOₓ 浓度（mg/m³）")]
    ];
    return [t("UCI provides 36,733 hourly records from one power plant in northwestern Türkiye, collected from 2011 to 2015.",
      "UCI 数据来自土耳其西北部同一座电厂，涵盖 2011–2015 年的 36,733 条小时聚合记录。"),
      '<div class="diagram turbine-diagram"><div class="turbine-flow">'+stations.map(([css,icon,name,detail],i)=>
        '<div class="turbine-stage '+(i>1?"hot":"")+'"><span class="machine '+css+'" aria-hidden="true">'+icon+'</span><b>'+name+'</b><small>'+detail+'</small></div>').join("")+'</div></div>'+
      caption(t("Each prediction uses readings from the same hour as the target. CO is recorded in the raw data and excluded from all model inputs.",
        "模型用同一小时的工况估计该小时的浓度。原始数据还记录了 CO，所有模型均将其排除在输入之外。"))];
  }
  function protocol() {
    const names = ["2011–2013", "2011–2014",t("2011–2014 + first half of 2015","2011–2014 + 2015 前半段")];
    const training = ["2013","2014","expanded"].map((key,i)=>'<p><span>'+names[i]+'</span><strong>'+study.windows[key].toLocaleString("en-US")+'</strong></p>').join("");
    return [t("All three training windows are scored on the same 3,692 records from the second half of the 2015 file, in original row order.",
      "三个训练窗口共用同一测试集，即 2015 年文件按原始记录顺序划分的后半段，共 3,692 条。"),
      '<div class="grid2"><div><h2>'+t("Training window and records","训练窗口与记录数")+'</h2><div class="rows">'+training+'</div>'+
      '</div><div><h2>'+t("Scoring a concentration estimate","如何评估浓度估计")+'</h2><p class="metric-text">'+
      t("<b>RMSE</b> gives larger errors more weight. We rank configurations by this score in mg/m³.",
        "<b>RMSE</b> 对大误差的惩罚更重。我们用它比较配置，单位是 mg/m³。")+
      '</p><p class="metric-text">'+t("<b>MAE</b> gives the average absolute miss. <b>R²</b> compares squared error with predicting the test-set mean.",
        "<b>MAE</b> 表示预测平均偏差多少。<b>R²</b> 将模型平方误差与使用测试集均值预测作比较。")+'</p></div></div>'+
      caption(t("The extensions reuse the late-2015 test block to compare settings. Their rankings therefore need confirmation on fresh records.",
        "各项拓展用同一批 2015 后期记录比较配置。由此选出的配置还需在独立的新记录上验证。"))];
  }
  function chart() {
    const early = phase === "validation";
    const comparison = early ? t("Validation","验证") : t("Test","测试");
    const pairs = early ? validation : models.map(model => {
      const row = rows.get("main_expanded_"+model);
      return [row.train_rmse,row.rmse];
    });
    const labels = modelLabels();
    const bars = pairs.map((pair,i)=>'<div class="chart-row"><b>'+labels[i]+'</b><div class="chart-pair">'+
      pair.map((value,j)=>'<div class="chart-value" aria-label="'+(j?comparison:t("Train","训练"))+' '+score(value)+'"><span><i class="chart-bar '+(j?"test":"")+'" style="width:'+(100*value/11)+'%"></i></span><b>'+score(value)+'</b></div>').join("")+'</div></div>').join("");
    return [early?
      t("Earlier tuning used 2011–2014 for training (29,349 rows) and the first half of 2015 for validation (3,692 rows).",
        "早期调参使用 2011–2014 年的 29,349 条记录训练，用 2015 年前半段的 3,692 条记录验证。"):
      t("The final long window brings that validation block into training (33,041 rows). Testing uses the second half of 2015 (3,692 rows).",
        "最终最长窗口将早期验证数据并入训练（共 33,041 条），用 2015 年后半段的 3,692 条记录测试。"),
      '<div class="chart-menu"><label for="chart-mode">'+t("Comparison","对比阶段")+'</label><select id="chart-mode"><option value="validation" '+(early?"selected":"")+'>'+t("Earlier training and validation","早期训练与验证")+'</option><option value="test" '+(!early?"selected":"")+'>'+t("Final training and test","最终训练与测试")+'</option></select></div>'+
      '<div class="legend-row"><b>RMSE · mg/m³</b><span><i class="swatch"></i>'+t("Train","训练")+'</span><span><i class="swatch test"></i>'+comparison+'</span></div>'+bars+
      caption(early?t("Linear regression has the lowest validation RMSE (8.190). The forest fits training data most closely, but its validation RMSE rises to 9.934.",
        "线性回归的验证 RMSE 最低（8.190）。随机森林训练误差最小，但验证 RMSE 升至 9.934。"):
        t("The 32-unit MLP leads this window (8.070 test RMSE). Linear regression leads the shortest training window (11.882).",
          "32 节点 MLP 在最长窗口领先（测试 RMSE 为 8.070）。最短窗口由线性回归领先（11.882）。"))];
  }
  function extensions() {
    const arch = rows.get(study.best_architecture), input = rows.get(study.best_inputs);
    return [t("On the longest window, we changed the hidden layers, then the inputs, then the L2 weight penalty. Scores below are test RMSE in mg/m³ (seed 276).",
      "在最长窗口上依次改变隐藏层、输入和 L2 权重惩罚。以下数值均为种子 276 下的测试 RMSE（mg/m³）。"),
      steps([
        [t("Hidden layers","隐藏层结构"),'<span class="keyval">'+score(arch.rmse)+'</span>'+t("8 units lead with nine inputs and α = 0.01. Alternatives: 32 (8.070), 64 (8.835) and 64 → 32 (9.064).",
          "固定九输入、α = 0.01，8 节点领先。其余为 32 节点（8.070）、64 节点（8.835）与 64 → 32（9.064）。")],
        [t("Sensor inputs","输入选择"),'<span class="keyval">'+score(input.rmse)+'</span>'+t("Keep 8 units. Refit after dropping each input in turn. Omitting filter pressure drop (AFDP) gives the lowest error.",
          "固定 8 节点。依次去掉一项输入，各自重新训练。去掉过滤器压差（AFDP）时误差最低。")],
        [t("L2 penalty","L2 权重惩罚"),'<span class="keyval">'+score(archived.rmse)+'</span>'+t("With those eight inputs, zero penalty leads the first sweep (7.781). A finer sweep favors α = 0.003.",
          "固定这八项输入。初测三档中零惩罚领先（7.781），细查弱惩罚后 α = 0.003 最低。")]
      ])+caption(t("The L2 ranking changes with initialization. Seeds 277 and 278 both slightly favor zero penalty over α = 0.003.",
        "L2 的排序随随机种子改变。种子 277 和 278 下，零惩罚的误差都略低于 α = 0.003。"))];
  }
  function results() {
    const values = [
      [t("Original MLP · 32 units, 9 inputs","原版 MLP · 32 节点，9 输入"),rows.get(study.mlp_base)],
      [t("8 units, 9 inputs · α = 0.01","8 节点，9 输入 · α = 0.01"), rows.get(study.best_architecture)],
      [t("8 units, omit AFDP · α = 0.01","8 节点，去 AFDP · α = 0.01"),rows.get(study.best_inputs)],
      [t("8 units, omit AFDP · α = 0","8 节点，去 AFDP · α = 0"),rows.get("l2_expanded_off")],
      [t("Final · 8 units, omit AFDP · α = 0.003","最终 · 8 节点，去 AFDP · α = 0.003"),archived],
      // Separate 32-unit route: results/staged-s276/metrics.csv → l2_expanded_off.
      [t("Archived route · 32 units, omit AFDP · α = 0","归档路线 · 32 节点，去 AFDP · α = 0"),
        {rmse:7.01969137217649,mae:5.621860879075884,r2:0.35158138437042186}]
    ];
    return [t("On 3,692 late-2015 records, the final eight-unit model misses the measured NOₓ concentration by 6.263 mg/m³ on average in absolute terms.",
      "在 2015 后期的 3,692 条记录上，最终 8 节点模型对 NOₓ 浓度的平均绝对误差为 6.263 mg/m³。"),
      '<table><thead><tr><th>'+t("Configuration · seed 276","配置 · 种子 276")+'</th><th>RMSE ↓</th><th>MAE ↓</th><th>R² ↑</th></tr></thead><tbody>'+
      values.map(([label,row])=>'<tr class="'+(row===archived?"selected":"")+'"><td>'+label+'</td>'+["rmse","mae","r2"].map(key=>'<td>'+score(row[key])+'</td>').join("")+'</tr>').join("")+'</tbody></table>'+
      caption(t("RMSE and MAE are in mg/m³. Eight units led the nine-input architecture comparison. With AFDP omitted, the archived 32-unit route achieved the lowest error shown here.",
        "RMSE 和 MAE 的单位均为 mg/m³。九输入结构比较中 8 节点领先；去掉 AFDP 后，归档的 32 节点路线取得表中最低误差。"))];
  }
  function future() {
    return [t("Three checks would help establish when an operator can trust the estimate.","走向现场使用前，需要明确哪些条件下的估计值得信任。"),
      steps([
        [t("Test on future periods","留出新时段"),t("Tune on successive past windows. Freeze the configuration before scoring a fresh period once.","在连续的历史窗口上调参，固定配置后，在全新的时段上评估一次。")],
        [t("Check operating regimes","检查不同工况"),t("Break errors down by load, temperature and season. Look for systematic errors and missed high readings.","按负荷、温度和季节比较误差，检查是否总在某类工况下低估高排放。")],
        [t("Pilot with operators","与运行人员试用"),t("Calibrate an uncertainty range. Compare model–monitor gaps with maintenance logs to measure false alarms.","校准预测区间，将模型与实测的差异和检修日志核对，统计误报。")]
      ])+'<div class="last-links"><a href="'+site+'">'+t("Project code on GitHub","GitHub 项目代码")+'</a><a href="'+uci+'">'+t("UCI dataset","UCI 数据集")+'</a></div>'];
  }
  const slides = [cover,data,protocol,chart,extensions,results,future];
  function render() {
    const title = titles()[page-1];
    const [intro,content] = slides[page-1]();
    const stage = el("slide");
    document.documentElement.lang = t("en","zh-CN");
    document.title = title+" · "+t("Team 3 presentation","第 3 组汇报");
    stage.classList.toggle("cover", page === 1);
    stage.classList.toggle("band", page === 3 || page === 5 || page === 7);
    el("cover-art").hidden = page !== 1;
    const heading = page === 1
      ? t('Gas turbine<br><span>NOₓ prediction</span>', '燃气轮机<br><span>NOₓ 排放预测</span>')
      : title;
    stage.innerHTML = '<section class="sheet"><p class="section-name '+(page === 1 ? 'eyebrow' : 'kicker')+'">'+subjects()[page-1]+'</p><h1 id="headline">'+heading+'</h1><p class="lede">'+intro+'</p><div class="content">'+content+'</div></section>';
    stage.scrollTop=0;
    el("counter").textContent=page+" / "+slides.length;
    el("prev").disabled=page===1; el("next").disabled=page===slides.length;
    el("prev").textContent=t("Previous","上一页"); el("next").textContent=t("Next","下一页");
    el("exit").querySelector("span").textContent=t("Project site","项目首页");
    el("exit").href=t("index.html","index.html?lang=zh");
    el("progress").parentElement.setAttribute("aria-label",t("Slide navigation","汇报导航"));
    const names=titles();
    el("progress").replaceChildren(...names.map((name,i)=>{
      const button=document.createElement("button");
      button.type="button"; button.setAttribute("aria-label",(i+1)+". "+name);
      button.title=(i+1)+". "+name;
      if(i+1===page) button.setAttribute("aria-current","step");
      button.onclick=()=>move(i+1);
      return button;
    }));
    const mode=el("chart-mode");
    if(mode) mode.onchange=()=>{phase=mode.value;render();el("chart-mode").focus();};
    fullscreenLabel();
  }
  function move(nextPage) {
    if(nextPage<1 || nextPage>slides.length || nextPage===page) return;
    page=nextPage;
    const url = new URL(location.href); url.hash=String(page);
    history.replaceState(null,"",url);
    render();
    el("slide").focus({preventScroll:true});
  }
  function fullscreenLabel(){
    el("fullscreen").textContent=document.fullscreenElement?t("Exit full screen","退出全屏"):t("Full screen","全屏");
  }
  el("prev").onclick=()=>move(page-1); el("next").onclick=()=>move(page+1);
  lang.onchange=()=>{
    const url=new URL(location.href);
    if(lang.value==="zh") url.searchParams.set("lang","zh"); else url.searchParams.delete("lang");
    if(location.protocol==="file:"){ location.assign(url); return; }
    history.replaceState(null,"",url); render();
  };
  const full=el("fullscreen");
  full.hidden=!document.fullscreenEnabled;
  full.onclick=async()=>{
    try { if(document.fullscreenElement) await document.exitFullscreen(); else await document.documentElement.requestFullscreen(); }
    catch { full.hidden=true; }
  };
  document.addEventListener("fullscreenchange",fullscreenLabel);
  window.addEventListener("hashchange",()=>{page=readPage();render();});
  window.addEventListener("keydown",event=>{
    if(event.altKey||event.ctrlKey||event.metaKey||event.shiftKey||event.target.closest?.("select,input,textarea")) return;
    const key=event.key;
    if(key==="Escape" && !document.fullscreenElement) { location.assign(el("exit").href);return; }
    if(key===" " && event.target.closest?.("a,button")) return;
    const dest={ArrowRight:page+1,PageDown:page+1," ":page+1,ArrowLeft:page-1,PageUp:page-1,Home:1,End:7}[key];
    if(dest!==undefined){event.preventDefault();move(dest);}
  });
  render();
})();
