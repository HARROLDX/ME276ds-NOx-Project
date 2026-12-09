"use strict";
const copy = {
  story: ["Can turbine sensors help monitor NOₓ?", "现有传感器能辅助监测 NOₓ 吗？"],
  motivation: ["An operator sees a spike in NOₓ. Do the same-hour turbine readings suggest a similar rise?", "排放仪显示 NOₓ 突然升高，同一小时的机组读数也支持这个变化吗？"],
  dataset: ["UCI provides 36,733 hourly records from one plant in northwestern Türkiye (2011–2015). Nine ambient and operating inputs estimate measured NOₓ. CO is excluded from the inputs.", "UCI 数据来自土耳其西北部一座电厂，包含 2011–2015 年的 36,733 条小时记录。九项环境与机组输入用来估计实测 NOₓ；原始 CO 列不参与预测。"],
  flow: ["Air intake → compression → combustion and turbine → exhaust monitoring", "进气 → 压缩 → 燃烧与涡轮 → 排气监测"],
  air: ["Air intake", "环境与进气"], compressor: ["Compressor", "压气机"],
  turbine: ["Combustion and turbine", "燃烧与涡轮"], exhaust: ["Exhaust measurement", "排气实测"],
  use: ["For each hour, compare the estimate with the exhaust monitor. If a gap persists, check sensor calibration and recent changes in operating conditions.", "逐小时比较估计值与排放仪读数。若差距持续，值班人员可检查传感器校准记录和近期工况变化。"],
  source: ["Open the UCI dataset ↗", "查看 UCI 原始数据集 ↗"],
};
const $ = id => document.getElementById(id);
const tr = (en,zh) => $("language").value === "zh" ? zh : en;
const fits = window.COURSE_FITS;
const validation = fits.filter(row=>row.split==="early-validation");
const late = fits.filter(row=>row.split==="late-expanded" && row.model==="mlp");
const yearly = fits.filter(row=>row.split.startsWith("year-"));
const n = (x,digits=3)=>x.toFixed(digits);
const mean = (arr,key)=>arr.reduce((sum,row)=>sum+row[key],0)/arr.length;
const modelName = model=>({
  ols:tr("Linear regression","线性回归"),random_forest:tr("Random forest","随机森林"),
  gradient_boosting:tr("Gradient boosting","梯度提升"),mlp:"Keras MLP"
})[model];
function table(headers,values,highlight=-1) {
  return '<div class="scroll"><table class="study-table"><thead><tr>'+headers.map(v=>'<th>'+v+'</th>').join('')+
    '</tr></thead><tbody>'+values.map((row,i)=>'<tr'+(i===highlight?' class="chosen"':'')+'>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function fitTable(rows,name,digits=3){
  const lowest=Math.min(...rows.map(r=>r.rmse));
  return table([tr("Configuration","配置"),tr("Train RMSE","训练 RMSE"),tr("Test RMSE","测试 RMSE"),tr("Test MAE","测试 MAE"),tr("Test R²","测试 R²")],
    rows.map(row=>[name(row),n(row.train_rmse,digits),n(row.rmse,digits),n(row.mae,digits),n(row.r2,digits)]),rows.findIndex(r=>r.rmse===lowest));
}
const windows = ["2013","2014","expanded"];
const families = ["ols","random_forest","gradient_boosting","mlp"];
const windowLabel = key=>({
  "2013":"2011–2013", "2014":"2011–2014",
  expanded:tr("2011–2014 + early 2015","2011–2014 + 2015 前半")
})[key];
let phase="test";
function renderComparison(){
  const test=phase==="test";
  const selector=$("training-window"), selected=selector.value || "expanded";
  selector.replaceChildren(...windows.map(key=>new Option(windowLabel(key),key)));
  selector.value=selected;
  selector.hidden=$("window-label").hidden=!test;
  document.querySelectorAll("[data-phase]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.phase===phase)));
  const scores=window.WINDOW_FITS;
  const rows=families.map(f=>test?scores.find(r=>r.window===selected&&r.family===f):validation.find(r=>r.model===f));
  const key={"RMSE":"rmse","MAE":"mae","R²":"r2"}[$("study-metric").value];
  const pair=!test&&key==="rmse";
  const domain=(test?scores:validation).map(r=>r[key]);
  if(pair) domain.push(...validation.map(r=>r.train_rmse));
  const lo=Math.min(0,...domain), hi=Math.max(0,...domain), pos=v=>100*(v-lo)/(hi-lo || 1);
  function bar(value,klass){
    const left=pos(Math.min(0,value)),width=Math.abs(pos(value)-pos(0));
    return '<span class="bartrack"><i class="bar-zero" style="left:'+pos(0)+'%"></i><span class="barfill '+klass+'" style="position:absolute;left:'+left+'%;width:'+width+'%"></span></span><strong>'+n(value)+'</strong>';
  }
  $("main-chart").innerHTML=rows.map((row,i)=>'<div class="validation-row"><span>'+modelName(families[i])+'</span><div class="score-pair">'+(pair?bar(row.train_rmse,"training"):"")+bar(row[key],"validation")+'</div></div>').join("");
  $("chart-key").textContent=test?
    tr(rows[0].train_rows.toLocaleString("en-US")+" training rows · 3,692 test rows",rows[0].train_rows.toLocaleString("en-US")+" 条训练记录 · 3,692 条测试记录"):
    tr("Train on 2011–14. Validate on the first 3,692 rows of 2015.","用 2011–2014 年训练，用 2015 年前 3,692 条验证。");
  $("chart-key").textContent+=pair?tr(" · Upper: train / lower: validation RMSE"," · 上条：训练／下条：验证 RMSE"):(" · "+$("study-metric").value);
  const winner=rows.reduce((a,b)=>a.rmse<b.rmse?a:b);
  const family=winner.family || winner.model;
  $("phase-heading").textContent=test?tr("Same late-2015 test set","同一 2015 后期测试集"):tr("Earlier validation set","早期验证集");
  $("comparison-table").innerHTML=table([tr("Model","模型"),"RMSE","MAE","R²"],rows.map((r,i)=>[modelName(families[i]),n(r.rmse),n(r.mae),n(r.r2)]),rows.indexOf(winner));
  $("phase-note").textContent=modelName(family)+tr(" has the lowest "," 的")+ (test?tr("test RMSE","测试 RMSE 最低"):tr("validation RMSE","验证 RMSE 最低"))+" ("+n(winner.rmse)+" mg/m³).";
  const matrixRows=families.map(f=>[modelName(f),...windows.map(w=>n(scores.find(r=>r.family===f&&r.window===w).rmse))]);
  $("window-matrix").innerHTML=table([tr("Test RMSE","测试 RMSE"),...windows.map(windowLabel)],matrixRows);
  const top=scores.reduce((a,b)=>a.rmse<b.rmse?a:b);
  const winCounts=Object.fromEntries(families.map(f=>[f,0]));
  for(const w of windows){
    const group=scores.filter(r=>r.window===w);
    const win=group.reduce((a,b)=>a.rmse<b.rmse?a:b);
    winCounts[win.family]++;
  }
  const winText=tr("Window wins by test RMSE: ","按测试 RMSE 的胜场数：")+
    ["mlp","ols","random_forest","gradient_boosting"].map(f=>modelName(f)+" "+winCounts[f]).join(" · ")+".";
  const transition=modelName(top.family)+tr(" attained the lowest overall RMSE"," 取得最低总体 RMSE")+
    " ("+n(top.rmse)+" mg/m³ · "+windowLabel(top.window)+"). "+
    tr("MLP led "+winCounts.mlp+" of 3 windows, motivating tests of its hidden layers, inputs and L2 penalty in the longest window.",
       "MLP 在三个窗口中赢得 "+winCounts.mlp+" 个，因此我们在最长窗口进一步检验它的隐藏层、输入和 L2 惩罚。");
  $("all-windows-note").textContent=winText+" "+transition;
  if(test) $("phase-note").textContent+=" "+winText+" "+transition;

}
for(const btn of document.querySelectorAll("[data-phase]")){
  btn.addEventListener("click",()=>{phase=btn.dataset.phase;renderComparison();});
}
function render(){
  document.querySelectorAll('[data-copy]').forEach(el=>el.textContent=tr(...copy[el.dataset.copy]));
  renderComparison();
  const architectureOrder=["8","32","64","64,32"];
  const architectures=late.filter(row=>row.features.length===9)
    .sort((a,b)=>architectureOrder.indexOf(a.params.hidden_layer_sizes.join(","))-architectureOrder.indexOf(b.params.hidden_layer_sizes.join(",")));
  $("architecture-results").innerHTML=fitTable(architectures,row=>row.params.hidden_layer_sizes.join(" → ")+" → 1");
  const bestArchitecture=metric=>architectures.reduce((a,b)=>a[metric]<b[metric]?a:b).params.hidden_layer_sizes.join(" → ");
  $("architecture-note").textContent=tr("The "+bestArchitecture("rmse")+" configuration has the lowest test RMSE. The "+bestArchitecture("mae")+" configuration has the lowest MAE.",
    bestArchitecture("rmse")+" 结构的测试 RMSE 最低，"+bestArchitecture("mae")+" 结构的 MAE 最低。");
  const eight=late.filter(row=>row.features.length===8&&row.params.hidden_layer_sizes.join(",")==="8")
    .sort((a,b)=>a.params.alpha-b.params.alpha);
  const full=architectures.find(row=>row.params.hidden_layer_sizes.join(",")==="8"), removed=eight.find(row=>row.params.alpha===0.01);
  $("inputs-results").innerHTML=fitTable([full,removed],row=>row===full?tr("All 9 inputs","全部九项"):tr("8 inputs · omit AFDP","八项输入 · 去掉 AFDP"));
  const difference=removed.rmse-full.rmse;
  $("inputs-note").textContent=tr("Dropping AFDP "+(difference>0?"raises":"lowers")+" test RMSE by ",
    "去掉 AFDP 后，测试 RMSE "+(difference>0?"上升 ":"下降 "))+n(Math.abs(difference))+" mg/m³.";
  $("l2-results").innerHTML=fitTable(eight,row=>"α = "+row.params.alpha,4);
  const ranked=[...eight].sort((a,b)=>a.rmse-b.rmse);
  $("l2-note").textContent="α = "+ranked[0].params.alpha+tr(" leads α = "," 比 α = ")+ranked[1].params.alpha+
    tr(" by "," 低 ")+n(ranked[1].rmse-ranked[0].rmse,4)+tr(" mg/m³. This ranking is specific to this split and seed."," mg/m³。此排序对应这个测试段和种子。");
  const chosen=eight.find(row=>row.params.alpha===0.003);
  const extra=late.find(r=>r.features.length===8&&r.params.hidden_layer_sizes.join(",")==="32");
  const finalLabels=[tr("Configuration","配置"),"RMSE","MAE","R²"];
  $("final-late").innerHTML=table(finalLabels,[chosen,extra].map(row=>[row.params.hidden_layer_sizes[0]+tr(" units · α = "," 节点 · α = ")+row.params.alpha,n(row.rmse),n(row.mae),n(row.r2)]),chosen.rmse<extra.rmse?0:1);
  $("final-years").innerHTML=table(finalLabels,[[tr("8 units · α = 0.5","8 节点 · α = 0.5"),...["rmse","mae","r2"].map(k=>n(mean(yearly,k)))]],0);
  const years=[...new Set(yearly.map(r=>r.split.slice(5)))];
  const groups=years.map(y=>({year:y,rmse:mean(yearly.filter(r=>r.split==="year-"+y),"rmse")}));
  const worst=groups.reduce((a,b)=>a.rmse>b.rmse?a:b);
  $("year-note").textContent=worst.year+tr(" was hardest, with mean test RMSE "," 年最难，平均测试 RMSE 为 ")+n(worst.rmse)+" mg/m³.";
  const selected=yearly.filter(r=>r.split==="year-"+$("test-year").value).sort((a,b)=>a.seed-b.seed);
  $("seed-results").innerHTML=table([tr("Seed","种子"),"RMSE","MAE","R²"],selected.map(row=>[row.seed,n(row.rmse),n(row.mae),n(row.r2)]));
}
for(const control of ["language","study-metric","test-year","training-window"]) $(control).addEventListener("change",render);
render();
