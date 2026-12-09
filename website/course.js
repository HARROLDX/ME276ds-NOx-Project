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
const late = fits.filter(row=>row.split==="late-expanded");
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
function render(){
  document.querySelectorAll('[data-copy]').forEach(el=>el.textContent=tr(...copy[el.dataset.copy]));
  const metric=({"RMSE":"rmse","MAE":"mae","R²":"r2"})[$("study-metric").value];
  const dual=metric==="rmse";
  const high=dual?11:metric==="r2"?1:10;
  const bar=(val,style)=>'<span class="bartrack"><span class="barfill '+style+'" style="width:'+(100*val/high)+'%"></span></span><strong>'+n(val)+'</strong>';
  $("chart-key").textContent=dual?tr("Upper bar: training · Lower bar: validation · RMSE (mg/m³)","上条：训练 · 下条：验证 · RMSE（mg/m³）"):metric==="mae"?tr("Validation MAE (mg/m³) · lower is better","验证 MAE（mg/m³），越低越好"):tr("Validation R² · higher is better","验证 R²，越高越好");
  $("main-chart").innerHTML=validation.map(row=>'<div class="validation-row"><span>'+modelName(row.model)+'</span><div class="score-pair">'+(dual?bar(row.train_rmse,"training"):"")+bar(row[metric],"validation")+'</div></div>').join("");
  $("validation-table").innerHTML=table([tr("Model","模型"),"RMSE","MAE","R²"],validation.map(row=>[modelName(row.model),n(row.rmse),n(row.mae),n(row.r2)]),0);
  const architectures=late.filter(row=>row.features.length===9);
  $("architecture-results").innerHTML=fitTable(architectures,row=>row.params.hidden_layer_sizes.join(" → ")+" → 1");
  const eight=late.filter(row=>row.features.length===8&&row.params.hidden_layer_sizes.join(",")==="8");
  const full=architectures.find(row=>row.params.hidden_layer_sizes.join(",")==="8"), removed=eight.find(row=>row.params.alpha===0.01);
  $("inputs-results").innerHTML=fitTable([full,removed],row=>row===full?tr("All 9 inputs","全部九项"):tr("8 inputs · omit AFDP","八项输入 · 去掉 AFDP"));
  $("inputs-note").textContent=tr("Dropping AFDP raises test RMSE by ","去掉 AFDP 后，测试 RMSE 上升 ")+n(removed.rmse-full.rmse)+tr(" mg/m³. Keeping this sensor helped on this period."," mg/m³。在这一时段，保留该传感器的误差更低。");
  $("l2-results").innerHTML=fitTable(eight,row=>"α = "+row.params.alpha,4);
  const best=eight.reduce((a,b)=>a.rmse<b.rmse?a:b);
  $("l2-note").textContent=tr("α = 0.003 leads by only ","α = 0.003 比 α = 0.01 仅低 ")+n(removed.rmse-best.rmse,4)+tr(" mg/m³ over α = 0.01. The ranking is specific to this split and seed."," mg/m³。该排序对应这个测试段和种子。");
  const extra=late.find(r=>r.features.length===8&&r.params.hidden_layer_sizes.join(",")==="32");
  const finalLabels=[tr("Configuration","配置"),"RMSE","MAE","R²"];
  $("final-late").innerHTML=table(finalLabels,[best,extra].map(row=>[row.params.hidden_layer_sizes[0]+tr(" units · α = "," 节点 · α = ")+row.params.alpha,n(row.rmse),n(row.mae),n(row.r2)]),1);
  $("final-years").innerHTML=table(finalLabels,[[tr("8 units · α = 0.5","8 节点 · α = 0.5"),...["rmse","mae","r2"].map(k=>n(mean(yearly,k)))]],0);
  const years=[...new Set(yearly.map(r=>r.split.slice(5)))];
  const groups=years.map(y=>({year:y,rmse:mean(yearly.filter(r=>r.split==="year-"+y),"rmse")}));
  const worst=groups.reduce((a,b)=>a.rmse>b.rmse?a:b);
  $("year-note").textContent=worst.year+tr(" was hardest, with mean test RMSE "," 年最难，平均测试 RMSE 为 ")+n(worst.rmse)+" mg/m³.";
  const selected=yearly.filter(r=>r.split==="year-"+$("test-year").value);
  $("seed-results").innerHTML=table([tr("Seed","种子"),"RMSE","MAE","R²"],selected.map(row=>[row.seed,n(row.rmse),n(row.mae),n(row.r2)]));
}
for(const control of ["language","study-metric","test-year"]) $(control).addEventListener("change",render);
render();
