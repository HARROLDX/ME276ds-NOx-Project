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
function renderComparison(){
  const selector=$("training-window"), selected=selector.value || "expanded";
  selector.replaceChildren(...windows.map(key=>new Option(windowLabel(key),key)));
  selector.value=selected;
  const scores=window.WINDOW_FITS;
  const rows=families.map(f=>scores.find(r=>r.window===selected&&r.family===f));
  const key={"RMSE":"rmse","MAE":"mae","R²":"r2"}[$("study-metric").value];
  const domain=scores.map(r=>r[key]);
  const lo=Math.min(0,...domain), hi=Math.max(0,...domain), pos=v=>100*(v-lo)/(hi-lo || 1);
  function bar(value,klass){
    const left=pos(Math.min(0,value)),width=Math.abs(pos(value)-pos(0));
    return '<span class="bartrack"><i class="bar-zero" style="left:'+pos(0)+'%"></i><span class="barfill '+klass+'" style="position:absolute;left:'+left+'%;width:'+width+'%"></span></span><strong>'+n(value)+'</strong>';
  }
  $("main-chart").innerHTML=rows.map((row,i)=>'<div class="validation-row"><span>'+modelName(families[i])+'</span><div class="score-pair">'+bar(row[key],"validation")+'</div></div>').join("");
  const count=rows[0].train_rows.toLocaleString("en-US");
  $("chart-key").textContent=tr(count+" training rows · 3,692 test rows",count+" 条训练记录 · 3,692 条测试记录")+" · "+$("study-metric").value;
  const winner=rows.reduce((a,b)=>a.rmse<b.rmse?a:b);
  $("phase-heading").textContent=tr("Same late-2015 test set","同一 2015 后期测试集");
  $("comparison-table").innerHTML=table([tr("Model","模型"),"RMSE","MAE","R²"],rows.map((r,i)=>[modelName(families[i]),n(r.rmse),n(r.mae),n(r.r2)]),rows.indexOf(winner));
  $("phase-note").textContent=modelName(winner.family)+tr(" has the lowest test RMSE"," 的测试 RMSE 最低")+" ("+n(winner.rmse)+" mg/m³).";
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
    tr("MLP led "+winCounts.mlp+" of 3 windows, motivating a closer look at its hidden layers, pressure inputs and L2 penalty.",
       "MLP 在三个窗口中赢得 "+winCounts.mlp+" 个，因此我们进一步比较它的隐藏层、压力传感器和 L2 惩罚。");
  $("all-windows-note").textContent=winText+" "+transition;
  $("phase-note").textContent+=" "+winText+" "+transition;

}
function render(){
  document.querySelectorAll('[data-copy]').forEach(el=>el.textContent=tr(...copy[el.dataset.copy]));
  renderComparison();
  const {sensorGrid,l2Sweep,crossYear,selection}=window.SENSOR_L2;
  const {grid_best:best,selected_positive:chosen,zero_control:zero}=selection;
  const shape=row=>row.widths.replaceAll("-", " → ");
  const sensors=key=>key==="none"?tr("All 9 inputs","保留全部九项"):
    tr("Omit ","去掉 ")+key.replace("+"," + ");
  const metricTitle=split=>split==="validation"?tr("Validation RMSE","验证 RMSE"):tr("Test RMSE","测试 RMSE");
  const rows=(source,split)=>source.filter(r=>r.split===split);
  const matrix=rows(sensorGrid,"validation");
  const lateGrid=rows(sensorGrid,"late2015");
  const architectures=lateGrid.filter(r=>r.omitted==="none");
  $("architecture-results").innerHTML=fitTable(architectures,shape);
  const archWin=architectures.reduce((a,b)=>a.rmse<b.rmse?a:b);
  $("architecture-note").textContent=tr("With nine inputs, "+shape(archWin)+" has the lowest late-2015 RMSE ("+n(archWin.rmse)+").",
    "固定九项输入时，"+shape(archWin)+" 的 2015 年后半段 RMSE 最低（"+n(archWin.rmse)+"）。");
  const omissions=["none","AFDP","CDP","AFDP+CDP"];
  const widths=["8","32","64","64-32"];
  $("inputs-results").innerHTML=table([metricTitle("validation"),...omissions.map(sensors)],
    widths.map(w=>[shape({widths:w}),...omissions.map(o=>n(matrix.find(r=>r.widths===w&&r.omitted===o).rmse))]),
    widths.indexOf(best.widths));
  $("inputs-note").textContent=tr("Validation selected "+shape(best)+" units, "+sensors(best.omitted)+" ("+n(best.rmse)+" mg/m³).",
    "前半段验证选出 "+shape(best)+" 节点、"+sensors(best.omitted)+"（"+n(best.rmse)+" mg/m³）。");
  const sweep=rows(l2Sweep,"validation");
  const sweepTest=rows(l2Sweep,"late2015");
  const lateZero=sweepTest.find(r=>r.alpha===0);
  const shown=sweep.filter(r=>[0,chosen.alpha,0.01].includes(r.alpha));
  $("l2-results").innerHTML=table(["α",tr("Validation RMSE","验证 RMSE"),tr("Late-2015 RMSE","后半段 RMSE")],
    shown.map(r=>[r.alpha,n(r.rmse,5),n(sweepTest.find(t=>t.alpha===r.alpha).rmse,5)]),shown.findIndex(r=>r.alpha===chosen.alpha));
  const qualifies=chosen.rmse<zero.rmse;
  $("l2-note").textContent=qualifies?
    tr("α = "+chosen.alpha+" beats zero on validation. The full sweep is available below.",
       "α = "+chosen.alpha+" 在验证集上优于零惩罚。完整扫参可在下方查看。"):
    tr("No tested positive α beat zero on validation. The cross-year run evaluates the best positive candidate.",
       "本轮没有非零档在验证上胜过零惩罚；留一年实验单独评估表现最好的非零档。");
  $("l2-all").innerHTML=table(["α",tr("Validation RMSE","验证 RMSE"),tr("Late-2015 RMSE","后半段 RMSE")],
    sweep.map(r=>[r.alpha,n(r.rmse,5),n(sweepTest.find(t=>t.alpha===r.alpha).rmse,5)]));
  const scored=sweepTest.find(r=>r.alpha===chosen.alpha);
  $("l2-note").textContent+=tr(" Late-2015 RMSE: "+n(scored.rmse)+" with the selected penalty, "+n(lateZero.rmse)+" with zero.",
      " 后半段 RMSE：入选惩罚 "+n(scored.rmse)+"，零惩罚 "+n(lateZero.rmse)+"。");
  const config=shape(chosen)+" · "+sensors(chosen.omitted)+" · α = "+chosen.alpha;
  const finalLabels=[tr("Configuration","配置"),"RMSE","MAE","R²"];
  $("final-late").innerHTML=table(finalLabels,[[config,n(scored.rmse),n(scored.mae),n(scored.r2)]]);
  const yearly=crossYear.map(r=>({...r,split:"year-"+r.split}));
  $("final-years").innerHTML=table(finalLabels,[[config,...["rmse","mae","r2"].map(k=>n(mean(yearly,k)))]]);
  const years=[...new Set(yearly.map(r=>r.split.slice(5)))];
  const groups=years.map(y=>({year:y,rmse:mean(yearly.filter(r=>r.split==="year-"+y),"rmse")}));
  const worst=groups.reduce((a,b)=>a.rmse>b.rmse?a:b);
  $("year-note").textContent=worst.year+tr(" was hardest, with mean test RMSE "," 年最难，平均测试 RMSE 为 ")+n(worst.rmse)+" mg/m³.";
  const selected=yearly.filter(r=>r.split==="year-"+$("test-year").value).sort((a,b)=>a.seed-b.seed);
  $("seed-results").innerHTML=table([tr("Seed","种子"),"RMSE","MAE","R²"],selected.map(row=>[row.seed,n(row.rmse),n(row.mae),n(row.r2)]));
}
for(const control of ["language","study-metric","test-year","training-window"]) $(control).addEventListener("change",render);
render();
