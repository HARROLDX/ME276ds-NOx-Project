"use strict";
const languageControl = document.getElementById("language");
languageControl.value = new URLSearchParams(location.search).get("lang") === "zh" ? "zh" : "en";
function setLanguage() {
  const zh = languageControl.value === "zh";
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.title = (zh ? "燃气轮机 NOₓ 排放预测" : "Gas turbine NOₓ prediction")+" · 276ds-group3";
}
languageControl.addEventListener("change", setLanguage);
setLanguage();
