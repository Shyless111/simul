"use strict";
const slider = document.getElementById("threshold");
const formatNumber = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
function showPoint() {
  const point = BRIER_RESULTS[Number(slider.value)];
  document.getElementById("alpha").textContent = String(point.alpha);
  document.getElementById("bleu").innerHTML = `${point.bleu.toFixed(2)} <small>BLEU-4</small>`;
  document.getElementById("latency").innerHTML = `${formatNumber.format(point.al)} <small>ms</small>`;
  document.getElementById("character-latency").textContent = `${formatNumber.format(point.characterAl)} ms`;
  document.getElementById("point-status").textContent = `Epoch 4 · α = ${point.alpha} · 1,176 samples`;
  slider.setAttribute("aria-valuetext", `Threshold ${point.alpha}, BLEU ${point.bleu.toFixed(2)}, token average lagging ${Math.round(point.al)} milliseconds`);
  const marker = document.getElementById("selected-point");
  marker.setAttribute("cx", 70 + (point.al - 400) / 4200 * 680);
  marker.setAttribute("cy", 310 - (point.bleu - 17) / 7 * 250);
}
slider.max = BRIER_RESULTS.length - 1;
slider.value = BRIER_RESULTS.findIndex(point => point.alpha === 0.045);
slider.disabled = false;
slider.addEventListener("input", showPoint);
showPoint();
