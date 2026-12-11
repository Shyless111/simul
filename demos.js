"use strict";

for (const card of document.querySelectorAll(".demo-card")) {
  const video = card.querySelector("video");
  const stream = card.querySelector(".demo-stream");
  const target = stream.querySelector(".demo-text");
  const waiting = stream.querySelector(".demo-waiting");
  const emissions = Array.from(card.querySelectorAll("[data-emit-at]"), (entry) => ({
    time: Number(entry.dataset.emitAt),
    text: entry.querySelector("span[lang]").textContent,
  }));

  function update() {
    const emission = emissions.findLast((entry) => entry.time <= video.currentTime);
    const text = emission?.text ?? "";
    if (target.textContent === text) return;
    target.textContent = text;
    target.hidden = !text;
    waiting.hidden = Boolean(text);
    stream.scrollTop = stream.scrollHeight;
  }

  for (const event of ["seeking", "seeked", "timeupdate", "ended"]) {
    video.addEventListener(event, update);
  }
  if ("requestVideoFrameCallback" in video) {
    const updateFrame = () => {
      update();
      video.requestVideoFrameCallback(updateFrame);
    };
    video.requestVideoFrameCallback(updateFrame);
  }
}
