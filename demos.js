"use strict";

for (const card of document.querySelectorAll(".demo-card")) {
  const video = card.querySelector("video");
  const stream = card.querySelector(".demo-stream");
  const full = card.querySelector(".demo-full");
  const transcript = card.querySelector(".demo-full-transcript").textContent;
  const emissions = Array.from(card.querySelectorAll("[data-emit-at]"), (entry) => ({
    time: Number(entry.dataset.emitAt),
    text: entry.querySelector("[lang=de]").textContent,
  }));

  function showText(panel, text) {
    const target = panel.querySelector(".demo-text");
    if (target.textContent === text) return;
    target.textContent = text;
    target.hidden = !text;
    panel.querySelector(".demo-waiting").hidden = Boolean(text);
  }

  function update(time) {
    const emission = emissions.findLast((entry) => entry.time <= time);
    showText(stream, emission?.text ?? "");
    showText(full, video.ended ? transcript : "");
  }

  for (const event of ["seeking", "seeked", "timeupdate", "ended"]) {
    video.addEventListener(event, () => update(video.currentTime));
  }
  if ("requestVideoFrameCallback" in video) {
    const updateFrame = (_, frame) => {
      update(frame.mediaTime);
      video.requestVideoFrameCallback(updateFrame);
    };
    video.requestVideoFrameCallback(updateFrame);
  }
}
