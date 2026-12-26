(() => {
  const box = document.querySelector(".showcase");
  const find = selector => box.querySelector(selector);
  const video = find("video");
  const canvas = find("canvas");
  const ctx = canvas.getContext("2d");
  const overlay = find(".pose-switch");
  const play = find(".play-clip");
  const speed = find(".speed");
  const words = find(".spoken");
  const slider = find("input");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clips = [1,4].map(id => {
    const card = document.querySelector("#how2sign-demos .demo-card:nth-child("+id+")");
    const source = card.querySelector("video");
    const events = [...card.querySelectorAll("[data-emit-at]")].map(item => ({
      time: Number(item.dataset.emitAt), text:item.querySelector("span[lang]").textContent
    }));
    return {id, source, events};
  });
  // Recorded WRITE events for the additional How2Sign clip, in source frames.
  const updates = [
    [15, "Watch our"],
    [30, " next"],
    [45, " segment"],
    [60, " and"],
    [75, " I'll show you what"],
    [120, " we're going to have"],
    [129, " to make one of these."]
  ];
  let transcript = "";
  clips.push({
    id: "next",
    source: {src: new URL("assets/demos/how2sign/next-segment.mp4", document.baseURI).href, width:426, height:552},
    events: updates.map(([end, addition]) => {
      transcript += addition;
      return {time:end / 24, text:transcript};
    })
  });
  const bounds = box.getBoundingClientRect();
  let visible = bounds.top < innerHeight && bounds.bottom > 0;
  let index = 0, last = -2, frame = -1, timer;
  let automatic = false, rate = 1, pose = typeof handMotion !== "undefined";
  overlay.hidden = !pose || !ctx;

  // Match each 24 FPS video frame to its RTMLib wrist and finger landmarks.
  function draw(t, force = false, presented = false) {
    const {source, id} = clips[index];
    if (!ctx || video.readyState < 2 || video.seeking || video.currentSrc !== source.src) return;
    // Presentation timestamps are frame boundaries. The playback clock can be mid-frame.
    const k = presented ? Math.round(t * 24) : Math.floor(t * 24 + 0.0001);
    if (k === frame && !force) return;
    frame = k;
    const {width:w, height:h} = canvas;
    // Present the decoded image and joints atomically. Never read cross-origin pixels.
    ctx.drawImage(video,0,0,w,h);
    video.style.opacity = 0;
    if (!pose) return;
    const track = handMotion[id];
    const points = track[Math.min(k,track.length-1)];
    for (const start of [0,21]) {
      ctx.strokeStyle = start ? "#8efbff" : "#c2b5ff";
      ctx.lineWidth = 2.2;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let j=1;j<=20;j++) {
        const a = points[start + (j%4 === 1 ? 0 : j-1)], b = points[start+j];
        if (Math.min(a[2],b[2]) < 55) continue;
        ctx.moveTo(w*a[0]/1000,h*a[1]/1000);
        ctx.lineTo(w*b[0]/1000,h*b[1]/1000);
      }
      ctx.stroke();
      ctx.fillStyle = "#fff";
      for (let j=0;j<=20;j++) {
        const [x,y,c] = points[start+j];
        if (c < 55) continue;
        ctx.beginPath();
        ctx.arc(w*x/1000,h*y/1000,j%4 === 0 ? 4 : 2.4,0,Math.PI*2);
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  function render(t) {
    const {events} = clips[index];
    const duration = events.at(-1).time;
    const n = events.findLastIndex(ev => ev.time <= t + 0.0005);
    slider.value = Math.min(t,duration);
    find(".rail").style.setProperty("--progress", Math.min(t/duration,1)*100+"%");
    find("time").textContent = t.toFixed(2)+"s";
    if (n === last) return;
    last = n;
    words.classList.toggle("waiting",n < 0);
    let previous = n > 0 ? events[n-1].text : "";
    if (n > 1 && events[n].text.slice(previous.length) === ".") previous = events[n-2].text;
    const fresh = document.createElement("strong");
    fresh.textContent = n < 0 ? "" : events[n].text.slice(previous.length);
    words.replaceChildren(n < 0 ? "Watching the signer…" : previous, fresh);
    const label = document.createElement("b");
    label.textContent = n < 0 ? "READ" : "WRITE";
    find(".phase").replaceChildren(label,n < 0 ? "Observing input" : "at "+events[n].time+" s");
    find(".markers").childNodes.forEach((el,i) => el.classList.toggle("past",i<=n));
  }

  function button(playing) {
    play.classList.toggle("playing",playing);
    play.title = playing ? "Pause clip" : video.ended ? "Replay clip" : "Play clip";
    play.setAttribute("aria-label",play.title);
  }
  function start() {
    clearTimeout(timer);
    timer = undefined;
    if (video.ended) video.currentTime = 0;
    video.playbackRate = rate;
    video.play().catch(error => {
      if (error.name !== "AbortError") { automatic = false; button(false); }
    });
  }
  function loadClip(i) {
    clearTimeout(timer);
    timer = undefined;
    index = (i+clips.length)%clips.length;
    const {source,events} = clips[index];
    words.classList.toggle("long-clip", clips[index].id === "next");
    last = -2;
    frame = -1;
    video.style.opacity = 1;
    canvas.style.filter = video.style.filter;
    canvas.width = source.width;
    canvas.height = source.height;
    video.removeAttribute("poster");
    if (video.src !== source.src) {
      video.autoplay = false;
      video.src = source.src;
    }
    video.preload = "auto";
    slider.max = events.at(-1).time;
    find("time:last-of-type").textContent = events.at(-1).time.toFixed(2)+"s";
    find(".position").textContent = "0"+(index+1)+" / 03";
    find(".markers").replaceChildren(...events.map(evt=>{
      const dot = document.createElement("i");
      dot.style.left = 100*evt.time/slider.max+"%";
      return dot;
    }));
    render(video.currentTime);
    if (video.readyState >= 2) draw(video.currentTime,true);
    button(!video.paused);
    if (automatic && visible && !document.hidden) start();
  }
  function toggle() {
    automatic = video.paused;
    if (automatic) start();
    else video.pause();
  }
  play.onclick = toggle;
  find(".sign-view").onclick = e => { if (!overlay.contains(e.target)) toggle(); };
  overlay.onclick = () => {
    pose = !pose;
    overlay.setAttribute("aria-pressed",String(pose));
    draw(video.currentTime,true);
  };
  speed.onclick = () => {
    rate = rate === 1 ? .5 : rate === .5 ? .75 : 1;
    speed.textContent = rate+"×";
    video.playbackRate = rate;
  };
  find(".chooser button").onclick = () => loadClip(index-1);
  find(".chooser button:last-child").onclick = () => loadClip(index+1);
  function seek(value) {
    clearTimeout(timer);
    timer = undefined;
    automatic = false;
    video.pause();
    const duration = Number.isFinite(video.duration) && video.duration > 0
      ? video.duration : clips[index].events.at(-1).time;
    const time = Math.max(0, Math.min(Number(value) || 0, duration));
    slider.value = time;
    if (video.readyState > 0) video.currentTime = time;
    render(time);
    if (video.readyState >= 2) draw(time, true);
  }
  slider.oninput = () => seek(slider.value);
  slider.onchange = () => seek(slider.value);
  video.onplay = () => button(true);
  video.onpause = () => button(false);
  video.onended = () => {
    render(clips[index].events.at(-1).time);
    button(false);
    if (reduced) automatic = false;
    if (automatic) timer = setTimeout(()=>loadClip(index+1),2000);
  };
  video.onloadeddata = video.onseeked = () => {
    draw(video.currentTime,true);
    render(video.currentTime);
  };
  video.onerror = () => {
    words.textContent = "Video unavailable";
    find(".phase").textContent = "Try the next clip";
  };
  if (video.requestVideoFrameCallback) {
    const update = (_,meta) => {
      if (!video.ended && !video.seeking) { draw(meta.mediaTime,false,true); render(meta.mediaTime); }
      video.requestVideoFrameCallback(update);
    };
    video.requestVideoFrameCallback(update);
  } else {
    const refresh = () => {
      draw(video.currentTime);
      render(video.currentTime);
      if (!video.paused) requestAnimationFrame(refresh);
    };
    video.addEventListener("playing", refresh);
  }
  function visibility() {
    if (!visible || document.hidden) { clearTimeout(timer); timer = undefined; video.pause(); }
    else if (automatic && video.paused && !timer) start();
  }
  // Keep the first clip paused until the visitor presses play.
  video.muted = true;
  loadClip(0);
  if (!visible || document.hidden) video.pause();
  document.addEventListener("visibilitychange",visibility);
  new IntersectionObserver(([entry])=>{
    visible = entry.isIntersecting;
    visibility();
  }).observe(box);
})();
