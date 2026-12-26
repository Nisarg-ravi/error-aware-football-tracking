// Draws the figures from data.js and links the video, the sliders and the buttons to them.
const { figures, clip, noise } = window.PAGE;
const $ = (id) => document.getElementById(id);
const TEAM = { 0: "#5abeff", 1: "#ffffff", "-1": "#ffdc00" };
const GREY = "#a5a5a5";
const config = { responsive: true, displayModeBar: false, scrollZoom: false };

for (const [id, fig] of Object.entries(figures)) Plotly.newPlot(id, fig.data, fig.layout, config);

// --- the clip -------------------------------------------------------------------------------
const video = $("video");
const players = Object.entries(clip.players);
let frame = -1;

function showFrame(next) {
  next = Math.max(0, Math.min(clip.frames - 1, next));
  if (next === frame) return;
  frame = next;
  const seen = { x: [], y: [], id: [], tip: [], colour: [] };
  for (const [id, p] of players) {
    const i = p.frame.indexOf(frame);
    if (i < 0) continue;
    seen.x.push(p.x[i]);
    seen.y.push(p.y[i]);
    seen.id.push(id);
    seen.tip.push(p.label[i] === "--" ? `ID ${id}: not measured`
      : `ID ${id}: <b>${p.label[i]} km/h</b>${p.ok[i] ? "" : ", do not trust"}`);
    seen.colour.push(p.ok[i] ? TEAM[p.team] : GREY);
  }
  Plotly.restyle("clip-pitch", {
    x: [seen.x], y: [seen.y], text: [seen.id], customdata: [seen.tip],
    marker: [{ size: 12, color: seen.colour, line: { color: "#14231a", width: 1 } }],
  }, [1]);
  const t = frame / clip.fps;
  Plotly.relayout("clip-player", { "shapes[0].x0": t, "shapes[0].x1": t });
  $("time").value = frame;
  $("time-out").textContent = `${t.toFixed(1)} s`;
}

// Runs of consecutive measured frames, so that nothing is drawn across a gap.
function runs(p) {
  const out = [];
  p.v.forEach((v, i) => {
    if (v === null || p.s[i] === null) return;
    const last = out.at(-1);
    if (last && last.at(-1) === i - 1 && p.frame[i] === p.frame[i - 1] + 1) last.push(i);
    else out.push([i]);
  });
  return out;
}

function showPlayer(id) {
  const p = clip.players[id];
  const band = { x: [], y: [] };
  const line = [true, false].map(() => ({ x: [], y: [], tip: [] }));
  for (const run of runs(p)) {
    const t = run.map((i) => p.frame[i] / clip.fps);
    band.x.push(...t, ...t.toReversed(), null);
    band.y.push(...run.map((i) => p.v[i] + p.s[i]),
      ...run.map((i) => Math.max(0, p.v[i] - p.s[i])).reverse(), null);
    run.forEach((i, k) => {
      line.forEach((l, grey) => {
        // The grey line also takes the point before and after, so that the two lines meet.
        const near = [i, run[k - 1], run[k + 1]].some((j) => j !== undefined && !p.ok[j]);
        l.x.push(t[k]);
        l.y.push((grey ? near : p.ok[i]) ? p.v[i] : null);
        l.tip.push(`${p.label[i]} km/h`);
      });
    });
    line.forEach((l) => { l.x.push(null); l.y.push(null); l.tip.push(""); });
  }
  Plotly.restyle("clip-player", { x: [band.x], y: [band.y] }, [0]);
  Plotly.restyle("clip-player", {
    x: line.map((l) => l.x), y: line.map((l) => l.y), customdata: line.map((l) => l.tip),
  }, [1, 2]);
  $("player").value = id;
}

const measured = (p) => p.v.filter((v) => v !== null).length;
for (const [id, p] of players) if (measured(p) >= 25) $("player").add(new Option(`ID ${id}`, id));

$("player").addEventListener("change", (e) => showPlayer(e.target.value));
$("clip-pitch").on("plotly_click", (e) => {
  const id = e.points[0].text;
  if ([...$("player").options].some((o) => o.value === id)) showPlayer(id);
});
$("time").addEventListener("input", (e) => {
  video.pause();
  video.currentTime = (Number(e.target.value) + 0.5) / clip.fps;
  showFrame(Number(e.target.value));
});
video.addEventListener("seeked", () => {
  if (video.paused) showFrame(Math.floor(video.currentTime * clip.fps + 1e-6));
});
video.addEventListener("play", function follow() {
  showFrame(Math.floor(video.currentTime * clip.fps + 1e-6));
  if (!video.paused && !video.ended) requestAnimationFrame(follow);
});
showFrame(100);
showPlayer("15");

// --- buttons and the noise slider -----------------------------------------------------------
function choice(group, onPick) {
  const buttons = [...$(group).querySelectorAll("button")];
  buttons.forEach((b) => b.addEventListener("click", () => {
    buttons.forEach((o) => o.setAttribute("aria-pressed", o === b));
    onPick(b.dataset);
  }));
}

choice("map-choice", ({ trace }) => {
  Plotly.restyle("error-map", { visible: [trace === "0", trace === "1"] }, [0, 1]);
});

const NAMES = { 0: "new in every frame", 0.9: "drifting slowly", 1: "one fixed mistake" };
let rho = "0.9";

function showNoise() {
  const px = Number($("sigma").value);
  const z = noise.speed[rho].map((v) => (v * px) / noise.sigma_px);
  const sorted = z.toSorted((a, b) => a - b);
  const half = sorted.length / 2;
  const median = (sorted[Math.floor(half - 0.5)] + sorted[Math.floor(half)]) / 2;
  Plotly.restyle("noise-map", { z: [z] }, [0]);
  Plotly.relayout("noise-lines", { "shapes[0].x0": px, "shapes[0].x1": px });
  $("sigma-out").textContent = `${px} px`;
  $("noise-text").textContent = `${px} px of noise, ${NAMES[rho]}: the formula gives a median speed error of `
    + `${median.toFixed(2)} km/h over the visible pitch.`;
}

choice("rho-choice", (d) => { rho = d.rho; showNoise(); });
$("sigma").addEventListener("input", showNoise);
showNoise();
