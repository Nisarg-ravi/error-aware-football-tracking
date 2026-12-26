// A football that rolls along the speed scale and, with the scroll, along the line of the eight steps.
(() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // --- the ball: a truncated icosahedron on a sphere ----------------------------------------
  const unit = (p) => { const n = Math.hypot(...p); return p.map((c) => c / n); };
  const mix = (a, b, t) => a.map((c, i) => c + (b[i] - c) * t);
  const dist = (a, b) => Math.hypot(...a.map((c, i) => c - b[i]));
  const g = (1 + Math.sqrt(5)) / 2;
  const corners = [];
  for (const s of [-1, 1]) for (const t of [-g, g]) corners.push([0, s, t], [s, t, 0], [t, 0, s]);
  const near = corners.map((a) => corners.filter((b) => Math.abs(dist(a, b) - 2) < 1e-6));

  const arc = (a, b) => [0, 0.25, 0.5, 0.75].map((t) => unit(mix(a, b, t)));
  // One black pentagon around each corner of the icosahedron, its points in order around it.
  const pentagons = corners.map((a, k) => {
    const ring = [near[k][0]];
    while (ring.length < 5) {
      ring.push(near[k].find((b) => !ring.includes(b) && Math.abs(dist(b, ring.at(-1)) - 2) < 1e-6));
    }
    const points = ring.map((b) => mix(a, b, 1 / 3));
    return points.flatMap((p, i) => arc(p, points[(i + 1) % 5]));
  });
  const seams = corners.flatMap((a, k) => near[k].filter((b) => corners.indexOf(b) > k)
    .map((b) => [...arc(mix(a, b, 1 / 3), mix(a, b, 2 / 3)), unit(mix(a, b, 2 / 3))]));

  // Draws the ball after it rolled `angle` radians to the right, or down when `down` is set.
  function drawBall(canvas, angle, down) {
    const size = canvas.clientWidth;
    if (!size) return;
    const px = Math.round(size * Math.min(devicePixelRatio || 1, 2));
    if (canvas.width !== px) canvas.width = canvas.height = px;
    const ctx = canvas.getContext("2d");
    const r = px / 2 - px * 0.02;
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    const turn = ([x, y, z]) => {
      [x, z] = [0.92 * x + 0.39 * z, 0.92 * z - 0.39 * x]; // a fixed tilt, so it never looks flat
      return down ? [x, c * y + s * z, c * z - s * y] : [c * x - s * y, s * x + c * y, z];
    };
    const line = (points) => {
      ctx.beginPath();
      points.map(turn).forEach(([x, y, z]) => {
        const k = z < 0 ? 1 / Math.hypot(x, y) : 1; // points on the far side go to the rim
        ctx.lineTo(px / 2 + r * x * k, px / 2 + r * y * k);
      });
    };
    ctx.clearRect(0, 0, px, px);
    ctx.lineWidth = px * 0.022;
    ctx.lineJoin = "round";
    ctx.strokeStyle = ctx.fillStyle = "#16211b";
    ctx.beginPath();
    ctx.arc(px / 2, px / 2, r, 0, 2 * Math.PI);
    ctx.save();
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.restore();
    ctx.stroke();
    for (const seam of seams) if (seam.some((p) => turn(p)[2] > 0)) { line(seam); ctx.stroke(); }
    for (const five of pentagons) if (five.some((p) => turn(p)[2] > 0)) { line(five); ctx.closePath(); ctx.fill(); }
  }

  // --- the title: the ball rolls to 17 km/h, then the band opens ----------------------------
  const axis = document.querySelector(".axis");
  const kick = axis.querySelector(".ball");
  const END = 17 / 30;
  function placeKick(share) {
    const x = share * axis.clientWidth;
    kick.style.transform = `translateX(${x - kick.clientWidth / 2}px)`;
    drawBall(kick, (x - END * axis.clientWidth) / (kick.clientWidth / 2), false);
  }
  let kicked = calm;
  if (calm) {
    placeKick(END);
  } else {
    axis.classList.add("closed");
    let start;
    requestAnimationFrame(function roll(now) {
      start ??= now;
      const t = Math.min((now - start) / 1800, 1);
      placeKick(END * (1 - (1 - t) ** 3));
      if (t < 1) return requestAnimationFrame(roll);
      kicked = true;
      axis.classList.remove("closed");
    });
  }

  // --- the steps: the ball follows the scroll along the line --------------------------------
  const path = document.querySelector(".path");
  const done = path.querySelector(".done");
  const ball = path.querySelector(".ball");
  const steps = [...path.querySelectorAll(".steps > li")];
  let marks = [];
  let at = 0;
  let last = null;

  function measure() {
    const spot = parseFloat(getComputedStyle(steps[0], "::before").height) / 2;
    marks = steps.map((li) => li.offsetTop + spot);
    done.style.top = `${marks[0]}px`;
    done.style.height = `${marks.at(-1) - marks[0]}px`;
  }
  const target = () => {
    const y = innerHeight * 0.45 - path.getBoundingClientRect().top;
    return Math.max(marks[0], Math.min(marks.at(-1), y));
  };
  function place() {
    const length = marks.at(-1) - marks[0];
    ball.style.transform = `translateY(${at - ball.clientHeight / 2}px)`;
    done.style.transform = `scaleY(${(at - marks[0]) / length})`;
    steps.forEach((li, i) => li.classList.toggle("reached", at >= marks[i] - 1));
    drawBall(ball, (at - marks[0]) / (ball.clientHeight / 2), true);
  }
  function follow(now) {
    const goal = target();
    const dt = last === null ? 16 : Math.min(now - last, 60);
    at += (goal - at) * (1 - Math.exp(-dt / 120));
    if (Math.abs(goal - at) < 0.3) at = goal;
    place();
    last = at === goal ? null : now;
    if (last !== null) requestAnimationFrame(follow);
  }
  const wake = () => { if (last === null) { last = performance.now(); requestAnimationFrame(follow); } };

  function layout() {
    measure();
    at = calm ? marks[0] : target();
    place();
    if (kicked) placeKick(END);
  }
  layout();
  new ResizeObserver(layout).observe(path);
  if (calm) return;
  document.documentElement.classList.add("motion");
  addEventListener("scroll", wake, { passive: true });

  // --- parts that come in once, when they are scrolled into view ----------------------------
  const seen = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add("in");
      seen.unobserve(e.target);
    }
  }, { rootMargin: "0px 0px -12% 0px" });
  document.querySelectorAll(".steps > li > *, .results > div, #about > *").forEach((el) => {
    el.classList.add("reveal");
    seen.observe(el);
  });
})();
