// 3D map with a freehand lasso (ports the FiftyOne live_3d.html technique):
// project every point through Plotly's camera matrices, ray-cast
// point-in-polygon, and send the selected ids back to Streamlit.
import Plotly from "plotly.js-dist-min";
import { Streamlit } from "streamlit-component-lib";

let POINTS = [];
let lassoMode = false;
let lassoPoints = [];
let svg, path, tip, btn, gd;

function mat4mulVec4(m, v) {
  return [
    m[0]*v[0] + m[4]*v[1] + m[8]*v[2]  + m[12]*v[3],
    m[1]*v[0] + m[5]*v[1] + m[9]*v[2]  + m[13]*v[3],
    m[2]*v[0] + m[6]*v[1] + m[10]*v[2] + m[14]*v[3],
    m[3]*v[0] + m[7]*v[1] + m[11]*v[2] + m[15]*v[3],
  ];
}

function getProjectionContext() {
  const fl = gd && gd._fullLayout;
  if (!fl || !fl.scene || !fl.scene._scene) return null;
  const scene = fl.scene._scene, glplot = scene.glplot;
  if (!glplot || !glplot.cameraParams) return null;
  const cp = glplot.cameraParams;
  if (!cp.view || !cp.projection || !cp.model) return null;
  const canvas = glplot.gl && glplot.gl.canvas;
  if (!canvas) return null;
  return { cp, dataScale: scene.dataScale || [1, 1, 1], axes: fl.scene,
           cRect: canvas.getBoundingClientRect(), sRect: svg.getBoundingClientRect() };
}

function projectToScreen(ctx, px, py, pz) {
  const ds = ctx.dataScale, ax = ctx.axes;
  const x = ax.xaxis.d2l(px) * ds[0];
  const y = ax.yaxis.d2l(py) * ds[1];
  const z = ax.zaxis.d2l(pz) * ds[2];
  let v = mat4mulVec4(ctx.cp.model, [x, y, z, 1.0]);
  v = mat4mulVec4(ctx.cp.view, v);
  const viewZ = v[2];
  v = mat4mulVec4(ctx.cp.projection, v);
  const w = v[3];
  if (!isFinite(w) || Math.abs(w) < 1e-9 || w < 0) return null;
  const ndcX = v[0] / w, ndcY = v[1] / w;
  if (ndcX < -1.2 || ndcX > 1.2 || ndcY < -1.2 || ndcY > 1.2) return null;
  const cx = (0.5 + 0.5 * ndcX) * ctx.cRect.width;
  const cy = (0.5 - 0.5 * ndcY) * ctx.cRect.height;
  return { x: ctx.cRect.left + cx - ctx.sRect.left,
           y: ctx.cRect.top + cy - ctx.sRect.top, depth: -viewZ };
}

function pointInPoly(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
    if ((yi > py) !== (yj > py) &&
        px < (xj - xi) * (py - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function svgLocal(e) {
  const r = svg.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

function finishLasso() {
  if (lassoPoints.length < 3) return;
  const ctx = getProjectionContext();
  if (!ctx) return;
  const ids = [];
  for (const p of POINTS) {
    const sc = projectToScreen(ctx, p.x, p.y, p.z);
    if (sc && pointInPoly(sc.x, sc.y, lassoPoints)) ids.push(p.id);
  }
  Streamlit.setComponentValue(ids);
  lassoPoints = [];
  path.setAttribute("d", "");
}

function toggleLasso() {
  lassoMode = !lassoMode;
  btn.classList.toggle("active", lassoMode);
  svg.classList.toggle("active", lassoMode);
  svg.style.display = lassoMode ? "block" : "none";
  tip.style.display = lassoMode ? "block" : "none";
}

function render(args) {
  POINTS = args.points || [];
  const colors = args.colors || [];
  gd = document.getElementById("plot");
  svg = document.getElementById("lasso-svg");
  path = document.getElementById("lasso-path");
  tip = document.getElementById("lasso-tip");
  btn = document.getElementById("btn-lasso");
  if (!gd) return;
  const data = [{
    type: "scatter3d", mode: "markers",
    x: POINTS.map(p => p.x), y: POINTS.map(p => p.y), z: POINTS.map(p => p.z),
    marker: { size: 4, color: colors, opacity: 0.85 },
    text: POINTS.map(p => `${p.id} | c${p.cluster}`),
    hovertemplate: "%{text}<extra></extra>",
  }];
  Plotly.react(gd, data, {
    margin: { l: 0, r: 0, t: 10, b: 0 },
    scene: { xaxis: { visible: true }, yaxis: { visible: true }, zaxis: { visible: true } },
  }, { responsive: true });
}

function boot() {
  // The elements exist in index.html; fetch them here (render() refreshes
  // them on every render args).
  gd = document.getElementById("plot");
  svg = document.getElementById("lasso-svg");
  path = document.getElementById("lasso-path");
  tip = document.getElementById("lasso-tip");
  btn = document.getElementById("btn-lasso");
  svg.addEventListener("mousedown", e => {
    if (!lassoMode || e.button !== 0) return;
    lassoPoints = [svgLocal(e)];
    path.setAttribute("d", `M${lassoPoints[0].x},${lassoPoints[0].y}`);
    e.preventDefault(); e.stopPropagation();
  });
  window.addEventListener("mousemove", e => {
    if (!lassoMode || lassoPoints.length === 0) return;
    lassoPoints.push(svgLocal(e));
    path.setAttribute("d", "M" + lassoPoints.map(q => `${q.x},${q.y}`).join("L") + "Z");
  });
  window.addEventListener("mouseup", () => { if (lassoMode && lassoPoints.length) finishLasso(); });
  btn.addEventListener("click", toggleLasso);
}

Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, e => render(e.detail.args));
boot();
Streamlit.setComponentReady();
Streamlit.setFrameHeight(620);
