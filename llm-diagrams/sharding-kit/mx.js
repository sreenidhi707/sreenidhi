/* Matrix kit for the sharding explainers. Plain script, exposes window.MX.
   Every product Y = X · W is drawn the same way: X on the left, W on top, Y where they meet.
   Fill tokens: a number g = GPU g (var(--r<g>)), 'n' = same on every GPU, 'e' = empty / not here, or any CSS colour. */
(() => {
'use strict';
const NS = 'http://www.w3.org/2000/svg';
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
  kids.flat().forEach(c => c != null && e.append(c)); return e;
};
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const k in attrs) {
    if (attrs[k] == null) continue;
    if (k === 'class') e.className = attrs[k]; else if (k === 'html') e.innerHTML = attrs[k];
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]); else e.setAttribute(k, attrs[k]);
  }
  kids.flat().forEach(c => c != null && e.append(c)); return e;
};
const GPU = g => `var(--r${g})`;
const color = f => f === 'n' ? 'var(--neutral-f)' : f === 'e' ? 'var(--empty-f)' : typeof f === 'number' ? GPU(f) : f;

// one hidden <svg> holds the arrow markers for every figure on the page
const defs = s('svg', { width: 0, height: 0, style: 'position:absolute;width:0;height:0', 'aria-hidden': 'true' },
  s('defs', {},
    s('marker', { id: 'mx-arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, s('path', { d: 'M0 0 L10 5 L0 10 z', style: 'fill:var(--muted)' })),
    s('marker', { id: 'mx-arr-ink', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, s('path', { d: 'M0 0 L10 5 L0 10 z', style: 'fill:var(--ink)' }))));
document.body.prepend(defs);

function txt(p, x, y, str, o = {}) {
  const t = s('text', {
    x, y, 'text-anchor': o.anchor || 'start', class: o.cls,
    style: `font-size:${o.size || 12}px;font-family:${o.sans ? 'var(--sans)' : 'var(--mono)'};fill:${o.fill || (o.muted ? 'var(--muted)' : 'var(--ink)')};` +
      `${o.weight ? 'font-weight:' + o.weight + ';' : ''}${o.op != null ? 'opacity:' + o.op + ';' : ''}` +
      `${o.halo ? 'paint-order:stroke;stroke:var(--panel);stroke-width:3.5px;stroke-linejoin:round;' : ''}pointer-events:none`,
  });
  t.textContent = str; p.append(t); return t;
}
const line = (p, x1, y1, x2, y2, style) => { const l = s('line', { x1, y1, x2, y2, style }); p.append(l); return l; };

/* A block matrix: rows x cols blocks, each filled by fill(r, c).
   o: x, y, w, h, rows, cols, fill, dim(r,c) -> faded, pale(r,c)|bool -> half strength (partial sums), id (click target), tag (hover target) */
function mat(p, o) {
  const { x, y, w } = o, H = o.h, R = o.rows || 1, C = o.cols || 1, gp = o.gap ?? 1.2;
  const cw = (w - (C - 1) * gp) / C, ch = (H - (R - 1) * gp) / R, rx = Math.min(1.5, cw / 4, ch / 4);
  const g = s('g', { 'data-id': o.id, style: o.id ? 'cursor:pointer' : null });
  g.append(s('rect', { x, y, width: w, height: H, style: 'fill:var(--panel)' }));
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const f = o.fill ? o.fill(r, c) : 'n';
    if (f == null) continue;
    const dim = o.dim && o.dim(r, c), pale = typeof o.pale === 'function' ? o.pale(r, c) : o.pale;
    const op = dim ? (o.dimOp ?? .15) : pale ? .45 : 1;
    g.append(s('rect', { x: x + c * (cw + gp), y: y + r * (ch + gp), width: cw, height: ch, rx, 'data-m': o.tag, 'data-r': o.tag ? r : null, 'data-c': o.tag ? c : null, style: `fill:${color(f)};fill-opacity:${op}` }));
  }
  g.append(s('rect', { x: x - 1.5, y: y - 1.5, width: w + 3, height: H + 3, rx: 3, style: `fill:none;stroke:var(--ink);stroke-width:${o.stroke || 1.2};${o.frameOp != null ? 'opacity:' + o.frameOp : ''};pointer-events:none` }));
  p.append(g);
  const cell = (r, c) => ({ x: x + c * (cw + gp), y: y + r * (ch + gp), w: cw, h: ch });
  return { x, y, w, h: H, r: x + w, b: y + H, cx: x + w / 2, cy: y + H / 2, cw, ch, gp, R, C, cell, g };
}

/* Outline a rectangular run of blocks [r0..r1] x [c0..c1] of matrix m */
function outline(p, m, r0, c0, r1, c1, o = {}) {
  const a = m.cell(r0, c0), b = m.cell(r1, c1), pad = o.pad ?? 1.6;
  p.append(s('rect', { x: a.x - pad, y: a.y - pad, width: b.x + b.w - a.x + 2 * pad, height: b.y + b.h - a.y + 2 * pad, rx: 2.5, style: `fill:none;stroke:${o.color || 'var(--ink)'};stroke-width:${o.w || 2.2};pointer-events:none;${o.dash ? 'stroke-dasharray:4 3;' : ''}` }));
}

/* A stack of n sheets (a batch axis, e.g. attention heads). order lists sheet ids front to back; back sheets step up and right.
   o: like mat plus order, sheet(id) -> fill token of the back sheets, fill(id, r, c) for the front sheet, dim(id) */
function stack(p, o) {
  const off = o.off ?? 6, order = o.order, g = s('g', { 'data-id': o.id, style: o.id ? 'cursor:pointer' : null });
  p.append(g);
  for (let d = order.length - 1; d >= 1; d--) {
    const id = order[d], dim = o.dim && o.dim(id);
    g.append(s('rect', { x: o.x + d * off, y: o.y - d * off, width: o.w, height: o.h, rx: 2, style: `fill:${color(o.sheet(id))};fill-opacity:${dim ? .13 : .9};stroke:var(--ink);stroke-width:.8;stroke-opacity:${dim ? .25 : .7}` }));
  }
  const front = order[0], fd = o.dim && o.dim(front);
  const m = mat(g, { ...o, id: null, fill: (r, c) => o.fill(front, r, c), dim: fd ? () => true : null });
  m.depth = (order.length - 1) * off; m.top = o.y - m.depth; m.right = m.r + m.depth;
  return m;
}

/* The cut lines of a weight: axis 'col' = vertical lines (column cut), 'row' = horizontal lines (row cut) */
function cuts(p, m, axis, n, o = {}) {
  const ext = o.ext ?? 14, st = `stroke:var(--ink);stroke-width:${o.w || 2.4};stroke-dasharray:6 4;stroke-linecap:butt;pointer-events:none`;
  for (let k = 1; k < n; k++) {
    if (axis === 'col') { const X = m.x + k * (m.w + m.gp) / n - m.gp / 2; line(p, X, m.y - (o.extT ?? ext), X, m.b + (o.extB ?? ext), st); }
    else { const Y = m.y + k * (m.h + m.gp) / n - m.gp / 2; line(p, m.x - (o.extL ?? ext), Y, m.r + ext, Y, st); }
  }
}

/* Mark the contracted (summed) dimension: top edge of the left operand, left edge of each operand above */
function contract(p, left, tops, label, o = {}) {
  const st = 'stroke:var(--k);stroke-width:3.2;stroke-linecap:round;pointer-events:none';
  line(p, left.x, left.y - 6, left.r, left.y - 6, st);
  tops.forEach(t => line(p, t.x - 6, t.y, t.x - 6, t.b, st));
  if (!label) return;
  if (o.at === 'corner') txt(p, left.x - 6, left.y - 2, label, { anchor: 'end', size: 11, fill: 'var(--k)', weight: 700, halo: 1 });
  else txt(p, tops[0].x - 11, tops[0].y + 12, label, { anchor: 'end', size: 11, fill: 'var(--k)', weight: 700, halo: 1 });
}

function arrow(p, pts, o = {}) {
  const path = s('path', {
    d: pts.map((q, i) => (i ? 'L' : 'M') + q[0] + ' ' + q[1]).join(' '),
    'marker-end': o.head === false ? null : `url(#mx-arr${o.ink ? '-ink' : ''})`,
    style: `fill:none;stroke:${o.color || (o.ink ? 'var(--ink)' : 'var(--muted)')};stroke-width:${o.w || 1.6};stroke-linejoin:round;${o.dash ? 'stroke-dasharray:5 4;' : ''}${o.op != null ? 'opacity:' + o.op + ';' : ''}pointer-events:none`,
  });
  p.append(path); return path;
}

/* A dark rounded label: collectives and cut badges. lines[0] is bold. Returns its box. */
function pill(p, cx, cy, lines, o = {}) {
  const fs = o.size || 12.5, w = Math.max(...lines.map(l => l.length)) * fs * .6 + 24, H = lines.length * (fs + 4.5) + 11;
  const g = s('g', { 'data-id': o.id, style: o.id ? 'cursor:pointer' : null });
  g.append(s('rect', { x: cx - w / 2, y: cy - H / 2, width: w, height: H, rx: Math.min(10, H / 2), style: `fill:${o.fill || 'var(--ink)'};${o.op != null ? 'opacity:' + o.op : ''}` }));
  p.append(g);
  lines.forEach((l, i) => txt(g, cx, cy - H / 2 + 5.5 + (i + 1) * (fs + 4.5) - 4.5, l, { anchor: 'middle', size: fs, weight: i ? 500 : 700, fill: o.ink || 'var(--panel)', op: o.op }));
  return { x: cx - w / 2, y: cy - H / 2, w, h: H, r: cx + w / 2, b: cy + H / 2 };
}

/* Pan / zoom surface. onPick(id|null) fires on a click that did not drag; id comes from the nearest data-id. */
function canvas(view, o = {}) {
  const svg = s('svg', { style: 'width:100%;height:100%;display:block' }), world = s('g');
  svg.append(world); view.append(svg);
  let T = { x: 0, y: 0, k: 1 }, W = 1000, H = 600, touched = false, anim = 0, drag = null;
  const apply = () => world.setAttribute('transform', `translate(${T.x} ${T.y}) scale(${T.k})`);
  const boxT = (x, y, w, hh) => { const vw = view.clientWidth, vh = view.clientHeight, k = Math.min(vw / w, vh / hh) * .96; return { k, x: (vw - w * k) / 2 - x * k, y: (vh - hh * k) / 2 - y * k }; };
  function fit() { cancelAnimationFrame(anim); T = boxT(0, 0, W, H); touched = false; apply(); }
  function fly(b) {
    cancelAnimationFrame(anim); touched = true;
    const to = boxT(b.x, b.y, b.w, b.h);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches || document.hidden) { T = to; return apply(); }
    const a = { ...T }, t0 = performance.now();
    const tick = now => { const u = Math.min(1, (now - t0) / 500), e = 1 - (1 - u) ** 3; for (const q of ['x', 'y', 'k']) T[q] = a[q] + (to[q] - a[q]) * e; apply(); if (u < 1) anim = requestAnimationFrame(tick); };
    anim = requestAnimationFrame(tick);
  }
  function zoom(f, cx, cy) { cancelAnimationFrame(anim); touched = true; const k = Math.max(.08, Math.min(5, T.k * f)); f = k / T.k; T.x = cx - (cx - T.x) * f; T.y = cy - (cy - T.y) * f; T.k = k; apply(); }
  view.addEventListener('pointerdown', e => { if (e.button) return; cancelAnimationFrame(anim); drag = { x: e.clientX, y: e.clientY, tx: T.x, ty: T.y, moved: false }; view.setPointerCapture(e.pointerId); view.classList.add('dragging'); });
  view.addEventListener('pointermove', e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = touched = true; if (drag.moved) { T.x = drag.tx + dx; T.y = drag.ty + dy; apply(); } });
  const end = () => { drag = null; view.classList.remove('dragging'); };
  view.addEventListener('pointercancel', end);
  view.addEventListener('pointerup', e => {
    if (!drag) return; const moved = drag.moved; end();
    if (!moved && o.onPick) { const hit = document.elementsFromPoint(e.clientX, e.clientY).map(n => n.closest && n.closest('[data-id]')).find(n => n && view.contains(n)); o.onPick(hit ? hit.dataset.id : null); }
  });
  view.addEventListener('wheel', e => { e.preventDefault(); const bb = view.getBoundingClientRect(); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .0018)), e.clientX - bb.left, e.clientY - bb.top); }, { passive: false });
  let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (!touched) fit(); }, 150); });
  return {
    svg, world, fit, fly,
    size(w, hh) { W = w; H = hh; },
    zoomBy: f => zoom(f, view.clientWidth / 2, view.clientHeight / 2),
    get touched() { return touched; },
  };
}

/* Segmented control. opts: [[value, label], ...] */
function seg(host, opts, val, cb) {
  host.classList.add('seg'); host.innerHTML = '';
  opts.forEach(([v, l]) => {
    const b = h('button', { type: 'button', 'aria-pressed': String(v === val) }, String(l)); if (v === val) b.classList.add('on');
    b.onclick = () => { [...host.children].forEach(c => { c.classList.remove('on'); c.setAttribute('aria-pressed', 'false'); }); b.classList.add('on'); b.setAttribute('aria-pressed', 'true'); cb(v); };
    host.append(b);
  });
}

window.MX = { s, h, txt, line, mat, outline, stack, cuts, contract, arrow, pill, canvas, seg, GPU, color };
})();
