/* DeepSeek-V3 inference explorer: diagram engine, side panel, walkthrough, controls, URL state. */
(function () {
  'use strict';
  const M = window.DSV3, G = window.DSV3_GRAPH, LABS = window.DSV3_LABS || {};
  const C = M.C, F = M.fmt, HW = M.HW;
  const $ = s => document.querySelector(s);
  const SVGNS = 'http://www.w3.org/2000/svg';
  const DIAG = ['overview', 'dense', 'moe'];
  const TABS = ['overview', 'dense', 'moe', 'router', 'attention', 'memory', 'params', 'guide'];
  const TOOLBAR_TABS = ['overview', 'dense', 'moe', 'attention', 'memory'];
  const KIND = {
    gemm: 'FP8 weight GEMM', g16: 'bf16 weight matmul', op: 'norm · reshape · elementwise', mm: 'activation × activation',
    mem: 'KV cache', route: 'routing', comm: 'dispatch / combine', io: 'tensor', stack: 'layer stack', plus: 'residual add',
    group: 'block', view: 'view',
  };
  const DENSE_FFN = ['w1', 'w3', 'act', 'w2'];
  const MOE_FFN = ['v0', 'R', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 's1', 's3', 'sact', 's2', 'F'];

  const state = { tab: 'overview', mode: 'decode', B: 1, L: 4096, variant: 'absorbed', numeric: false, flow: true, sel: null };
  const ctx = () => {
    const S = state.mode === 'decode' ? 1 : state.L;
    return { B: state.B, S, L: state.L, T: state.B * S, mode: state.mode, variant: state.variant };
  };
  const tpl = s => M.tpl(s, ctx(), state.numeric);

  // ===================================================================== URL state
  function readHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    if (TABS.includes(h.get('tab'))) state.tab = h.get('tab');
    if (h.get('mode') === 'prefill') state.mode = 'prefill';
    const B = +h.get('B'); if (B >= 1) state.B = Math.min(4096, Math.round(B));
    const L = +h.get('L'); if (L >= 1) state.L = Math.min(C.maxPos, Math.round(L));
    state.variant = h.get('kernel') === 'materialised' ? 'materialised' : (h.get('kernel') === 'absorbed' ? 'absorbed' : (state.mode === 'prefill' ? 'materialised' : 'absorbed'));
    if (h.get('shapes') === 'num') state.numeric = true;
    if (h.get('flow') === '0') state.flow = false;
    if (h.get('node')) state.sel = h.get('node');
  }
  function writeHash() {
    const h = new URLSearchParams();
    h.set('tab', state.tab);
    if (state.mode !== 'decode') h.set('mode', state.mode);
    if (state.B !== 1) h.set('B', state.B);
    if (state.L !== 4096) h.set('L', state.L);
    if (state.variant !== (state.mode === 'prefill' ? 'materialised' : 'absorbed')) h.set('kernel', state.variant);
    if (state.numeric) h.set('shapes', 'num');
    if (!state.flow) h.set('flow', '0');
    if (state.sel && DIAG.includes(state.tab)) h.set('node', state.sel);
    try { history.replaceState(null, '', '#' + h.toString()); } catch (e) { /* file:// in some browsers */ }
  }

  // ===================================================================== geometry
  function endpoints(e, nodes) {
    const a = nodes[e.from], b = nodes[e.to];
    const f = e.f || [0.5, 1], t = e.t || [0.5, 0];
    const s = [e.fa != null ? e.fa : a.x + f[0] * a.w, a.y + f[1] * a.h];
    const d = [e.ta != null ? e.ta : b.x + t[0] * b.w, b.y + t[1] * b.h];
    return { s, d, f, t };
  }
  function route(e, nodes) {
    const { s, d, f, t } = endpoints(e, nodes);
    const raw = [s].concat(e.pts || [], [d]);
    const vOut = f[1] === 0 || f[1] === 1, vIn = t[1] === 0 || t[1] === 1;
    const out = [raw[0]];
    for (let i = 1; i < raw.length; i++) {
      const p = out[out.length - 1], q = raw[i];
      if (Math.abs(p[0] - q[0]) > 0.5 && Math.abs(p[1] - q[1]) > 0.5) {
        const first = i === 1, last = i === raw.length - 1;
        if (first && last) {
          if (vOut && vIn) { const my = (p[1] + q[1]) / 2; out.push([p[0], my], [q[0], my]); }
          else if (vOut) out.push([p[0], q[1]]);
          else if (vIn) out.push([q[0], p[1]]);
          else { const mx = (p[0] + q[0]) / 2; out.push([mx, p[1]], [mx, q[1]]); }
        } else if (first) out.push(vOut ? [p[0], q[1]] : [q[0], p[1]]);
        else if (last) out.push(vIn ? [q[0], p[1]] : [p[0], q[1]]);
        else out.push([p[0], q[1]]);
      }
      out.push(q);
    }
    return out.filter((p, i) => i === 0 || Math.abs(p[0] - out[i - 1][0]) > 0.01 || Math.abs(p[1] - out[i - 1][1]) > 0.01);
  }
  function pathD(pts, r) {
    r = r || 8;
    let d = 'M' + pts[0][0] + ',' + pts[0][1];
    for (let i = 1; i < pts.length - 1; i++) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], [x2, y2] = pts[i + 1];
      const l1 = Math.hypot(x1 - x0, y1 - y0), l2 = Math.hypot(x2 - x1, y2 - y1);
      if (l1 < 1 || l2 < 1) { d += ' L' + x1 + ',' + y1; continue; }
      const rr = Math.min(r, l1 / 2, l2 / 2);
      const ax = x1 - (x1 - x0) / l1 * rr, ay = y1 - (y1 - y0) / l1 * rr;
      const bx = x1 + (x2 - x1) / l2 * rr, by = y1 + (y2 - y1) / l2 * rr;
      d += ' L' + ax + ',' + ay + ' Q' + x1 + ',' + y1 + ' ' + bx + ',' + by;
    }
    const z = pts[pts.length - 1];
    return d + ' L' + z[0] + ',' + z[1];
  }
  function midpoint(pts) {
    let total = 0;
    const seg = [];
    for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); seg.push(l); total += l; }
    let h = total / 2;
    for (let i = 0; i < seg.length; i++) {
      if (h <= seg[i]) { const u = seg[i] ? h / seg[i] : 0; return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u]; }
      h -= seg[i];
    }
    return pts[0];
  }

  // ===================================================================== diagram
  const D = {
    vp: null, stage: null, zoom: null, sel: null, t: d3.zoomIdentity, view: null, V: null,
    nodes: {}, el: {}, edges: [], fitted: {},
    init() {
      this.vp = $('#viewport');
      this.stage = $('#stage');
      this.zoom = d3.zoom().scaleExtent([0.1, 2.5]).clickDistance(4)
        .filter(ev => ev.type !== 'wheel' && ev.type !== 'dblclick' && !(ev.type === 'mousedown' && ev.button !== 0))
        .on('start', ev => { if (ev.sourceEvent && ev.sourceEvent.type !== 'wheel') this.vp.classList.add('dragging'); })
        .on('zoom', ev => { this.t = ev.transform; this.apply(); })
        .on('end', () => this.vp.classList.remove('dragging'));
      this.sel = d3.select(this.vp).call(this.zoom).on('dblclick.zoom', null);
      this.vp.addEventListener('wheel', ev => {
        ev.preventDefault();
        const unit = ev.deltaMode === 1 ? 16 : (ev.deltaMode === 2 ? 400 : 1);
        if (ev.ctrlKey || ev.metaKey) {
          const k = Math.pow(2, -ev.deltaY * unit * 0.0022);
          this.zoom.scaleBy(this.sel, k, d3.pointer(ev, this.vp));
        } else {
          const dx = (ev.shiftKey && !ev.deltaX ? ev.deltaY : ev.deltaX) * unit, dy = (ev.shiftKey && !ev.deltaX ? 0 : ev.deltaY) * unit;
          this.zoom.translateBy(this.sel, -dx / this.t.k, -dy / this.t.k);
        }
      }, { passive: false });
      this.vp.addEventListener('click', ev => {
        if (ev.target === this.vp || ev.target === this.stage || ev.target.closest('svg.edges') || ev.target.classList.contains('layer')) select(null);
      });
      ['#walk', '#legend', '.zoombar'].forEach(q => ['mousedown', 'touchstart', 'pointerdown', 'wheel', 'dblclick'].forEach(t =>
        $(q).addEventListener(t, ev => ev.stopPropagation(), { passive: true })));
      $('#zin').onclick = () => this.sel.transition().duration(250).call(this.zoom.scaleBy, 1.25);
      $('#zout').onclick = () => this.sel.transition().duration(250).call(this.zoom.scaleBy, 0.8);
      $('#zfit').onclick = () => this.fit(true);
    },
    apply() { this.stage.style.transform = 'translate(' + this.t.x + 'px,' + this.t.y + 'px) scale(' + this.t.k + ')'; },
    fit(anim) {
      const V = this.V, vw = this.vp.clientWidth, vh = this.vp.clientHeight;
      if (!V || !vw) return;
      let k = Math.min(1, (vw - 30) / V.W);
      if (this.view === 'overview') k = Math.min(k, (vh - 30) / V.H);
      k = Math.max(0.1, k);
      const x = (vw - V.W * k) / 2, y = this.view === 'overview' ? Math.max(12, (vh - V.H * k) / 2) : 12;
      const tr = d3.zoomIdentity.translate(x, y).scale(k);
      (anim ? this.sel.transition().duration(450) : this.sel).call(this.zoom.transform, tr);
    },
    render(name) {
      const V = G.views[name];
      this.view = name; this.V = V; this.el = {}; this.edges = []; this.nodes = {};
      V.groups.forEach(g => { this.nodes[g.id] = g; });
      V.nodes.forEach(n => { this.nodes[n.id] = n; });
      const st = this.stage;
      st.innerHTML = '';
      st.style.width = V.W + 'px'; st.style.height = V.H + 'px';
      const mk = (tag, cls) => { const e = document.createElement(tag); if (cls) e.className = cls; return e; };
      const lg = mk('div', 'layer'), ln = mk('div', 'layer'), ll = mk('div', 'layer');
      const svg = document.createElementNS(SVGNS, 'svg');
      svg.setAttribute('class', 'edges'); svg.setAttribute('width', V.W); svg.setAttribute('height', V.H);
      svg.innerHTML = '<defs>' + ['ah', 'ah-hot', 'ah-lit', 'ah-res', 'ah-loop'].map(id =>
        '<marker id="dg-' + id + '" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="9" markerHeight="9" orient="auto-start-reverse" markerUnits="userSpaceOnUse">' +
        '<path d="M0,0.8 L10,5 L0,9.2 z" class="' + id + '"/></marker>').join('') + '</defs>';
      // groups
      V.groups.forEach(g => {
        const e = mk('div', 'group' + (g.dashed ? ' dashed' : ''));
        Object.assign(e.style, { left: g.x + 'px', top: g.y + 'px', width: g.w + 'px', height: g.h + 'px' });
        e.dataset.id = g.id;
        const h = mk('div', 'gh'); h.innerHTML = g.title; h.title = 'Click for details';
        h.addEventListener('click', ev => { ev.stopPropagation(); select(g.id); });
        e.appendChild(h); lg.appendChild(e); this.el[g.id] = e;
      });
      // edges
      V.edges.forEach((e, idx) => {
        const pts = route(e, this.nodes);
        const gEl = document.createElementNS(SVGNS, 'g');
        gEl.setAttribute('class', 'edge ' + (e.cls || ''));
        const base = document.createElementNS(SVGNS, 'path');
        base.setAttribute('class', 'base'); base.setAttribute('d', pathD(pts));
        const flow = document.createElementNS(SVGNS, 'path');
        flow.setAttribute('class', 'flow'); flow.setAttribute('d', pathD(pts));
        gEl.appendChild(base); gEl.appendChild(flow); svg.appendChild(gEl);
        let lab = null;
        if (e.label) {
          lab = mk('div', 'elabel');
          const p = e.lp || midpoint(pts);
          lab.style.left = p[0] + 'px'; lab.style.top = p[1] + 'px';
          ll.appendChild(lab);
        }
        const rec = { e, idx, g: gEl, base, flow, lab, pts };
        this.edges.push(rec);
        this.setMarker(rec, '');
      });
      // nodes
      V.nodes.forEach(n => {
        const e = mk('div', 'node cat-' + n.cat);
        Object.assign(e.style, { left: n.x + 'px', top: n.y + 'px', width: n.w + 'px', height: n.h + 'px' });
        e.dataset.id = n.id;
        const interactive = !!G.info[n.id];
        if (interactive) {
          e.tabIndex = 0;
          e.setAttribute('role', 'button');
          e.addEventListener('click', ev => { ev.stopPropagation(); select(n.id); });
          e.addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); select(n.id); } });
          e.addEventListener('mouseenter', () => this.focus(n.id));
          e.addEventListener('mouseleave', () => this.focus(null));
          const link = (G.info[n.id].links || [])[0];
          if (link && (n.cat === 'stack')) e.addEventListener('dblclick', ev => { ev.stopPropagation(); setTab(link[1]); });
        }
        ln.appendChild(e); this.el[n.id] = e;
      });
      st.appendChild(lg); st.appendChild(svg); st.appendChild(ln); st.appendChild(ll);
      this.svg = svg;
      this.refreshText();
      this.updateVariant();
      st.classList.toggle('flowing', state.flow);
      if (state.sel && this.el[state.sel]) this.el[state.sel].classList.add('sel');
    },
    setMarker(rec, kind) {
      const cls = rec.e.cls || '';
      let m = kind || (cls.includes('res') ? 'ah-res' : cls.includes('loop') ? 'ah-loop' : 'ah');
      if (rec.e.noArrow) { rec.base.removeAttribute('marker-end'); return; }
      rec.base.setAttribute('marker-end', 'url(#dg-' + m + ')');
      if (cls.includes('bi')) rec.base.setAttribute('marker-start', 'url(#dg-' + m + ')');
    },
    refreshText() {
      this.V.nodes.forEach(n => {
        const html = '<div class="nl">' + tpl(n.label) + '</div>';
        const e = this.el[n.id];
        if (e._html !== html) { e.innerHTML = html; e._html = html; }
      });
      this.edges.forEach(r => { if (r.lab) { const html = tpl(r.e.label); if (r.lab._html !== html) { r.lab.innerHTML = html; r.lab._html = html; } } });
      this.updateMeter();
    },
    updateMeter() {
      const e = this.el.kvbank;
      if (!e) return;
      const bytes = state.B * state.L * C.cacheBytesTok;
      const bar = e.querySelector('.kvm-bar i'), txt = e.querySelector('.kvm-t');
      if (bar) bar.style.width = Math.max(1, Math.min(100, (Math.log10(Math.max(bytes, 1e6)) - 6) / 6 * 100)) + '%';
      if (txt) txt.innerHTML = 'B·L = ' + F.int(state.B * state.L) + ' tokens → <b>' + F.si(bytes, 'B') + '</b><br>' +
        (bytes / HW.mem * 100).toPrecision(2) + '% of one 80 GB GPU · bar: log scale 1 MB → 1 TB';
    },
    isOff(id) {
      const n = this.nodes[id];
      if (!n || !n.v) return false;
      return (n.v === 'abs' && state.variant === 'materialised') || (n.v === 'mat' && state.variant === 'absorbed');
    },
    updateVariant() {
      Object.keys(this.el).forEach(id => this.el[id].classList.toggle('off', this.isOff(id)));
      this.edges.forEach(r => {
        const off = this.isOff(r.e.from) || this.isOff(r.e.to);
        r.g.classList.toggle('off', off);
        if (r.lab) r.lab.classList.toggle('off', off);
      });
    },
    focus(id) {
      if (Walk.on) return;
      const st = this.stage;
      if (!id) {
        st.classList.remove('focus');
        Object.values(this.el).forEach(e => e.classList.remove('rel'));
        this.edges.forEach(r => { r.g.classList.remove('hot'); if (r.lab) r.lab.classList.remove('hot'); this.setMarker(r, ''); });
        return;
      }
      st.classList.add('focus');
      const rel = new Set([id]);
      this.edges.forEach(r => {
        const hot = r.e.from === id || r.e.to === id;
        r.g.classList.toggle('hot', hot);
        if (r.lab) r.lab.classList.toggle('hot', hot);
        this.setMarker(r, hot ? 'ah-hot' : '');
        if (hot) { rel.add(r.e.from); rel.add(r.e.to); }
      });
      Object.keys(this.el).forEach(k => this.el[k].classList.toggle('rel', rel.has(k)));
    },
    centerOn(ids, anim) {
      const ns = ids.map(id => this.nodes[id]).filter(Boolean);
      if (!ns.length) return;
      const x0 = Math.min(...ns.map(n => n.x)), x1 = Math.max(...ns.map(n => n.x + n.w));
      const y0 = Math.min(...ns.map(n => n.y)), y1 = Math.max(...ns.map(n => n.y + n.h));
      const vw = this.vp.clientWidth, vh = this.vp.clientHeight;
      const k = Math.min(1, Math.max(this.t.k, Math.min(0.6, (vw - 40) / (x1 - x0 + 80))));
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      const walkH = Walk.on ? Math.min(170, vh * 0.35) : 0;
      const tr = d3.zoomIdentity.translate(vw / 2 - cx * k, (vh - walkH) / 2 - cy * k).scale(k);
      (anim ? this.sel.transition().duration(650).ease(d3.easeCubicInOut) : this.sel).call(this.zoom.transform, tr);
    },
  };

  // ===================================================================== side panel
  const BYTES = { bf16: 2, fp32: 4, int64: 8, fp8: 1 };
  function dtBytes(dt) { const k = (dt || 'bf16').split(/[ /→]/)[0]; return BYTES[k] || 2; }
  function multiplier(id) {
    if (!['dense', 'moe'].includes(D.view)) return null;
    if (DENSE_FFN.includes(id)) return [C.denseLayers, 'dense layers'];
    if (MOE_FFN.includes(id)) return [C.moeLayers, 'MoE layers'];
    return [C.layers, 'layers'];
  }
  function fp8Grid(o, i) {
    const rows = Math.ceil(o / 128), cols = Math.ceil(i / 128);
    const W = 360, ar = o / i, h = Math.max(26, Math.min(170, W * ar)), w = h / ar > W ? W : Math.max(40, Math.min(W, h / ar));
    const stepC = Math.ceil(cols / 48), stepR = Math.ceil(rows / 30);
    let s = '<svg viewBox="0 0 ' + (W + 10) + ' ' + (h + 34) + '"><rect x="1" y="1" width="' + w + '" height="' + h + '" rx="3" style="fill:var(--gemm-f);stroke:var(--gemm-s);stroke-width:1.5"/>';
    for (let c = stepC; c < cols; c += stepC) { const x = 1 + w * c * 128 / i; s += '<line x1="' + x + '" y1="1" x2="' + x + '" y2="' + (h + 1) + '" style="stroke:var(--gemm-s);stroke-opacity:.35"/>'; }
    for (let r = stepR; r < rows; r += stepR) { const y = 1 + h * r * 128 / o; s += '<line x1="1" y1="' + y + '" x2="' + (w + 1) + '" y2="' + y + '" style="stroke:var(--gemm-s);stroke-opacity:.35"/>'; }
    s += '<text x="1" y="' + (h + 16) + '" style="fill:var(--muted);font:11px var(--mono)">' + rows + ' × ' + cols + ' blocks of 128 × 128 → scale_inv [' + rows + ' × ' + cols + '] fp32</text>';
    s += '<text x="1" y="' + (h + 30) + '" style="fill:var(--faint);font:10.5px var(--sans)">' + (stepC > 1 || stepR > 1 ? 'grid lines drawn every ' + stepR + ' × ' + stepC + ' blocks' : 'one line per block boundary') + '</text></svg>';
    return s;
  }
  function costHTML(id, inf) {
    const cf = G.cost[id];
    if (!cf) return '';
    const c = ctx(), k = cf(c);
    if (!k.flops && !k.w && !k.a) return '';
    const bytes = k.w + k.a, ai = bytes ? k.flops / bytes : 0;
    const fp8 = inf.prec === 'fp8';
    const peak = fp8 ? HW.fp8 : HW.bf16, ridge = peak / HW.hbm;
    const tc = k.flops / peak, tm = bytes / HW.hbm, tt = Math.max(tc, tm);
    const pos = v => Math.max(0, Math.min(100, (Math.log10(Math.max(v, 0.01)) + 1) / 5 * 100));
    const scope = state.mode === 'decode' ? 'one decode step of B = ' + state.B + ' sequence' + (state.B > 1 ? 's' : '') : 'a prefill of B = ' + state.B + ' × ' + F.int(state.L) + ' tokens';
    let h = '<h3>Cost at the current settings</h3><p class="small muted">Per layer, for ' + scope + (D.view === 'overview' && inf.multiplier ? ', ' + inf.multiplier : '') + '.</p>';
    h += '<div class="costgrid">' +
      '<div class="cg"><div class="v">' + F.si(k.flops, 'FLOP') + '</div><div class="k">compute' + (c.T > 1 ? ' · ' + F.si(k.flops / c.T, 'FLOP') + ' per token' : '') + '</div></div>' +
      '<div class="cg"><div class="v">' + F.si(k.w, 'B') + '</div><div class="k">weights read</div></div>' +
      '<div class="cg"><div class="v">' + F.si(k.a, 'B') + '</div><div class="k">activations read + written</div></div>' +
      '<div class="cg"><div class="v">' + (ai ? ai.toPrecision(3) : '–') + '</div><div class="k">FLOP per byte</div></div></div>';
    if (k.flops && bytes) {
      h += '<div class="roof">On one ' + HW.name + ' (' + (fp8 ? 'FP8' : 'bf16') + ' peak ' + F.si(peak, 'FLOP/s') + ', ' + F.si(HW.hbm, 'B/s') + '): <b class="' + (tm > tc ? 'bound-m">memory-bound' : 'bound-c">compute-bound') + '</b>, at least ' + F.time(tt) + '.' +
        '<div class="bar"><span class="rd" style="left:' + pos(ridge) + '%"></span><span class="mk" style="left:' + pos(ai) + '%"></span></div>' +
        '<div class="ax"><span>0.1</span><span>1</span><span>10</span><span>100</span><span>1k</span><span>10k FLOP/B</span></div>' +
        '<div class="small muted">Black mark: this operation. Orange tick: ridge point ' + ridge.toFixed(0) + ' FLOP/B.</div></div>';
    }
    const mult = multiplier(id);
    if (mult) h += '<p class="small">Whole model, this step: × ' + mult[0] + ' ' + mult[1] + ' = <b>' + F.si(k.flops * mult[0], 'FLOP') + '</b>, ' + F.si(k.w * mult[0], 'B') + ' of weights.</p>';
    return h;
  }
  function tensorRows(list, dir) {
    const c = ctx();
    return list.map(([name, spec, dt]) => {
      const n = M.numel(spec, c);
      const size = n == null ? '' : ' · ' + F.int(n) + ' values · ' + F.si(n * dtBytes(dt), 'B');
      return '<tr><td><span class="tdir">' + dir + '</span> ' + name + '<div class="small muted">' + (dt || '') + '</div></td>' +
        '<td class="mono shapecell">' + M.shape(spec, c, false) + '<div class="muted">' + M.shape(spec, c, true) + size + '</div></td></tr>';
    }).join('');
  }
  function panelHTML(id) {
    const inf = G.info[id];
    if (!inf) return '';
    let h = '<span class="badge k-' + inf.kind + '">' + (KIND[inf.kind] || inf.kind) + '</span><h2>' + inf.title + '</h2>';
    if (inf.what) h += '<p>' + tpl(inf.what) + '</p>';
    if (inf.formula) h += '<div class="formula">' + inf.formula + '</div>';
    if (inf.io) {
      h += '<h3>Tensors</h3><table class="kv"><tr><th>name</th><th>shape · numbers for the current settings</th></tr>' +
        tensorRows(inf.io.in || [], 'IN') + tensorRows(inf.io.out || [], 'OUT') + '</table>';
    }
    if (inf.weights) {
      h += '<h3>Weights</h3><table class="kv"><tr><th>tensor</th><th>shape [in × out]</th><th class="num">params</th></tr>';
      inf.weights.forEach(w => {
        const p = w.shape.reduce((a, b) => a * b, 1);
        const swap = w.shape.length === 2 && !w.lookup;   // shown as [in × out]; the checkpoint stores [out × in]
        const disp = swap ? [w.shape[1], w.shape[0]] : w.shape;
        const dt = w.dt;
        let bytes = p * dtBytes(dt);
        let extra = '';
        if (dt === 'fp8' && w.shape.length === 2) {
          const sc = M.cost.scaleCount(w.shape[0], w.shape[1]);
          bytes += 4 * sc;
          extra = '<div class="muted small">+ weight_scale_inv [' + Math.ceil(w.shape[1] / 128) + ' × ' + Math.ceil(w.shape[0] / 128) + '] fp32</div>';
        }
        h += '<tr><td>' + w.n + '<div class="small muted">' + dt + (w.note ? ', ' + w.note : '') + ' · ' + F.si(bytes, 'B') + '</div></td>' +
          '<td class="mono">[' + disp.join(' × ') + ']' + extra + '</td><td class="num">' + F.int(p) + '</td></tr>' +
          '<tr><td colspan="3" class="mono muted small">' + w.hf + ' · stored [' + w.shape.join(', ') + ']' + (swap ? ' = [out, in]' : '') + '</td></tr>';
      });
      h += '</table>';
      const w0 = inf.weights[0];
      if (w0.dt === 'fp8' && w0.shape.length === 2) {
        h += '<div class="fp8">' + fp8Grid(w0.shape[1], w0.shape[0]) + '</div>' +
          '<p class="small muted">FP8 e4m3 weights with one fp32 scale per 128 × 128 block. The input is quantized on the fly per 1 × 128 tile along the inner dimension, the tensor cores accumulate in fp32 and the output is written in bf16 (DeepGEMM).</p>';
      }
    }
    if (inf.cache) {
      const b = inf.cache(ctx());
      h += '<h3>Occupancy</h3><p><b>' + F.si(b, 'B') + '</b> for B = ' + state.B + ' × L = ' + F.int(state.L) + ' tokens' + (id === 'kvbank' ? ' across all 61 layers' : ' in this layer (× 61 layers = ' + F.si(b * 61, 'B') + ')') + '.</p>';
    }
    h += costHTML(id, inf);
    if (inf.code) {
      h += '<h3>Where it lives in code</h3><div class="codebox"><b>reference</b>' + inf.code.ref + '</div><div class="codebox"><b>HF</b>' + inf.code.hf + '</div>';
    }
    if (inf.notes) h += '<h3>Notes</h3><ul>' + inf.notes.map(n => '<li>' + n + '</li>').join('') + '</ul>';
    if (inf.links) h += '<div class="links">' + inf.links.map(l => '<button class="btn small" data-goto="' + l[1] + '">' + l[0] + ' →</button>').join('') + '</div>';
    return h;
  }
  function viewHTML() {
    const v = D.view, c = ctx();
    let h = '<span class="badge k-view">' + G.views[v].title + '</span><h2>' + (v === 'overview' ? 'DeepSeek-V3 at a glance' : G.views[v].title) + '</h2><p>' + G.intro[v] + '</p>';
    const tile = (val, k) => '<div class="cg"><div class="v">' + val + '</div><div class="k">' + k + '</div></div>';
    if (v === 'overview') {
      h += '<div class="quick">' + tile(F.si(M.P.total, ''), 'parameters (main model)') + tile(F.si(M.P.active, ''), 'used per token') +
        tile('61', 'layers: 3 dense + 58 MoE') + tile(F.si(C.cacheBytesTok, 'B'), 'KV cache per token') + '</div>';
    } else {
      const kind = v === 'dense' ? 'dense' : 'moe';
      const lc = G.layerCost(kind, c);
      h += '<div class="quick">' + tile(F.si(v === 'dense' ? M.P.denseLayer : M.P.moeLayer, ''), 'parameters per layer') +
        tile(F.si(v === 'dense' ? M.P.denseLayer : M.P.moeLayerActive, ''), 'used per token') +
        tile(F.si(lc.flops, 'FLOP'), 'this layer, current settings') + tile(F.si(lc.w, 'B'), 'weights read this step') + '</div>';
    }
    h += '<h3>Try this</h3><ul>' +
      '<li>Press <b>▶ Walk through</b> to follow a forward pass step by step, with every shape and cost narrated.</li>' +
      '<li>Switch <b>Shapes</b> to <b>Numbers</b> and drag the context slider: every arrow updates.</li>' +
      (v !== 'overview' ? '<li>Flip <b>Attention kernel</b> between Absorbed and Materialised to see which boxes each path uses.</li>' : '<li>Double-click a layer stack to open it.</li>') +
      '<li>Hover a block to trace its inputs and outputs; click it for weights, tensors, FLOPs and code names.</li></ul>';
    return h;
  }
  const Panel = {
    el: null,
    init() {
      this.el = $('#panel');
      this.el.addEventListener('click', ev => { const b = ev.target.closest('[data-goto]'); if (b) setTab(b.dataset.goto); });
    },
    show(id) { this.cur = id; this.el.innerHTML = id ? panelHTML(id) : viewHTML(); },
    refresh() { this.show(this.cur); },
  };

  function select(id) {
    if (id && !G.info[id]) return;
    if (D.el[state.sel]) D.el[state.sel].classList.remove('sel');
    state.sel = id;
    if (id && D.el[id]) D.el[id].classList.add('sel');
    Panel.show(id);
    if (id) Panel.el.scrollTop = 0;
    writeHash();
  }

  // ===================================================================== walkthrough
  const Walk = {
    on: false, playing: false, i: 0, list: [], timer: null,
    init() {
      $('#play').onclick = () => (this.on ? this.stop() : this.start());
      $('#wprev').onclick = () => { this.pause(); this.go(this.i - 1); };
      $('#wnext').onclick = () => { this.pause(); this.go(this.i + 1); };
      $('#wplay').onclick = () => (this.playing ? this.pause() : this.play());
      $('#wclose').onclick = () => this.stop();
    },
    speed() { return +$('#wspeed').value || 1; },
    start() {
      if (!DIAG.includes(state.tab)) return;
      D.focus(null);
      this.list = G.steps(D.view, state.variant).map(s => Array.isArray(s) ? { ids: s } : s);
      this.on = true;
      $('#walk').classList.add('on');
      D.stage.classList.add('walking');
      D.stage.classList.remove('flowing');
      $('#play').textContent = '■ Stop';
      this.go(0);
      this.play();
    },
    stop() {
      if (!this.on) return;
      this.pause();
      this.on = false;
      $('#walk').classList.remove('on');
      D.stage.classList.remove('walking');
      D.stage.classList.toggle('flowing', state.flow);
      Object.values(D.el).forEach(e => e.classList.remove('cur', 'done'));
      D.edges.forEach(r => { r.g.classList.remove('lit'); D.setMarker(r, ''); });
      d3.select(D.svg).selectAll('.particle, .particle-glow').interrupt().remove();
      $('#play').textContent = '▶ Walk through';
      Panel.show(state.sel);
    },
    play() {
      this.playing = true;
      $('#wplay').textContent = '❚❚';
      this.schedule();
    },
    pause() {
      this.playing = false;
      clearTimeout(this.timer);
      $('#wplay').textContent = '▶';
    },
    schedule() {
      clearTimeout(this.timer);
      if (!this.playing) return;
      const s = this.list[this.i];
      const txt = (G.info[s.ids[0]] || {}).step || '';
      const dwell = (2300 + Math.min(4200, txt.replace(/<[^>]+>/g, '').length * 26)) / this.speed();
      this.timer = setTimeout(() => {
        if (this.i < this.list.length - 1) { this.go(this.i + 1); this.schedule(); }
        else this.pause();
      }, dwell);
    },
    go(i) {
      if (!this.on) return;
      i = Math.max(0, Math.min(this.list.length - 1, i));
      this.i = i;
      const pass = D.V.passthrough || {};
      const vis = new Set();
      for (let k = 0; k < i; k++) this.list[k].ids.forEach(id => { vis.add(id); (pass[id] || []).forEach(p => vis.add(p)); });
      const step = this.list[i], cur = step.ids;
      Object.keys(D.el).forEach(id => {
        D.el[id].classList.toggle('cur', cur.includes(id));
        D.el[id].classList.toggle('done', vis.has(id) && !cur.includes(id));
      });
      d3.select(D.svg).selectAll('.particle, .particle-glow').interrupt().remove();
      const sp = this.speed();
      D.edges.forEach(r => {
        const lit = cur.includes(r.e.to) && vis.has(r.e.from) && !D.isOff(r.e.from) && !D.isOff(r.e.to);
        r.g.classList.toggle('lit', lit);
        D.setMarker(r, lit ? 'ah-lit' : '');
        if (lit) this.particle(r, sp);
      });
      // caption
      const inf = G.info[cur[0]] || {};
      const c = ctx();
      $('#wnum').textContent = (i + 1) + ' / ' + this.list.length;
      $('#wttl').innerHTML = cur.map(id => (G.info[id] || {}).title || id).join(' + ');
      $('#wtext').innerHTML = tpl(inf.step || inf.what || '');
      const costs = cur.map(id => G.cost[id] ? G.cost[id](c) : null).filter(Boolean);
      let meta = '';
      if (costs.length) {
        const k = M.cost.sum(costs);
        if (k.flops || k.w) meta = (D.view === 'overview' ? '' : 'this layer: ') + F.si(k.flops, 'FLOP') + ' · ' + F.si(k.w, 'B') + ' weights read' +
          (k.flops ? ' · ≥ ' + F.time(Math.max(k.flops / (inf.prec === 'fp8' ? HW.fp8 : HW.bf16), (k.w + k.a) / HW.hbm)) + ' on one H800' : '');
      }
      if (inf.cache) meta = 'occupancy: ' + F.si(inf.cache(c), 'B') + (meta ? ' · ' + meta : '');
      $('#wmeta').innerHTML = meta;
      $('#wprog').style.width = ((i + 1) / this.list.length * 100) + '%';
      Panel.show(cur[0]);
      if ($('#wfollow').checked) D.centerOn(cur, true);
      // special effects
      cur.forEach(id => {
        const ctr = D.el[id] && D.el[id].querySelector('.ctr');
        if (ctr) {
          const [a, b] = id === 'stack_dense' ? [0, 2] : [3, 60];
          d3.select(ctr).interrupt().transition().duration(1800 / sp).ease(d3.easeLinear)
            .tween('text', () => t => { ctr.textContent = 'layer ' + Math.round(a + (b - a) * t); })
            .on('end', () => { ctr.textContent = ''; });
        }
      });
      if (step.loop && state.mode === 'decode') {
        setL(Math.min(C.maxPos, state.L + 1));
        $('#wtext').innerHTML = 'Next decode step: the sampled token is fed back in. start_pos advances, every layer will append one more cache row, and the context is now <b>L = ' + F.int(state.L) + '</b>.';
      } else if (step.loop) {
        $('#wtext').innerHTML = 'After prefill, generation continues in decode mode: one token per step, each step reading the whole KV cache written so far.';
      }
    },
    particle(r, sp) {
      const len = r.base.getTotalLength();
      if (!len) return;
      const svg = d3.select(D.svg);
      const dur = Math.min(1400, 450 + len * 0.9) / sp;
      const mk = (cls, rad) => svg.append('circle').attr('class', cls).attr('r', rad);
      [mk('particle-glow', 9), mk('particle', 4.5)].forEach(c => {
        c.transition().duration(dur).ease(d3.easeCubicInOut)
          .attrTween('transform', () => t => { const p = r.base.getPointAtLength(t * len); return 'translate(' + p.x + ',' + p.y + ')'; })
          .transition().duration(250).style('opacity', 0).remove();
      });
    },
  };

  // ===================================================================== tabs + controls
  function setTab(tab) {
    if (!TABS.includes(tab)) return;
    const prev = state.tab;
    Walk.stop();
    state.tab = tab;
    document.querySelectorAll('#tabs button').forEach(b => { b.classList.toggle('on', b.dataset.tab === tab); b.setAttribute('aria-selected', b.dataset.tab === tab); });
    const isDiag = DIAG.includes(tab);
    $('#view-diagram').hidden = !isDiag;
    ['router', 'attention', 'memory', 'params', 'guide'].forEach(t => { $('#view-' + t).hidden = t !== tab; });
    $('#toolbar').hidden = !TOOLBAR_TABS.includes(tab);
    document.querySelectorAll('.diag-only').forEach(e => { e.hidden = !isDiag; });
    if (isDiag) {
      if (prev !== tab || !D.view || D.view !== tab) {
        if (state.sel && !G.views[tab].nodes.concat(G.views[tab].groups).some(n => n.id === state.sel)) state.sel = null;
        D.render(tab);
        requestAnimationFrame(() => { D.fit(false); if (state.sel) D.centerOn([state.sel], false); });
      }
      Panel.show(state.sel);
    } else if (LABS[tab]) {
      LABS[tab].show(ctx(), state);
    }
    writeHash();
  }
  const Lmax = C.maxPos;
  const toSlider = L => Math.round(Math.log(L) / Math.log(Lmax) * 1000);
  const fromSlider = v => Math.max(1, Math.round(Math.exp(v / 1000 * Math.log(Lmax))));
  function setL(L) { state.L = L; $('#inL').value = L; $('#rngL').value = toSlider(L); changed(); }
  function syncControls() {
    document.querySelectorAll('#mode button').forEach(b => b.classList.toggle('on', b.dataset.v === state.mode));
    document.querySelectorAll('#variant button').forEach(b => b.classList.toggle('on', b.dataset.v === state.variant));
    document.querySelectorAll('#shapes button').forEach(b => b.classList.toggle('on', b.dataset.v === (state.numeric ? 'num' : 'sym')));
    $('#inB').value = state.B;
    $('#inL').value = state.L;
    $('#rngL').value = toSlider(state.L);
    $('#flow').checked = state.flow;
    $('#lblL').textContent = state.mode === 'decode' ? 'Context L' : 'Prompt S = L';
    $('#derived').innerHTML = state.mode === 'decode'
      ? 'S = 1 · T = B = ' + F.int(state.B) + ' · KV ' + F.si(state.B * state.L * C.cacheBytesTok, 'B')
      : 'S = L · T = B·S = ' + F.int(state.B * state.L) + ' · KV ' + F.si(state.B * state.L * C.cacheBytesTok, 'B');
  }
  let raf = 0;
  function changed() {
    syncControls();
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => {
      if (DIAG.includes(state.tab) && D.V) {
        D.refreshText();
        D.updateVariant();
        if (!Walk.on) Panel.refresh();
      } else if (LABS[state.tab] && LABS[state.tab].update) LABS[state.tab].update(ctx(), state);
      writeHash();
    });
  }
  function initControls() {
    document.querySelectorAll('#tabs button').forEach(b => { b.onclick = () => setTab(b.dataset.tab); });
    document.querySelectorAll('#mode button').forEach(b => {
      b.onclick = () => {
        if (state.mode === b.dataset.v) return;
        state.mode = b.dataset.v;
        state.variant = state.mode === 'prefill' ? 'materialised' : 'absorbed';
        if (Walk.on) Walk.stop();
        changed();
      };
    });
    document.querySelectorAll('#variant button').forEach(b => {
      b.onclick = () => { if (Walk.on) Walk.stop(); state.variant = b.dataset.v; changed(); };
    });
    document.querySelectorAll('#shapes button').forEach(b => { b.onclick = () => { state.numeric = b.dataset.v === 'num'; changed(); }; });
    $('#inB').addEventListener('change', e => { state.B = Math.max(1, Math.min(4096, Math.round(+e.target.value || 1))); changed(); });
    $('#inL').addEventListener('change', e => { setL(Math.max(1, Math.min(Lmax, Math.round(+e.target.value || 1)))); });
    $('#rngL').addEventListener('input', e => { state.L = fromSlider(+e.target.value); $('#inL').value = state.L; changed(); });
    $('#flow').addEventListener('change', e => { state.flow = e.target.checked; D.stage.classList.toggle('flowing', state.flow && !Walk.on); writeHash(); });
    $('#theme').onclick = () => {
      const dark = document.documentElement.getAttribute('data-theme') === 'dark' ||
        (!document.documentElement.getAttribute('data-theme') && matchMedia('(prefers-color-scheme: dark)').matches);
      const next = dark ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('dsv3-theme', next); } catch (e) { /* private mode */ }
      if (LABS[state.tab] && LABS[state.tab].update) LABS[state.tab].update(ctx(), state);
    };
    document.addEventListener('keydown', ev => {
      if (ev.target.closest('input, select, textarea') || ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const diag = DIAG.includes(state.tab);
      if (ev.key === 'ArrowRight' && Walk.on) { Walk.pause(); Walk.go(Walk.i + 1); ev.preventDefault(); }
      else if (ev.key === 'ArrowLeft' && Walk.on) { Walk.pause(); Walk.go(Walk.i - 1); ev.preventDefault(); }
      else if (ev.key === ' ' && diag && !ev.target.closest('button')) { ev.preventDefault(); if (!Walk.on) Walk.start(); else if (Walk.playing) Walk.pause(); else Walk.play(); }
      else if (ev.key === 'Escape') { if (Walk.on) Walk.stop(); else if (diag) select(null); }
      else if ((ev.key === 'f' || ev.key === 'F') && diag) D.fit(true);
      else if ((ev.key === '+' || ev.key === '=') && diag) $('#zin').click();
      else if (ev.key === '-' && diag) $('#zout').click();
      else if (/^[1-8]$/.test(ev.key)) setTab(TABS[+ev.key - 1]);
    });
    window.addEventListener('resize', () => { if (DIAG.includes(state.tab) && LABS.resize) LABS.resize(); });
  }

  // ===================================================================== boot
  function boot() {
    if (!window.d3) {
      document.body.innerHTML = '<p style="padding:24px;font:15px system-ui">This page needs the D3.js library from cdn.jsdelivr.net. Check the network connection and reload.</p>';
      return;
    }
    readHash();
    D.init();
    Panel.init();
    Walk.init();
    initControls();
    syncControls();
    if (window.innerWidth < 1200) $('#legend').open = false;
    LABS.api = { ctx, state, setTab, setL, changed };
    setTab(state.tab);
  }
  window.DSV3_APP = { state, ctx, setTab };
  boot();
})();
