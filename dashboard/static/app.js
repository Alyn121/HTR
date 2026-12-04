"use strict";
/* Dashboard giám sát OCR — SVG + JS thuần, không thư viện, không tài nguyên ngoài. */
{ const t = new URLSearchParams(location.search).get("theme"); if (t === "light" || t === "dark") document.documentElement.dataset.theme = t; } // ghi đè giao diện khi cần chụp thử
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const MODELS = ["gemini-3.1-flash-lite", "gemma-4-31b-it", "gemini-3.5-flash-lite"];
const BASE = "guard_consensus";
const COLOR = { "gemini-3.1-flash-lite": "var(--s1)", "gemma-4-31b-it": "var(--s2)", "gemini-3.5-flash-lite": "var(--s3)", "gemma-4-26b-a4b-it": "var(--s4)", [BASE]: "var(--base)" };
const ERR_TYPES = [["429", "429", "var(--e1)"], ["503", "503", "var(--e2)"], ["500", "500", "var(--e3)"], ["timeout", "Timeout", "var(--e4)"], ["other", "Khác", "var(--e5)"]];
const SCOPES = [["nondev", "Ngoài dev (báo cáo được)"], ["dev", "Dev (60 trang)"], ["all", "Tất cả đã xong"]];
const store = {
  get(k, d) { try { const v = localStorage.getItem("kltn." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("kltn." + k, JSON.stringify(v)); } catch { /* bỏ qua */ } },
};
const nf = (x, d = 2) => x == null || Number.isNaN(x) ? "—" : Number(x).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
const ni = x => x == null ? "—" : Number(x).toLocaleString("vi-VN");
const sgn = (x, d = 2) => x == null ? "—" : (x > 0 ? "+" : x < 0 ? "−" : "") + nf(Math.abs(x), d);
const hhmm = ts => new Date(ts * 1000).toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
const dtm = ts => new Date(ts * 1000).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
const etaTxt = m => m == null ? "—" : m < 60 ? `${m} phút` : `${Math.floor(m / 60)} giờ ${m % 60} phút`;
const shortModel = n => n === BASE ? "baseline" : n;
const mcolor = n => COLOR[n] || "var(--ink2)";
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(url + " → " + r.status);
  return r.json();
}

/* ------------------------------------------------------------------ icon trạng thái */
const ICON = {
  running: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>',
  cooldown: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 4.5V8l2.5 1.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  done: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 8.5l3.5 3.5 7.5-8" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  idle: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="3" width="10" height="10" rx="1.5" fill="currentColor"/></svg>',
  error: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8l6.5 12H1.5z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M8 6.5v3.5M8 11.8v.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
};
const STATE = { running: ["Đang chạy", "good"], cooldown: ["Chờ quota", "warning"], done: ["Xong", "good"], idle: ["Dừng", "serious"] };
function badge(state, extra = "") {
  const [label, st] = STATE[state] || ["?", "serious"];
  return `<span class="badge st-${st}">${ICON[state] || ""}${esc(label)}${extra ? " " + esc(extra) : ""}</span>`;
}

/* ------------------------------------------------------------------ tooltip dùng chung */
const tip = $("#tip");
function showTip(html, ev) {
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > innerWidth - 6) x = ev.clientX - r.width - 14;
  if (y + r.height > innerHeight - 6) y = ev.clientY - r.height - 14;
  tip.style.left = Math.max(6, x) + "px"; tip.style.top = Math.max(6, y) + "px";
}
const hideTip = () => { tip.hidden = true; };
document.addEventListener("pointermove", ev => {
  const t = ev.target.closest && ev.target.closest("[data-tip]");
  if (t) showTip(t.getAttribute("data-tip"), ev); else if (!ev.target.closest(".plot")) hideTip();
});
document.addEventListener("pointerleave", hideTip);

/* ------------------------------------------------------------------ helpers vẽ */
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v)), n = v / p;
  return ([1, 1.2, 1.6, 2, 2.4, 3, 4, 5, 6, 8, 10].find(x => n <= x + 1e-9) || 10) * p;
}
const svgWrap = (w, h, inner) => `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img">${inner}</svg>`;
/* thanh có đầu dữ liệu bo 4px: dir 'up' (đỉnh bo) hoặc 'right' (đầu phải bo) */
function barPath(x, y, w, h, dir, r = 4) {
  if (w <= 0 || h <= 0) return "";
  r = Math.min(r, w / 2, h / 2);
  if (dir === "right") return `M${x},${y}h${w - r}a${r},${r} 0 0 1 ${r},${r}v${h - 2 * r}a${r},${r} 0 0 1 ${-r},${r}h${-(w - r)}z`;
  if (dir === "none") return `M${x},${y}h${w}v${h}h${-w}z`;
  return `M${x},${y + h}v${-(h - r)}a${r},${r} 0 0 1 ${r},${-r}h${w - 2 * r}a${r},${r} 0 0 1 ${r},${r}v${h - r}z`;
}
function legendHTML(items, bar) {
  return items.map(i => `<span><i class="lsw ${bar ? "bar" : ""}" style="background:${i.color}"></i>${esc(i.name)}</span>`).join("");
}
function tableHTML(head, rows, numFrom = 1) {
  return `<thead><tr>${head.map((h, i) => `<th class="${i >= numFrom ? "n" : ""}">${esc(h)}</th>`).join("")}</tr></thead><tbody>` +
    rows.map(r => `<tr>${r.map((c, i) => `<td class="${i >= numFrom ? "n" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("") + "</tbody>";
}

/* ------------------------------------------------------------------ biểu đồ đường */
function lineChart(el, d) {
  const w = Math.max(280, el.clientWidth), wide = w >= 620, h = wide ? 280 : 230;
  const m = { l: 48, r: wide ? 140 : 14, t: 14, b: 30 };
  const all = d.series.flatMap(s => s.pts);
  const x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0]));
  const ymax = niceMax(Math.max(...all.map(p => p[1]), 1));
  const pw = w - m.l - m.r, ph = h - m.t - m.b;
  const xs = v => x1 === x0 ? m.l + pw / 2 : m.l + (v - x0) / (x1 - x0) * pw;
  const ys = v => m.t + ph - v / ymax * ph;
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = ymax * i / 4, y = ys(v);
    g += `<line class="${i ? "gridl" : "axisl"}" x1="${m.l}" x2="${w - m.r}" y1="${y}" y2="${y}"/><text class="ax" x="${m.l - 7}" y="${y + 4}" text-anchor="end">${esc(d.yFmt(v))}</text>`;
  }
  const nx = wide ? 6 : 3;
  for (let i = 0; i <= nx; i++) {
    const t = x0 + (x1 - x0) * i / nx;
    if (x1 === x0 && i) break;
    g += `<text class="ax" x="${xs(t)}" y="${h - 9}" text-anchor="${i === 0 && x1 !== x0 ? "start" : i === nx ? "end" : "middle"}">${esc(d.xFmt(t))}</text>`;
  }
  for (const s of d.series) {
    const path = s.pts.map((p, i) => `${i ? "L" : "M"}${xs(p[0]).toFixed(1)},${ys(p[1]).toFixed(1)}`).join("");
    g += `<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (s.pts.length === 1) g += `<circle cx="${xs(s.pts[0][0])}" cy="${ys(s.pts[0][1])}" r="3.5" fill="${s.color}"/>`;
  }
  if (wide) { // nhãn trực tiếp ở cuối đường, tránh chồng nhau
    const ends = d.series.map(s => ({ s, y: ys(s.pts[s.pts.length - 1][1]) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    for (const e of ends) g += `<circle cx="${w - m.r + 8}" cy="${e.y}" r="3" fill="${e.s.color}"/><text class="lbl" x="${w - m.r + 15}" y="${e.y + 4}">${esc(e.s.name)}</text>`;
  }
  g += `<line id="xh" class="axisl" y1="${m.t}" y2="${m.t + ph}" style="display:none"/>`;
  g += d.series.map((s, i) => `<circle id="dot${i}" r="4.5" fill="${s.color}" stroke="var(--surface)" stroke-width="2" style="display:none"/>`).join("");
  g += `<rect class="ov" x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="transparent"/>`;
  el.innerHTML = svgWrap(w, h, g);
  const svg = $("svg", el), xh = $("#xh", svg), ov = $(".ov", svg);
  const nearest = (pts, x) => pts.reduce((b, p) => Math.abs(p[0] - x) < Math.abs(b[0] - x) ? p : b, pts[0]);
  const move = ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * (w / r.width);
    const tx = x1 === x0 ? x0 : x0 + (px - m.l) / pw * (x1 - x0);
    const ref = nearest(all, tx);
    xh.setAttribute("x1", xs(ref[0])); xh.setAttribute("x2", xs(ref[0])); xh.style.display = "";
    const rows = d.series.map((s, i) => {
      const p = nearest(s.pts, ref[0]), dot = $("#dot" + i, svg);
      dot.setAttribute("cx", xs(p[0])); dot.setAttribute("cy", ys(p[1])); dot.style.display = "";
      return `<div class="r"><span><i class="sw" style="background:${s.color}"></i>${esc(s.name)}</span><b>${esc(d.yFmt(p[1]))}</b></div>`;
    });
    showTip(`<div><b>${esc(d.tFmt(ref[0]))}</b></div>${rows.join("")}`, ev);
  };
  const leave = () => { xh.style.display = "none"; $$("circle[id^=dot]", svg).forEach(c => c.style.display = "none"); hideTip(); };
  ov.addEventListener("pointermove", move); ov.addEventListener("pointerdown", move); ov.addEventListener("pointerleave", leave);
  return d.series.map(s => ({ name: s.name, color: s.color }));
}

/* ------------------------------------------------------------------ cột chồng theo thời gian */
function stackedBars(el, d) { // d: {bars:[{x,vals}], keys:[[key,label,color]], tFmt}
  const w = Math.max(280, el.clientWidth), h = w >= 620 ? 260 : 220, m = { l: 40, r: 12, t: 12, b: 30 };
  const pw = w - m.l - m.r, ph = h - m.t - m.b, n = d.bars.length, step = pw / n, bw = Math.max(3, Math.min(22, step * 0.7));
  const tot = b => d.keys.reduce((a, k) => a + (b.vals[k[0]] || 0), 0);
  const ymax = Math.max(4, niceMax(Math.max(...d.bars.map(tot), 1))), ys = v => m.t + ph - v / ymax * ph;
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = ymax * i / 4, y = ys(v);
    g += `<line class="${i ? "gridl" : "axisl"}" x1="${m.l}" x2="${w - m.r}" y1="${y}" y2="${y}"/><text class="ax" x="${m.l - 6}" y="${y + 4}" text-anchor="end">${esc(ni(Math.round(v * 10) / 10))}</text>`;
  }
  const lab = Math.min(n, w >= 620 ? 6 : 3);
  for (let i = 0; i < lab; i++) {
    const idx = lab === 1 ? 0 : Math.round(i * (n - 1) / (lab - 1));
    g += `<text class="ax" x="${m.l + step * (idx + .5)}" y="${h - 9}" text-anchor="middle">${esc(d.tFmt(d.bars[idx].x))}</text>`;
  }
  d.bars.forEach((b, i) => {
    const cx = m.l + step * (i + .5), x = cx - bw / 2;
    let acc = 0;
    const live = d.keys.filter(k => b.vals[k[0]]);
    const tipHtml = `<b>${esc(d.tFmt(b.x))}</b>` + d.keys.filter(k => b.vals[k[0]]).map(k => `<div class="r"><span><i class="sw" style="background:${k[2]}"></i>${esc(k[1])}</span><b>${ni(b.vals[k[0]])}</b></div>`).join("") + `<div class="r"><span>Tổng</span><b>${ni(tot(b))}</b></div>`;
    live.forEach((k, j) => {
      const v = b.vals[k[0]], y1 = ys(acc), y2 = ys(acc + v), top = j === live.length - 1;
      acc += v;
      const gap = j ? 2 : 0; // khe 2px giữa các đoạn xếp chồng
      g += `<path d="${barPath(x, y2, bw, Math.max(1, y1 - y2 - gap), top ? "up" : "none")}" fill="${k[2]}"/>`;
    });
    g += `<rect class="hit" x="${m.l + step * i}" y="${m.t}" width="${step}" height="${ph}" data-tip="${esc(tipHtml)}"/>`;
  });
  el.innerHTML = svgWrap(w, h, g);
  return d.keys.map(k => ({ name: k[1], color: k[2] }));
}

/* ------------------------------------------------------------------ cột nhóm dọc (metric × [model, baseline]) */
function groupedBars(el, d) { // d: {groups:[{label:[...], bars:[{name,color,val,tip}]}], yFmt}
  const w = Math.max(280, el.clientWidth), h = 250, m = { l: 38, r: 8, t: 22, b: 52 };
  const pw = w - m.l - m.r, ph = h - m.t - m.b, gw = pw / d.groups.length;
  const vals = d.groups.flatMap(g => g.bars.map(b => b.val || 0));
  const ymax = niceMax(Math.max(...vals, 1) * 1.08), ys = v => m.t + ph - v / ymax * ph;
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = ymax * i / 4, y = ys(v);
    g += `<line class="${i ? "gridl" : "axisl"}" x1="${m.l}" x2="${w - m.r}" y1="${y}" y2="${y}"/><text class="ax" x="${m.l - 6}" y="${y + 4}" text-anchor="end">${esc(d.yFmt(v))}</text>`;
  }
  d.groups.forEach((grp, i) => {
    const nb = grp.bars.length, bw = Math.min(30, (gw - 14) / nb - 2), cx = m.l + gw * (i + .5);
    const tipHtml = `<b>${esc(grp.label.join(" "))}</b>` + grp.bars.map(b => `<div class="r"><span><i class="sw" style="background:${b.color}"></i>${esc(b.name)}</span><b>${esc(b.tip)}</b></div>`).join("");
    grp.bars.forEach((b, j) => {
      const x = cx - (nb * bw + (nb - 1) * 2) / 2 + j * (bw + 2), y = ys(b.val || 0);
      g += `<path d="${barPath(x, y, bw, m.t + ph - y, "up")}" fill="${b.color}"/><text class="val" x="${x + bw / 2}" y="${y - 5}" text-anchor="middle">${esc(d.yFmt(b.val))}</text>`;
    });
    grp.label.forEach((ln, k) => { g += `<text class="ax" style="font-size:${gw < 90 ? 10 : 11}px" x="${cx}" y="${m.t + ph + 16 + k * 13}" text-anchor="middle">${esc(ln)}</text>`; });
    g += `<rect class="hit" x="${m.l + gw * i}" y="${m.t}" width="${gw}" height="${ph + 40}" data-tip="${esc(tipHtml)}"/>`;
  });
  el.innerHTML = svgWrap(w, h, g);
}

/* ------------------------------------------------------------------ cột nhóm ngang (nhãn nằm trên thanh để tự co giãn) */
function hbars(el, d) { // d: {rows:[{label,group,bars:[{name,color,val,text}],tip}], fmt}
  const w = Math.max(280, el.clientWidth), bh = 9, gap = 2, blockH = 18 + 2 * (bh + gap) + 10, m = { l: 6, r: 44 };
  const n = d.rows.length, h = Math.max(1, n) * blockH + 4, pw = w - m.l - m.r;
  const max = Math.max(...d.rows.flatMap(r => r.bars.map(b => b.val || 0)), 1);
  let g = "";
  d.rows.forEach((r, i) => {
    const y0 = i * blockH + 2;
    const maxChars = Math.floor((w - 80) / 6.4);
    const lab = r.label.length > maxChars ? r.label.slice(0, maxChars - 1) + "…" : r.label;
    g += `<text class="lbl" x="${m.l}" y="${y0 + 12}">${esc(lab)}</text><text class="ax" x="${w - 2}" y="${y0 + 12}" text-anchor="end">${esc(r.group || "")}</text>`;
    r.bars.forEach((b, j) => {
      const by = y0 + 18 + j * (bh + gap), bw = (b.val || 0) / max * pw;
      g += `<path d="${barPath(m.l, by, Math.max(bw, b.val ? 2 : 0), bh, "right")}" fill="${b.color}"/><text class="val" x="${m.l + Math.max(bw, 0) + 5}" y="${by + bh - 1}">${esc(b.text)}</text>`;
    });
    g += `<rect class="hit" x="0" y="${y0}" width="${w}" height="${blockH - 2}" data-tip="${esc(r.tip)}"/>`;
  });
  el.innerHTML = n ? svgWrap(w, h, g) : "";
}

/* ------------------------------------------------------------------ hộp biểu đồ: tiêu đề + nút Bảng + legend + trạng thái rỗng */
function chartBox(host, { title, cap, render, table, legendBar }) {
  host.innerHTML = `<figure class="chart" style="margin:0 0 14px"><header><h3>${esc(title)}</h3><span><span class="cap"></span> <button class="btn tgl" aria-pressed="false">Bảng</button></span></header><div class="plot"></div><div class="legend"></div><div class="tablewrap" hidden><table class="tbl"></table></div></figure>`;
  const plot = $(".plot", host), leg = $(".legend", host), tw = $(".tablewrap", host), btn = $(".tgl", host);
  let data = null, last = 0, asTable = false;
  const draw = () => {
    $(".cap", host).textContent = (typeof cap === "function" ? cap(data) : cap) || "";
    tw.hidden = !asTable || !data; plot.hidden = asTable && !!data; leg.hidden = plot.hidden;
    if (!data) { plot.hidden = false; plot.innerHTML = '<div class="empty">Chưa có dữ liệu.</div>'; leg.innerHTML = ""; return; }
    if (asTable) { const t = table(data); $("table", tw).innerHTML = tableHTML(t.head, t.rows, t.numFrom ?? 1); return; }
    plot.innerHTML = "";
    const items = render(plot, data);
    leg.innerHTML = items && items.length > 1 ? legendHTML(items, legendBar) : "";
  };
  btn.addEventListener("click", () => { asTable = !asTable; btn.setAttribute("aria-pressed", asTable); btn.textContent = asTable ? "Biểu đồ" : "Bảng"; draw(); });
  new ResizeObserver(() => { const w = plot.clientWidth; if (Math.abs(w - last) > 2) { last = w; if (data && !asTable) draw(); } }).observe(plot);
  return { set(d) { data = d; draw(); } };
}

/* ================================================================== TAB: Tổng quan */
let progress = null;
const openLogs = new Set();
function meter(r) {
  const e = Object.values(r.errors).reduce((a, b) => a + b, 0), rest = Math.max(0, r.expected - r.ok - e), p = x => (100 * x / r.expected).toFixed(2);
  return `<div class="meter" role="progressbar" aria-valuenow="${r.ok}" aria-valuemin="0" aria-valuemax="${r.expected}" aria-label="${esc(r.name)} đã xong ${r.ok} trên ${r.expected}">
    <i style="width:${p(r.ok)}%;background:${mcolor(r.name)}"></i><i class="err" style="width:${p(e)}%"></i><i style="width:${p(rest)}%;background:transparent"></i></div>
    <div class="meter-leg"><span><i class="sw" style="background:${mcolor(r.name)}"></i>OK ${ni(r.ok)}</span><span><i class="sw err"></i>Lỗi (trang chưa có bản OK) ${ni(e)}</span><span><i class="sw rest"></i>Còn lại ${ni(rest)}</span></div>`;
}
function modelCard(r) {
  const errs = Object.entries(r.errors).map(([k, v]) => `${esc(k)}: ${v}`).join(", ") || "—";
  const rows = Object.entries(r.err_rows).map(([k, v]) => `${esc(k)}: ${v}`).join(", ") || "—";
  const extra = r.state === "cooldown" ? `thử lại lúc ${hhmm(r.next_try)}` : "";
  return `<article class="card"><div class="top-row"><span class="name"><i class="dot" style="background:${mcolor(r.name)}"></i>${esc(r.name)}</span>${badge(r.state, extra)}</div>
  ${meter(r)}
  <div class="big">${ni(r.ok)} / ${ni(r.expected)} <small>(${nf(100 * r.ok / r.expected, 1)}%)</small></div>
  <dl class="kv">
    <dt>Tốc độ</dt><dd>${nf(r.rate_per_min, 2)} trang/phút <span class="sub-s">(15 phút gần nhất)</span></dd>
    <dt>ETA</dt><dd>${r.pending <= 0 ? "xong" : etaTxt(r.eta_min)}</dd>
    <dt>Lượt gần nhất</dt><dd>${r.pass_ok} OK, ${r.pass_429} lỗi 429 / ${r.pass_n} trang</dd>
    <dt>Ghi lần cuối</dt><dd>${r.last_write ? dtm(r.last_write) : "—"}</dd>
    <dt>Trang đang lỗi</dt><dd>${errs}</dd>
    <dt>Lượt lỗi (tích lũy)</dt><dd>${rows}</dd>
  </dl>
  <details data-m="${esc(r.name)}" ${openLogs.has(r.name) ? "open" : ""}><summary>6 dòng log cuối</summary><pre>${r.log.map(esc).join("\n") || "(chưa có log)"}</pre></details></article>`;
}
function renderOverview(d) {
  const o = d.overview, runs = d.runs;
  const tile = (k, v, s = "", cls = "") => `<div class="tile ${cls}"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  $("#tiles").innerHTML =
    tile(`Đã xong (${o.models ?? "các"} model)`, `${ni(o.ok_total)} <small>/ ${ni(o.expected_total)}</small>`, `${nf(100 * o.ok_total / o.expected_total, 1)}%`) +
    runs.map(r => tile(`<i class="dot" style="background:${mcolor(r.name)}"></i>${esc(r.name)}`, `${ni(r.ok)} <small>/ ${r.expected}</small>`, badge(r.state))).join("") +
    tile("Lỗi API (lượt)", ni(o.err_rows_total), ERR_TYPES.filter(t => o.err_rows_by_type[t[0]]).map(t => `${t[1]}: ${ni(o.err_rows_by_type[t[0]])}`).join(" · ") + `<br>${ni(o.err_pages)} trang đang chưa có bản OK`, "span2") +
    tile("ETA tổng", etaTxt(o.eta_min), o.eta_min == null ? "chưa đủ dữ liệu tốc độ hoặc đang chờ quota" : "model chậm nhất") +
    tile("Tự chạy lại", d.auto ? "BẬT" : "TẮT", d.auto ? (o.next_retry ? `thử lại lúc ${hhmm(o.next_retry)}` : `chờ ${d.cooldown_min} phút khi hết quota`) : "chỉ theo dõi, không chạy gì");
  $("#cards").innerHTML = runs.map(modelCard).join("");
  $$("#cards details").forEach(el => el.addEventListener("toggle", () => { el.open ? openLogs.add(el.dataset.m) : openLogs.delete(el.dataset.m); }));
  $("#sub").innerHTML = `Cập nhật ${hhmm(d.now)} · tự làm mới 5 giây · tự chạy lại: <b>${d.auto ? "BẬT" : "TẮT"}</b>`;
}
async function loadProgress() {
  try {
    progress = await getJSON("/api/progress");
    $("#conn").innerHTML = "";
    renderOverview(progress);
  } catch (e) {
    $("#conn").innerHTML = `<span class="badge st-critical">${ICON.error}Mất kết nối server</span>`;
  }
}

/* ================================================================== TAB: Tiến độ theo thời gian */
let chOk, chErr, histData = null;
function histTFmt(span) { return t => span > 36 * 3600 ? dtm(t) : span < 900 ? new Date(t * 1000).toLocaleTimeString("vi-VN") : hhmm(t); }
function renderHistory() {
  if (!chOk) {
    chOk = chartBox($("#ch-ok"), { title: "Số trang OK theo thời gian", cap: "mỗi model một đường", render: (el, d) => lineChart(el, d),
      table: d => ({ head: ["Thời điểm", ...d.series.map(s => s.name)], rows: [...new Set(d.series.flatMap(s => s.pts.map(p => p[0])))].sort((a, b) => a - b).map(t => [d.tFmt(t), ...d.series.map(s => { const p = s.pts.find(q => q[0] === t); return p ? p[1] : "—"; })]) }) });
    chErr = chartBox($("#ch-err"), { title: "Lỗi API theo từng khoảng", cap: d => d && `mỗi cột ≈ ${Math.round(d.bucket / 60)} phút`, legendBar: true, render: (el, d) => stackedBars(el, d),
      table: d => ({ head: ["Thời điểm", ...d.keys.map(k => k[1])], rows: d.bars.map(b => [d.tFmt(b.x), ...d.keys.map(k => b.vals[k[0]] || 0)]) }) });
    const sel = $("#err-model");
    sel.innerHTML = `<option value="">Tất cả model</option>` + MODELS.map(m => `<option>${esc(m)}</option>`).join("");
    sel.value = store.get("errModel", "");
    sel.addEventListener("change", () => { store.set("errModel", sel.value); renderHistory(); });
  }
  const d = histData;
  if (!d || !d.models.length) { chOk.set(null); chErr.set(null); return; }
  const tFmt = histTFmt(d.t1 - d.t0), tFull = t => dtm(t);
  const hasOk = d.models.some(m => d.series[m].length);
  chOk.set(hasOk ? { series: d.models.map(m => ({ name: m, color: mcolor(m), pts: d.series[m] })), xFmt: tFmt, tFmt: tFull, yFmt: v => ni(Math.round(v)) } : null);
  const sel = $("#err-model").value, buckets = new Map();
  for (const e of d.errors) {
    if (sel && e.model !== sel) continue;
    const b = buckets.get(e.ts) || { x: e.ts, vals: {} };
    for (const [k, v] of Object.entries(e.d)) b.vals[k] = (b.vals[k] || 0) + v;
    buckets.set(e.ts, b);
  }
  const bars = [...buckets.values()].sort((a, b) => a.x - b.x);
  chErr.set(bars.length ? { bars, keys: ERR_TYPES, tFmt, bucket: d.bucket_s } : null);
}
async function loadHistory() {
  try { histData = await getJSON("/api/history"); renderHistory(); } catch { /* giữ dữ liệu cũ */ }
}

/* ================================================================== dữ liệu chỉ số (dùng chung tab Chỉ số + Phân loại lỗi) */
let metrics = null;
const scopeState = { v: store.get("scope", "nondev") };
function mountScope(host, onChange) {
  host.innerHTML = `<span class="seg" role="group" aria-label="Phạm vi trang">${SCOPES.map(([k, l]) => `<button data-s="${k}" aria-pressed="${scopeState.v === k}">${esc(l)}</button>`).join("")}</span>`;
  $$("button", host).forEach(b => b.addEventListener("click", () => { scopeState.v = b.dataset.s; store.set("scope", scopeState.v); $$(".scope-ctl,#scope-e").forEach(h => $$("button", h).forEach(x => x.setAttribute("aria-pressed", x.dataset.s === scopeState.v))); onChange(); }));
}
async function loadMetrics() {
  try { metrics = await getJSON("/api/metrics"); } catch { return; }
  const msg = metrics.status === "ready" ? `Tính lúc ${hhmm(metrics.computed_at)} · cập nhật tối đa 3 phút/lần khi predictions đổi.` : metrics.status === "error" ? "Lỗi tính chỉ số: " + metrics.error : "Đang tính… (lần đầu mất vài giây)";
  $("#m-status").textContent = msg; $("#e-status").textContent = msg;
  if (metrics.status === "ready") { renderMetrics(); renderErrors(); } else if (active === "metrics" || active === "errors") setTimeout(loadMetrics, 3000);
}

/* ================================================================== TAB: Chỉ số chất lượng */
const MET = [["whole_page", ["Cả trang"], "Cả trang"], ["content_verbatim", ["Nội dung", "nguyên văn"], "Nội dung nguyên văn"],
  ["content_eq_diagnostic", ["Nội dung", "tương đương"], "Nội dung tương đương"], ["content_semantic", ["Nội dung", "theo nghĩa"], "Nội dung theo nghĩa"]];
const mBoxes = {};
function deltaCell(dl) {
  if (!dl) return `<span class="sub-s">cần ≥ 20 trang</span>`;
  const sig = dl.lo > 0 || dl.hi < 0, word = !sig ? "chưa khác biệt rõ" : dl.delta < 0 ? "tốt hơn baseline" : "kém hơn baseline";
  return `${sgn(dl.delta)} điểm <span class="sub-s">[${sgn(dl.lo)} ; ${sgn(dl.hi)}] · ${word}</span>`;
}
function renderMetrics() {
  if (!metrics || metrics.status !== "ready") return;
  const host = $("#m-body"), D = metrics.data;
  if (!host.firstChild) host.innerHTML = `<div class="mgrid">${MODELS.map(m => `<div class="mblock card" id="mb-${MODELS.indexOf(m)}"><h3><i class="dot" style="background:${mcolor(m)}"></i>${esc(m)} <span class="muted" data-n></span></h3><div data-ch></div><div class="tablewrap" style="margin-top:10px"><table class="tbl" data-t></table></div><div class="note deltas" data-d></div><div class="tablewrap" style="margin-top:10px"><table class="tbl" data-s></table></div></div>`).join("")}</div>`;
  MODELS.forEach((m, i) => {
    const root = $("#mb-" + i), sc = D.models[m].scopes[scopeState.v], n = sc.pages;
    $("[data-n]", root).textContent = `· ${n} trang (${SCOPES.find(s => s[0] === scopeState.v)[1].toLowerCase()})`;
    if (!mBoxes[m]) mBoxes[m] = chartBox($("[data-ch]", root), {
      title: "CER (%) — model vs baseline", cap: "trên đúng cùng tập trang", legendBar: true,
      render: (el, d) => { groupedBars(el, d.chart); return [{ name: m, color: mcolor(m) }, { name: "baseline " + BASE, color: mcolor(BASE) }]; },
      table: d => ({ head: ["Chỉ số", m, "baseline"], rows: MET.map(x => [x[2], nf(d.sc.model[x[0]].cer_pct), nf(d.sc.baseline[x[0]].cer_pct)]) }),
    });
    if (!n) { mBoxes[m].set(null); $("[data-t]", root).innerHTML = ""; $("[data-d]", root).innerHTML = ""; $("[data-s]", root).innerHTML = `<tbody><tr><td>Chưa có trang nào trong phạm vi này.</td></tr></tbody>`; return; }
    mBoxes[m].set({ sc, chart: { yFmt: v => v == null ? "—" : nf(v, v >= 10 ? 0 : 1), groups: MET.map(x => ({ label: x[1], bars: [
      { name: m, color: mcolor(m), val: sc.model[x[0]].cer_pct, tip: nf(sc.model[x[0]].cer_pct) + "%" },
      { name: "baseline", color: mcolor(BASE), val: sc.baseline[x[0]].cer_pct, tip: nf(sc.baseline[x[0]].cer_pct) + "%" }] })) } });
    const tr = MET.map(x => { const a = sc.model[x[0]], b = sc.baseline[x[0]];
      return `<tr><td>${esc(x[2])}</td><td class="n">${nf(a.cer_pct)}%</td><td class="n sub-s">${ni(a.edit_chars)} / ${ni(a.reference_chars)}</td><td class="n">${nf(b.cer_pct)}%</td><td class="n sub-s">${ni(b.edit_chars)} / ${ni(b.reference_chars)}</td></tr>`; }).join("");
    $("[data-t]", root).innerHTML = `<thead><tr><th>Chỉ số</th><th class="n">Model</th><th class="n">edit / ref</th><th class="n">Baseline</th><th class="n">edit / ref</th></tr></thead><tbody>${tr}</tbody>`;
    $("[data-d]", root).innerHTML = `<b>Δ (model − baseline), khoảng 95% bootstrap ghép cặp theo trang</b>` + ["whole_page", "content_semantic"].map(k => `<div>${esc(MET.find(x => x[0] === k)[2])}: ${deltaCell(sc.delta[k])}</div>`).join("");
    const SC = [["empty_answer_filled", "Bịa nội dung cho ô trống"], ["nonempty_answer_omitted", "Bỏ sót ô có nội dung"], ["wrong_question_numbers", "Sai số câu (ghép theo số)"],
      ["question_number_errors_physical", "Sai số câu (ghép vị trí)"], ["missing_cells", "Thiếu ô"], ["extra_cells", "Thừa ô"], ["crossout_leak", "Lọt chữ gạch xóa"]];
    $("[data-s]", root).innerHTML = `<thead><tr><th>Bộ đếm cấu trúc</th><th class="n">Model</th><th class="n">Baseline</th></tr></thead><tbody>${SC.map(([k, l]) => `<tr><td>${esc(l)}</td><td class="n">${ni(sc.model.structure[k])}</td><td class="n">${ni(sc.baseline.structure[k])}</td></tr>`).join("")}</tbody>`;
  });
}

/* ================================================================== TAB: Phân loại lỗi */
const eBoxes = {};
const unitState = { v: store.get("unit", "count") };
function renderErrors() {
  if (!metrics || metrics.status !== "ready") return;
  const D = metrics.data, host = $("#e-body"), ui = unitState.v === "count" ? 0 : 1;
  if (!host.firstChild) host.innerHTML = `<div class="mgrid">${MODELS.map((m, i) => `<div id="eb-${i}"></div>`).join("")}</div>`;
  const cats = Object.fromEntries(D.cats.map(c => [c.key, c]));
  MODELS.forEach((m, i) => {
    if (!eBoxes[m]) eBoxes[m] = chartBox($(`#eb-${i}`), {
      title: m, legendBar: true,
      cap: d => d && `${d.n} trang · ${d.total[0]} lỗi (model) vs ${d.total[1]} (baseline)`,
      render: (el, d) => { hbars(el, d.chart); return [{ name: m, color: mcolor(m) }, { name: "baseline", color: mcolor(BASE) }]; },
      table: d => ({ head: ["Nhóm", "Loại lỗi", m, "baseline"], rows: d.rows, numFrom: 2 }),
    });
    const sc = D.models[m].scopes[scopeState.v], er = sc.errors, n = sc.pages;
    if (!n) { eBoxes[m].set(null); return; }
    const keys = Object.keys(cats).filter(k => (er.model[k] || er.baseline[k]));
    const val = (side, k) => (er[side][k] || [0, 0])[ui];
    keys.sort((a, b) => val("baseline", b) - val("baseline", a) || val("model", b) - val("model", a));
    const unit = ui ? "ký tự edit" : "lỗi", noCer = k => D.no_cer.includes(k) ? " †" : "";
    const rows = keys.map(k => ({ label: cats[k].name + noCer(k), group: cats[k].group,
      bars: [{ name: m, color: mcolor(m), val: val("model", k), text: ni(val("model", k)) }, { name: "baseline", color: mcolor(BASE), val: val("baseline", k), text: ni(val("baseline", k)) }],
      tip: `<b>${esc(cats[k].name)}</b><div class="sub-s">${esc(cats[k].group)}${D.no_cer.includes(k) ? " · không ảnh hưởng CER" : ""}</div><div class="r"><span><i class="sw" style="background:${mcolor(m)}"></i>${esc(m)}</span><b>${ni(val("model", k))} ${unit}</b></div><div class="r"><span><i class="sw" style="background:${mcolor(BASE)}"></i>baseline</span><b>${ni(val("baseline", k))} ${unit}</b></div>` }));
    const tot = side => keys.reduce((a, k) => a + (er[side][k] || [0, 0])[0], 0);
    eBoxes[m].set({ n, chart: { rows }, total: [tot("model"), tot("baseline")], rows: keys.map(k => [cats[k].group, cats[k].name, val("model", k), val("baseline", k)]) });
  });
  $("#e-foot").textContent = "† Loại lỗi không đổi CER: xuống dòng và hoa/thường (CER đã chuẩn hóa chữ thường và khoảng trắng); sai số câu chỉ ảnh hưởng ghép ô. Với đơn vị “ký tự edit” các loại này luôn bằng 0.";
}

/* ================================================================== TAB: Từng trang */
const pg = { rows: [], sort: store.get("pgSort", { k: "sid", dir: 1 }), shown: 150, f: store.get("pgF", { lop: "", bai: "", model: "", api: false, worse: false }) };
const pgCols = [["sid", "Mã trang"], ["lop", "Lớp"], ["bai", "Bài"], ["phieu", "Phiếu"], ...MODELS.map(m => ["m:" + m, m]), ["base", "Baseline"], ["delta", "Δ (model − baseline)"]];
function pgSortVal(r, k) {
  const sel = pg.f.model ? [pg.f.model] : MODELS;
  if (k.startsWith("m:")) return r.models[k.slice(2)].cer ?? Infinity;
  if (k === "base") return r.base_cer ?? Infinity;
  if (k === "delta") { const v = sel.map(m => r.models[m].delta).filter(x => x != null); return v.length ? Math.max(...v) : -Infinity; }
  return r[k];
}
function pgCell(c) {
  if (c.status === "ok") return c.cer == null ? "—" : `${nf(c.cer, 1)}%`;
  if (c.status === "error") return `<span class="pill">${ICON.error}${esc((c.error || "").replace("HTTP_", ""))}</span>`;
  return `<span class="sub-s">chưa chạy</span>`;
}
function renderPages() {
  const k = pg.sort.k, dir = pg.sort.dir;
  const rows = [...pg.rows].sort((a, b) => { const x = pgSortVal(a, k), y = pgSortVal(b, k); return (x < y ? -1 : x > y ? 1 : 0) * dir || a.sid.localeCompare(b.sid); });
  const sel = pg.f.model ? [pg.f.model] : MODELS;
  $("#pg-tbl").innerHTML = `<thead><tr>${pgCols.map(([key, l]) => `<th class="sortable ${key.startsWith("m:") || key === "base" || key === "delta" ? "n" : ""}" data-k="${key}" aria-sort="${pg.sort.k === key ? (dir > 0 ? "ascending" : "descending") : "none"}">${esc(l)}${pg.sort.k === key ? (dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead><tbody>${rows.slice(0, pg.shown).map(r => {
    const dv = sel.map(m => r.models[m].delta).filter(x => x != null), d = dv.length ? Math.max(...dv) : null;
    return `<tr tabindex="0" data-sid="${esc(r.sid)}"><td>${esc(r.sid)}</td><td>${esc(r.lop)}</td><td>${esc(r.bai)}</td><td>${esc(r.phieu)}</td>${MODELS.map(m => `<td class="n">${pgCell(r.models[m])}</td>`).join("")}<td class="n">${r.base_cer == null ? "—" : nf(r.base_cer, 1) + "%"}</td><td class="n">${d == null ? "—" : sgn(d, 1)}</td></tr>`; }).join("")}</tbody>`;
  $("#pg-info").textContent = `${rows.length} trang khớp bộ lọc` + (rows.length > pg.shown ? ` · đang hiện ${pg.shown}` : "") + (metrics && metrics.status !== "ready" ? " · CER đang tính…" : "");
  $("#pg-more").hidden = rows.length <= pg.shown;
}
async function loadPages() {
  const f = pg.f, q = new URLSearchParams({ model: f.model, lop: f.lop, bai: f.bai, filter: f.api ? "api_error" : f.worse ? "worse" : "" });
  try { const d = await getJSON("/api/pages?" + q); pg.rows = d.rows; renderPages(); if (!d.metrics_ready && active === "pages") setTimeout(loadPages, 3000); } catch { /* giữ cũ */ }
}
function buildPageControls() {
  const opt = (arr, cur) => arr.map(v => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(v)}</option>`).join("");
  $("#pg-ctl").innerHTML = `<label>Lớp <select data-f="lop"><option value="">Tất cả</option>${opt(["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"], pg.f.lop)}</select></label>
    <label>Bài <select data-f="bai"><option value="">Tất cả</option>${opt(["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"], pg.f.bai)}</select></label>
    <label>Model <select data-f="model"><option value="">Tất cả</option>${opt(MODELS, pg.f.model)}</select></label>
    <label><input type="checkbox" data-f="api" ${pg.f.api ? "checked" : ""}> Chỉ trang lỗi API</label>
    <label><input type="checkbox" data-f="worse" ${pg.f.worse ? "checked" : ""}> Model kém hơn baseline</label>`;
  $$("#pg-ctl [data-f]").forEach(el => el.addEventListener("change", () => {
    pg.f[el.dataset.f] = el.type === "checkbox" ? el.checked : el.value;
    if (el.dataset.f === "api" && el.checked) { pg.f.worse = false; $('[data-f=worse]').checked = false; }
    if (el.dataset.f === "worse" && el.checked) { pg.f.api = false; $('[data-f=api]').checked = false; }
    store.set("pgF", pg.f); pg.shown = 150; loadPages();
  }));
  $("#pg-tbl").addEventListener("click", ev => {
    const th = ev.target.closest("th[data-k]");
    if (th) { pg.sort = { k: th.dataset.k, dir: pg.sort.k === th.dataset.k ? -pg.sort.dir : 1 }; store.set("pgSort", pg.sort); return renderPages(); }
    const tr = ev.target.closest("tr[data-sid]"); if (tr) openPage(tr.dataset.sid);
  });
  $("#pg-tbl").addEventListener("keydown", ev => { const tr = ev.target.closest("tr[data-sid]"); if (tr && ev.key === "Enter") openPage(tr.dataset.sid); });
  $("#pg-more").addEventListener("click", () => { pg.shown += 150; renderPages(); });
}

/* --- ngăn chi tiết trang --- */
const diffHTML = (ops) => ops.map(([op, a, b]) => {
  const tk = arr => arr.map(t => t === "\n" ? "↵\n" : esc(t) + " ").join("");
  if (op === "equal") return tk(b);
  if (op === "insert") return `<span class="d-ins">${tk(b)}</span>`;
  if (op === "delete") return `<span class="d-del" title="GT có, model thiếu">${tk(a)}</span>`;
  return `<span class="d-rep" title="GT: ${esc(a.join(" "))}">${tk(b)}</span>`;
}).join("");
const gtHTML = segs => segs.map(([t, u]) => u ? `<mark class="u" data-tip="${esc(`<b>Không chắc</b><div>Phương án khác: ${u.alts.map(esc).join(" | ") || "—"}</div><div class='sub-s'>${esc(u.why)}</div>`)}">${esc(t)}</mark>` : esc(t)).join("");
async function openPage(sid) {
  const dr = $("#drawer"), body = $("#dr-body");
  $("#dr-title").textContent = sid; dr.hidden = false; body.innerHTML = '<div class="empty">Đang tải…</div>';
  history.replaceState(null, "", "#pages/" + sid);
  try {
    const d = await getJSON("/api/page/" + encodeURIComponent(sid));
    const runHead = r => r.status === "ok" ? `CER cả trang ${nf(r.wp.cer, 1)}% (${r.wp.edit_chars}/${r.wp.reference_chars})` : r.status === "error" ? "lỗi " + (r.error || "") : "chưa chạy";
    body.innerHTML = `<p class="note">Lớp ${esc(d.lop)} · bài ${esc(d.bai)} · phiếu ${esc(d.phieu)}. Ô GT ghép với ô model theo vị trí vật lý. Vàng gạch chân = đoạn GT không chắc; xanh = model thêm/đổi; đỏ gạch ngang = GT có mà model thiếu.</p>
    <img class="pageimg" src="/img/${encodeURIComponent(sid)}" alt="Ảnh trang ${esc(sid)}" id="pimg">
    <div class="legend" style="margin:8px 0">${d.runs.map(r => `<span><i class="lsw bar" style="background:${mcolor(r.name)}"></i>${esc(r.name)}: ${esc(runHead(r))}</span>`).join("")}</div>
    ${d.gt.map((c, i) => `<div class="cell"><h4><span>Ô ${i + 1} · câu ${esc(c.head)}</span><span class="sub-s">${c.blank ? "GT: ô trống" : ""}${c.gach_xoa.length ? " · gạch xóa: " + c.gach_xoa.map(esc).join("; ") : ""}</span></h4>
      <div class="crow"><div class="who"><b>GT v2</b></div><div class="txt">${gtHTML(c.segments) || '<span class="sub-s">(trống)</span>'}</div></div>
      ${d.runs.map(r => {
        if (r.status !== "ok") return `<div class="crow"><div class="who"><i class="dot" style="background:${mcolor(r.name)}"></i>${esc(shortModel(r.name))}</div><div class="txt sub-s">${esc(runHead(r))}</div></div>`;
        const k = r.cells[i], headBad = k.head != null && k.head !== c.head;
        return `<div class="crow"><div class="who"><i class="dot" style="background:${mcolor(r.name)}"></i>${esc(shortModel(r.name))}<div class="sub-s">${k.missing ? "thiếu ô" : `edit ${k.edit}/${k.ref}`}${headBad ? " · số câu: " + esc(k.head) : ""}</div></div><div class="txt">${k.missing ? '<span class="sub-s">(model không trả ô này)</span>' : diffHTML(k.diff) || '<span class="sub-s">(trống)</span>'}</div></div>`;
      }).join("")}</div>`).join("")}
    ${d.runs.filter(r => r.status === "ok" && (r.extras.length || r.preamble)).map(r => `<p class="note"><b>${esc(shortModel(r.name))}</b> có ${r.extras.length} ô thừa${r.preamble ? " và lời dẫn thừa" : ""}: ${esc([r.preamble, ...r.extras.map(e => "Câu " + e.head + ": " + e.text)].filter(Boolean).join(" ⏎ ").slice(0, 400))}</p>`).join("")}`;
    $("#pimg").addEventListener("click", () => { const lb = $("#lightbox"); $("img", lb).src = "/img/" + encodeURIComponent(sid); lb.hidden = false; });
  } catch (e) { body.innerHTML = `<div class="empty">Không tải được: ${esc(e.message)}</div>`; }
}
function closeDrawer() { $("#drawer").hidden = true; $("#lightbox").hidden = true; history.replaceState(null, "", "#pages"); }
$("#dr-close").addEventListener("click", closeDrawer);
$("#lightbox").addEventListener("click", () => { $("#lightbox").hidden = true; });
document.addEventListener("keydown", ev => { if (ev.key === "Escape") { if (!$("#lightbox").hidden) $("#lightbox").hidden = true; else if (!$("#drawer").hidden) closeDrawer(); } });

/* ================================================================== TAB: Kết quả */
let resData = null, rBoxes = null;
function miniMarkdown(src) {
  const inl = s => esc(s).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
  const out = []; let list = false, tbl = null;
  const flush = () => { if (list) { out.push("</ul>"); list = false; } if (tbl) { out.push(`<table>${tbl.join("")}</table>`); tbl = null; } };
  for (const line of src.split(/\r?\n/)) {
    if (/^\s*\|/.test(line)) {
      if (/^\s*\|[\s:|-]+\|\s*$/.test(line)) continue;
      const cells = line.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      if (list) { out.push("</ul>"); list = false; }
      const first = !tbl; tbl = tbl || [];
      tbl.push(`<tr>${cells.map(c => first ? `<th>${inl(c)}</th>` : `<td>${inl(c)}</td>`).join("")}</tr>`);
      continue;
    }
    if (tbl) flush();
    const h = line.match(/^(#{1,3})\s+(.*)/), li = line.match(/^\s*[-*]\s+(.*)/);
    if (h) { flush(); out.push(`<h3>${inl(h[2])}</h3>`); }
    else if (li) { if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inl(li[1])}</li>`); }
    else if (line.trim()) { if (list) flush(); out.push(`<p>${inl(line)}</p>`); }
  }
  flush(); return out.join("");
}
function runColor(run) {
  if (run.includes("gemma")) return mcolor("gemma-4-31b-it");
  if (run.includes("3.5")) return mcolor("gemini-3.5-flash-lite");
  if (run.includes("3.1") || run.startsWith("baseline_v1")) return mcolor("gemini-3.1-flash-lite");
  return mcolor(BASE);
}
function renderResults() {
  const d = resData; if (!d) return;
  const g = d.grid;
  $("#r-grid").innerHTML = g.length ? `<thead><tr><th>Cấu hình</th><th>Thinking</th><th>Temp</th><th>Res</th><th class="n">CER cả trang %</th><th class="n">CER theo nghĩa %</th><th class="n">Lọt gạch xóa</th><th class="n">Bịa ô trống</th><th class="n">Lỗi</th><th class="n">Token</th></tr></thead><tbody>${g.map(r => `<tr><td>${esc(r.tag)}</td><td>${esc(r.thinking)}</td><td>${esc(r.temperature)}</td><td>${esc(r.media_resolution)}</td><td class="n">${nf(r.whole_page_cer)}</td><td class="n">${nf(r.content_semantic_cer)}</td><td class="n">${ni(r.crossout_leak)}</td><td class="n">${ni(r.blank_filled)}</td><td class="n">${ni(r.failures)}</td><td class="n">${ni(r.tokens)}</td></tr>`).join("")}</tbody>` : "<tbody><tr><td>Chưa có grid.csv</td></tr></tbody>";
  $("#r-decision").innerHTML = d.decision ? miniMarkdown(d.decision) : '<div class="empty">Chưa có DECISION.md</div>';
  const scopes = [...new Set(d.comparison.map(r => r.scope))], sel = $("#r-scope");
  if (!sel.options.length) { sel.innerHTML = scopes.map(s => `<option>${esc(s)}</option>`).join(""); sel.value = store.get("rScope", scopes[0]); sel.addEventListener("change", () => { store.set("rScope", sel.value); renderResults(); }); }
  const rows = d.comparison.filter(r => r.scope === sel.value);
  $("#r-comp").innerHTML = `<thead><tr><th>Run</th><th class="n">Trang</th><th class="n">OK</th><th class="n">Cả trang %</th><th class="n">Nguyên văn %</th><th class="n">Tương đương %</th><th class="n">Theo nghĩa %</th><th class="n">Ô fallback</th></tr></thead><tbody>${rows.map(r => `<tr><td>${esc(r.run)}</td><td class="n">${ni(r.pages)}</td><td class="n">${ni(r.successful_pages)}</td><td class="n">${nf(r.whole_page_cer_pct)}</td><td class="n">${nf(r.content_verbatim_cer_pct)}</td><td class="n">${nf(r.content_eq_diagnostic_cer_pct)}</td><td class="n">${nf(r.content_semantic_cer_pct)}</td><td class="n">${ni(r.content_semantic_fallback_cells)}</td></tr>`).join("")}</tbody>`;
  const SC = "all_pages_failed_or_missing_as_empty", cr = d.comparison.filter(r => r.scope === SC);
  if (!rBoxes) {
    $("#r-charts").innerHTML = `<div id="rc-1"></div><div id="rc-2"></div>`;
    const mk = (id, title, key) => chartBox($(id), { title, cap: "phạm vi: mọi trang, trang lỗi/thiếu tính là rỗng", legendBar: true,
      render: (el, c) => { hbars(el, c.chart); return []; },
      table: c => ({ head: ["Run", "CER %"], rows: c.rows }) });
    rBoxes = [mk("#rc-1", "CER theo nghĩa (content_semantic)", "content_semantic_cer_pct"), mk("#rc-2", "CER cả trang (whole_page)", "whole_page_cer_pct")];
  }
  const mkData = key => cr.length ? { chart: { rows: cr.map(r => ({ label: r.run, group: "", bars: [{ name: r.run, color: runColor(r.run), val: r[key], text: nf(r[key], 1) }], tip: `<b>${esc(r.run)}</b><div class="r"><span>CER</span><b>${nf(r[key])}%</b></div>` })) }, rows: cr.map(r => [r.run, nf(r[key])]) } : null;
  rBoxes[0].set(mkData("content_semantic_cer_pct")); rBoxes[1].set(mkData("whole_page_cer_pct"));
}
async function loadResults() { try { resData = await getJSON("/api/results"); renderResults(); } catch { /* giữ cũ */ } }

/* ================================================================== TAB: GT v2.1 */
async function loadGT() {
  let d; try { d = await getJSON("/api/gt"); } catch { return; }
  const tile = (k, v, s = "") => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  const adj = d.adjudication, cpx = d.can_phan_xu;
  $("#gt-tiles").innerHTML = tile("Đọc mù lần 2", ni(d.blind_cells) + " <small>ô</small>", `${ni(d.blind_pages)} trang`) +
    tile("Phương án thêm (blind_read_2)", ni(d.alt_total), `${ni(d.alt_items)} đoạn · ${ni(d.alt_cells)} ô · ${ni(d.alt_pages)} trang`) +
    tile("Cần phân xử", ni(cpx.total) + " <small>ô</small>", `tự động giữ GT (R15): ${ni(d.auto_keep_gt)}`) +
    tile("Phân xử", adj.status === "done" ? "Đã xong" : "Chưa phân xử", adj.status === "done" ? "" : `${ni(adj.pending_human)} ô chờ người quyết`);
  const reasonName = { outside_span: "Khác nằm ngoài đoạn không chắc", malformed_uncertainty: "Nhãn không chắc sai định dạng", empty_alternative: "Phương án rỗng", too_many_variants: "Quá nhiều tổ hợp" };
  const reasons = Object.entries(cpx.by_reason).sort((a, b) => b[1] - a[1]);
  const adjHTML = adj.status === "done"
    ? `<table class="tbl"><thead><tr><th>Quyết định</th><th class="n">Số ô</th></tr></thead><tbody>${Object.entries(adj.counts).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="n">${ni(v)}</td></tr>`).join("")}<tr><td>chưa quyết</td><td class="n">${ni(adj.undecided)}</td></tr><tr><td>bỏ qua</td><td class="n">${ni(adj.skipped)}</td></tr><tr><td>bị từ chối</td><td class="n">${ni(adj.refused)}</td></tr></tbody></table>`
    : `<p>Chưa phân xử: chưa có <code>ground_truth_adjudicated.jsonl</code> kèm nhật ký.</p>`;
  $("#gt-cards").innerHTML = `<article class="card"><h3>Ô cần phân xử theo lý do</h3><div class="tablewrap" style="margin-top:8px"><table class="tbl"><thead><tr><th>Lý do</th><th class="n">Số ô</th></tr></thead><tbody>${reasons.map(([k, v]) => `<tr><td>${esc(reasonName[k] || k)} <span class="sub-s">${esc(k)}</span></td><td class="n">${ni(v)}</td></tr>`).join("")}</tbody></table></div></article>
    <article class="card"><h3>Trạng thái phân xử</h3><div style="margin-top:8px">${adjHTML}</div>${d.adjudication_url ? `<p><a href="${esc(d.adjudication_url)}" target="_blank" rel="noopener">Mở trang phân xử (adjudication.html)</a></p>` : ""}</article>`;
}

/* ================================================================== điều khiển tab + vòng làm mới */
const TABS = {
  overview: { load: () => { if (progress) renderOverview(progress); } },
  history: { load: loadHistory, every: 30 },
  metrics: { load: () => { mountScopeOnce(); loadMetrics(); }, every: 15 },
  errors: { load: () => { mountScopeOnce(); mountUnitOnce(); loadMetrics(); }, every: 15 },
  pages: { load: () => { if (!$("#pg-ctl").firstChild) buildPageControls(); loadPages(); }, every: 30 },
  results: { load: loadResults, every: 60 },
  gt: { load: loadGT, every: 60 },
};
let active = null, scopeMounted = false, unitMounted = false;
function mountScopeOnce() {
  if (scopeMounted) return; scopeMounted = true;
  mountScope($("#scope-m"), () => { renderMetrics(); renderErrors(); });
  mountScope($("#scope-e"), () => { renderMetrics(); renderErrors(); });
}
function mountUnitOnce() {
  if (unitMounted) return; unitMounted = true;
  const host = $("#unit-e"), U = [["count", "Số lỗi"], ["edit", "Ký tự edit"]];
  host.innerHTML = U.map(([k, l]) => `<button data-u="${k}" aria-pressed="${unitState.v === k}">${l}</button>`).join("");
  $$("button", host).forEach(b => b.addEventListener("click", () => { unitState.v = b.dataset.u; store.set("unit", unitState.v); $$("button", host).forEach(x => x.setAttribute("aria-pressed", x.dataset.u === unitState.v)); renderErrors(); }));
}
function activate(name, fromHash) {
  if (!TABS[name]) name = "overview";
  active = name;
  $$(".tab").forEach(s => s.hidden = s.id !== "tab-" + name);
  $$(".tabs button").forEach(b => { const on = b.dataset.tab === name; b.setAttribute("aria-selected", on); if (on) b.scrollIntoView({ block: "nearest", inline: "center" }); });
  store.set("tab", name);
  if (!fromHash) history.replaceState(null, "", "#" + name);
  TABS[name].load();
}
$$(".tabs button").forEach(b => b.addEventListener("click", () => activate(b.dataset.tab)));
let tickN = 0;
setInterval(() => {
  tickN++;
  if (document.hidden) return;
  if (tickN % 5 === 0) loadProgress();
  const t = TABS[active];
  if (t && t.every && tickN % t.every === 0) t.load();
}, 1000);
(async function init() {
  const h = location.hash.slice(1).split("/");
  const start = TABS[h[0]] ? h[0] : store.get("tab", "overview");
  await loadProgress();
  activate(start, true);
  if (h[0] === "pages" && h[1]) { try { openPage(decodeURIComponent(h[1])); } catch { /* hash hỏng: bỏ qua */ } }
})();
