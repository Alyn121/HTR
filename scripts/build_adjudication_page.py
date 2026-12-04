"""Build a local, self-contained HTML page for adjudicating GT vs blind-read cells.

Input : can_phan_xu.json ([{sample_id, cell, gt, blind, reason}]) + review_queue.json
        (crop_path/page_path per (sample_id, cell)).
Output: adjudication.html (inline JS/CSS, images by relative path, no network) and
        adjudication_decisions_template.json.

Controller ruling R15: entries with semantic_key(gt) == semantic_key(blind) are
auto-resolved `keep_gt` -- no card; they are pre-decided in the exported decisions.

CLI: python -X utf8 -m scripts.build_adjudication_page [--out PATH]
"""
import argparse
import difflib
import html
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import normalize_text  # noqa: E402
from src.semantic_key import semantic_key  # noqa: E402

DRAFT = ROOT / "data" / "baigiai_gt_v2_1" / "draft"
QUEUE = ROOT / "data" / "baigiai_gt_v2_1" / "review_queue.json"
AUTO_NOTE = "tự động (R15): semantic_key(gt) == semantic_key(blind)"


def _tokens(text):
    return re.findall(r"(\S+)(\s*)", text or "")


def diff_html(gt, blind):
    """(gt_html, blind_html): original text, differing words wrapped in <mark>."""
    g, b = _tokens(gt), _tokens(blind)
    ops = difflib.SequenceMatcher(None, [normalize_text(t) for t, _ in g],
                                  [normalize_text(t) for t, _ in b], autojunk=False).get_opcodes()

    def render(toks, ranges):
        out = []
        for i, (t, sep) in enumerate(toks):
            piece = html.escape(t)
            out.append((f"<mark>{piece}</mark>" if any(a <= i < z for a, z in ranges) else piece)
                       + html.escape(sep))
        return "".join(out)

    gr = [(i1, i2) for tag, i1, i2, _, _ in ops if tag != "equal"]
    br = [(j1, j2) for tag, _, _, j1, j2 in ops if tag != "equal"]
    return render(g, gr), render(b, br)


def _rel(path, base_dir, root=ROOT):
    if not path:
        return ""
    p = Path(root) / path
    return quote(os.path.relpath(p, base_dir).replace("\\", "/"))


def split_entries(entries):
    auto = [e for e in entries if semantic_key(e["gt"]) == semantic_key(e["blind"])]
    cards = [e for e in entries if semantic_key(e["gt"]) != semantic_key(e["blind"])]
    return cards, auto


CSS = """
:root{--bg:#f6f7f9;--fg:#1c1f24;--card:#fff;--bd:#cfd4dc;--mark:#ffd54a;--ok:#1b7f3b}
@media (prefers-color-scheme:dark){:root{--bg:#16181c;--fg:#e8eaed;--card:#22252b;--bd:#3a3f48;--mark:#8a6d00;--ok:#4cc26f}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--bd);padding:8px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
main{max-width:1100px;margin:0 auto;padding:12px 16px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px;margin:12px 0}
.card.done{border-left:5px solid var(--ok)}
.meta{font-size:13px;opacity:.75;margin-bottom:6px}
.crop{max-width:100%;max-height:260px;border:1px solid var(--bd);cursor:zoom-in;background:#fff}
.txt{white-space:pre-wrap;font-family:Consolas,monospace;border:1px solid var(--bd);border-radius:6px;padding:6px 8px;margin:4px 0}
mark{background:var(--mark);color:inherit;border-radius:2px}
label.opt{display:inline-block;margin:4px 14px 4px 0;cursor:pointer}
textarea,input[type=text]{width:100%;box-sizing:border-box;font:inherit;margin-top:4px}
button{font:inherit;padding:4px 12px;cursor:pointer}
"""

JS = """
const KEY='adjudication_v2_1';
const DATA=JSON.parse(document.getElementById('data').textContent);
let S={};
try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function cid(c){return c.sample_id+'|'+c.cell}
const GT={};DATA.cards.forEach(c=>GT[cid(c)]=c.gt);
function isDone(id){const s=S[id];return !!(s&&s.decision&&(s.decision!=='edit'||((s.text||'').length&&s.text!==GT[id])))}
function refresh(){
  let n=0;
  document.querySelectorAll('.card').forEach(el=>{
    const d=isDone(el.dataset.id);n+=d?1:0;el.classList.toggle('done',d);
    el.hidden=document.getElementById('onlyTodo').checked&&d;
    el.querySelector('.editbox').hidden=!(S[el.dataset.id]&&S[el.dataset.id].decision==='edit');
  });
  document.getElementById('counter').textContent=n+' / '+DATA.cards.length+' đã quyết định';
}
function upd(id,k,v){(S[id]=S[id]||{})[k]=v;save();refresh()}
document.querySelectorAll('.card').forEach(el=>{
  const id=el.dataset.id,s=S[id]||{};
  el.querySelectorAll('input[type=radio]').forEach(r=>{r.checked=(s.decision===r.value);r.onchange=()=>upd(id,'decision',r.value)});
  const t=el.querySelector('.edittext'),n=el.querySelector('.note');
  t.value=s.text!==undefined?s.text:t.dataset.init;n.value=s.note||'';
  t.oninput=()=>upd(id,'text',t.value);n.oninput=()=>upd(id,'note',n.value);
});
document.getElementById('onlyTodo').onchange=refresh;
document.getElementById('export').onclick=()=>{
  const out=DATA.auto.map(a=>({sample_id:a.sample_id,cell:a.cell,decision:'keep_gt',note:a.note}));
  DATA.cards.forEach(c=>{
    const s=S[cid(c)]||{},o={sample_id:c.sample_id,cell:c.cell,decision:s.decision||'',blind:c.blind};
    if(o.decision==='edit')o.text=(s.text!==undefined&&s.text!==c.gt)?s.text:'';
    if(s.note)o.note=s.note;
    out.push(o);
  });
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
  a.download='decisions.json';a.click();
};
refresh();
"""

OPTS = [("keep_gt", "GT đúng"), ("use_blind", "Bản đọc mù đúng"),
        ("both", "Ảnh mơ hồ (giữ GT + thêm bản mù)"), ("edit", "Tự nhập bản đúng"), ("skip", "Bỏ qua")]


def _card(e, q, base_dir, idx, root=ROOT):
    gt_h, bl_h = diff_html(e["gt"], e["blind"])
    crop, page = _rel(q.get("crop_path"), base_dir, root), _rel(q.get("page_path"), base_dir, root)
    img = (f'<a href="{page}" target="_blank" title="Mở ảnh cả trang"><img class="crop" src="{crop}" '
           f'alt="crop"></a>' if crop else "<i>(thiếu ảnh)</i>")
    opts = "".join(f'<label class="opt"><input type="radio" name="r{idx}" value="{v}"> {html.escape(t)}</label>'
                   for v, t in OPTS)
    return (f'<section class="card" data-id="{html.escape(e["sample_id"])}|{e["cell"]}">'
            f'<div class="meta"><b>{html.escape(e["sample_id"])}</b> &middot; ô {e["cell"]} &middot; '
            f'lý do: {html.escape(e["reason"])}</div>{img}'
            f'<div class="meta">GT (khung đã chốt)</div><div class="txt">{gt_h}</div>'
            f'<div class="meta">Bản đọc mù</div><div class="txt">{bl_h}</div>'
            f'<div>{opts}</div>'
            f'<div class="editbox" hidden>Bản đúng:<textarea class="edittext" rows="3" '
            f'data-init="{html.escape(e["gt"], quote=True)}"></textarea></div>'
            f'<input type="text" class="note" placeholder="Ghi chú (tuỳ chọn)"></section>')


def build_page(entries, queue, out_path, root=ROOT):
    """Write HTML + decisions template; return (n_cards, n_auto)."""
    out_path = Path(out_path)
    base_dir = out_path.parent
    qmap = {(q["sample_id"], q["cell"]): q for q in queue}
    cards, auto = split_entries(entries)
    auto_d = [{"sample_id": e["sample_id"], "cell": e["cell"], "note": AUTO_NOTE} for e in auto]
    data = {"cards": [{k: e[k] for k in ("sample_id", "cell", "gt", "blind")} for e in cards], "auto": auto_d}
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    body = "".join(_card(e, qmap.get((e["sample_id"], e["cell"]), {}), base_dir, i, root)
                   for i, e in enumerate(cards))
    page = (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Phân xử GT</title>'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head>'
            f'<body><header><b>Phân xử GT v2.1</b><span id="counter"></span>'
            f'<label><input type="checkbox" id="onlyTodo"> Chỉ hiện chưa quyết định</label>'
            f'<button id="export">Xuất quyết định</button>'
            f'<span class="meta">{len(auto)} ô tự giải quyết (R15) sẽ được xuất là keep_gt</span></header>'
            f'<main>{body}</main><script id="data" type="application/json">{blob}</script>'
            f'<script>{JS}</script></body></html>')
    out_path.write_text(page, encoding="utf-8")
    template = [dict(a, decision="keep_gt") for a in auto_d] + \
               [{"sample_id": e["sample_id"], "cell": e["cell"], "decision": ""} for e in cards]
    out_path.with_name("adjudication_decisions_template.json").write_text(
        json.dumps(template, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(cards), len(auto)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default=str(DRAFT / "can_phan_xu.json"))
    ap.add_argument("--queue", default=str(QUEUE))
    ap.add_argument("--out", default=str(DRAFT / "adjudication.html"))
    a = ap.parse_args(argv)
    entries = json.loads(Path(a.entries).read_text(encoding="utf-8"))
    queue = json.loads(Path(a.queue).read_text(encoding="utf-8"))
    n, n_auto = build_page(entries, queue, a.out)
    missing = [q for q in queue if not (ROOT / q["crop_path"]).exists()]
    print(f"{n} cards, {n_auto} auto keep_gt (R15) -> {a.out}; {len(missing)} crops missing")


if __name__ == "__main__":
    main()
