"""Build a self-contained viewer for saved vLLM length-limited completions."""

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

RECORD = re.compile(
    r"(?:^|/)(puppeteer_budget|tree_grpo|puppeteer)/(aime25|train)/[0-9]+\.json$"
)


def records(source):
    if source.is_dir():
        for path in sorted(source.glob("*/*/*.json")):
            if match := RECORD.fullmatch(path.relative_to(source).as_posix()):
                yield *match.groups(), json.loads(path.read_bytes())
    else:
        with zipfile.ZipFile(source) as archive:
            files = [
                (name, m)
                for name in sorted(archive.namelist())
                if (m := RECORD.search(name))
            ]
            if len({name[: m.start()] for name, m in files}) > 1:
                raise SystemExit("压缩包中有多组实验，请指定一个解压后的实验目录。")
            for name, match in files:
                yield *match.groups(), json.loads(archive.read(name))


def collect(source):
    data = []
    total = 0
    for method, split, row in records(source):
        seen = {}
        calls = row["generations"]
        total += len(calls)
        for i, call in enumerate(calls):
            text = call["output"]
            first = seen.setdefault(text, i)
            if not call["truncated"]:
                continue
            data.append(
                {
                    "method": method,
                    "split": "AIME25" if split == "aime25" else "AIME24",
                    "id": row["id"],
                    "call": i,
                    "agent": call["agent"],
                    "kind": call["kind"],
                    "tokens": call["completion"],
                    "prompt": call["prompt"],
                    "text": text,
                    "duplicate": first if first != i else None,
                    "result": "答对" if row["ok"] else "答错",
                    "marker": "有答案标记"
                    if ("FINAL ANSWER:" in text or r"\boxed{" in text)
                    else "无答案标记",
                }
            )
    if not total:
        raise SystemExit("未找到已完成题目的 generations 记录。")
    return data, total


PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>AIME · 截断原文</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#18293c;font:14px/1.55 system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:22px}h1{font-size:24px;letter-spacing:1px;margin:0}
header,.bar,.actions{display:flex;gap:9px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}p{color:#58697b;margin:5px 0 16px}
select,input,button{font:inherit;color:inherit;padding:7px 10px;background:white;border:1px solid #cfd7e1;border-radius:7px}
button,select{cursor:pointer}input{min-width:150px;flex:1}button:hover{background:#e7f4f4}
section{display:grid;grid-template-columns:310px minmax(0,1fr);gap:16px;margin-top:15px;height:calc(100vh - 174px);min-height:440px}
nav,article{background:white;border:1px solid #dbe3ec;border-radius:10px;overflow:hidden}nav{overflow:auto;padding:5px}
nav button{display:block;text-align:left;width:100%;border:none;border-radius:5px;padding:10px 12px;border-bottom:1px solid #edf1f5}
nav button.active{background:#e0f2ef;box-shadow:inset 3px 0 #007a72;color:#075f57}
small{display:block;color:#536578;font-size:12px}article{display:flex;flex-direction:column}
.actions{padding:15px 20px 6px}b{font-size:16px;margin-right:auto}#meta{padding:0 20px 12px;color:#406070;border-bottom:1px solid #e4eaf1}
pre{overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 ui-monospace,monospace;margin:0;padding:20px 25px}
#end{margin-top:20px;color:#a64815;font:13px system-ui;display:block;background:#fff4e7;padding:9px}
#count{font-weight:600;color:#00766e}@media(max-width:820px){section{display:flex;flex-direction:column;height:auto}nav{height:165px}article{height:70vh}main{padding:12px}}
</style><main>
<header><h1>AIME · 截断原文</h1><span id="count"></span></header>
<p>调用索引从 0 开始。每条展示日志中保存的全部生成文本。题目对错取最终投票结果，答案标记只检查 FINAL ANSWER: 或 \boxed{。</p>
<div class="bar" id="filters"><input id="search" placeholder="搜索题号或原文" aria-label="搜索题号或原文"></div>
<section><nav id="list"></nav><article><div class="actions"><b id="title"></b><button id="top">开头</button><button id="bottom">截断处 ↓</button></div>
<div id="meta"></div><pre id="raw"><span id="body"></span><span id="end">生成在这里达到长度上限</span></pre></article></section></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const el=id=>document.getElementById(id), {rows,total}=JSON.parse(el('data').textContent);
const filters=[], label={tree_grpo:"Tree-GRPO",puppeteer_budget:"Puppeteer-Budget",puppeteer:"Puppeteer"};
for (const [key,name] of Object.entries({split:'全部数据集',method:'全部方法',agent:'全部 Agent',kind:'全部调用',result:'题目对错',marker:'答案标记'})){
 const s=document.createElement('select');s.setAttribute('aria-label',name);s.add(new Option(name,''));
 for (const x of [...new Set(rows.map(r=>r[key]))].sort())s.add(new Option(label[x]||x,x));
 filters.push([key,s]);el('filters').insertBefore(s,el('search'));s.onchange=draw;
}
function show(r,button){
 el('list').querySelector('.active')?.classList.remove('active');button?.classList.add('active');
 el('title').textContent=r? r.id+' · #'+r.call+' · '+r.agent:'没有匹配记录';
 el('meta').textContent=r?[label[r.method],r.kind,'输入 '+r.prompt+' / 输出 '+r.tokens+' tokens',r.result,r.marker,r.duplicate===null?'':'与本题 #'+r.duplicate+' 完全相同'].filter(Boolean).join('　'):'';
 el('body').textContent=r?.text||'';el('end').style.display=r?'block':'none';el('raw').scrollTop=0;
}
function draw(){
 const q=el('search').value.trim().toLowerCase();
 const items=rows.filter(r=>filters.every(([k,s])=>!s.value||r[k]===s.value)&&(!q||r.id.toLowerCase().includes(q)||r.text.toLowerCase().includes(q)));
 el('count').textContent='筛选 '+items.length+' 条　·　共 '+rows.length+' 次截断 / '+total+' 次生成';
 const list=el('list');list.replaceChildren();
 for(const r of items){
  const b=document.createElement('button'),small=document.createElement('small');
  b.textContent=r.id+'  #'+r.call+'  ·  '+r.agent;
  small.textContent=label[r.method]+'  /  '+r.kind+(r.duplicate===null?'':'  ·  重复');
  b.append(small);b.onclick=()=>show(r,b);list.append(b);
 }
 list.scrollTop=0;show(items[0],list.firstElementChild);
}
el('search').oninput=draw;el('top').onclick=()=>el('raw').scrollTop=0;
el('bottom').onclick=()=>el('raw').scrollTop=el('raw').scrollHeight;
draw();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="实验目录或单次实验 ZIP")
    parser.add_argument("-o", "--output", type=Path, default=Path("truncations.html"))
    args = parser.parse_args()
    if (
        args.output.suffix.lower() != ".html"
        or args.output.resolve() == args.source.resolve()
    ):
        parser.error("请选择独立的 .html 输出文件")
    rows, total = collect(args.source)
    payload = json.dumps({"rows": rows, "total": total}, ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    args.output.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"{len(rows)}/{total} 次生成截断 → {args.output}")
    for key, n in sorted(
        Counter((r["split"], r["method"], r["kind"]) for r in rows).items()
    ):
        print(*key, n)
