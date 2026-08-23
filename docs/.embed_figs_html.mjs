// 将提取的研报图表以 base64 嵌入 HTML 详情页
import fs from "node:fs";

const HTML = "/Volumes/Elements/alpha_craft/docs/quantsplaybook-review.html";
const FIGS = "/Volumes/Elements/alpha_craft/docs/.qp_figs.json";
const FIGDIR = "/Volumes/Elements/alpha_craft/docs/.qp_figs";

let html = fs.readFileSync(HTML, "utf8");

// ---- 幂等:先清除旧注入(用 indexOf 精确定位,避免正则被 base64 干扰) ----
function removeBlock(marker, endMarker, all = true) {
  let guard = 0;
  while (guard++ < 10) {
    const i = html.indexOf(marker);
    if (i < 0) break;
    const j = html.indexOf(endMarker, i);
    if (j < 0) break;
    html = html.slice(0, i) + html.slice(j + endMarker.length);
    if (!all) break;
  }
}
// 1. 数据块: const FIGS_DATA = {...}; 到 'const BY_ID'(缩进可能是 4 或 8 空格)
{
  let i = html.indexOf("const FIGS_DATA = {");
  while (i >= 0) {
    const j = html.indexOf("const BY_ID", i);
    if (j < 0) break;
    // 回退到 BY_ID 前的空白开头
    let k = j;
    while (k > 0 && html[k - 1] === " ") k--;
    html = html.slice(0, i) + html.slice(k);
    i = html.indexOf("const FIGS_DATA = {");
  }
}
// 2. 事件委托块
{
  const m = '\n    document.addEventListener("click", (e) => {';
  const end = '});\n    function route() {';
  let i = html.indexOf(m);
  while (i >= 0) {
    const j = html.indexOf(end, i);
    if (j < 0) break;
    html = html.slice(0, i) + "\n    function route() {" + html.slice(j + end.length);
    i = html.indexOf(m);
  }
}
// 3. renderPaper 内的图示渲染块:旧格式 'if (FIGS_DATA[r.id]) {' 与新格式 'const figKeys' 都要清
{
  for (const startMarker of ["      const figKeys = [r.id, r.id + \"-2\"];", "      if (FIGS_DATA[r.id]) {"]) {
    let i = html.indexOf(startMarker);
    while (i >= 0) {
      const j = html.indexOf("      return out;", i);
      if (j < 0) break;
      html = html.slice(0, i) + "      return out;" + html.slice(j + "      return out;".length);
      i = html.indexOf(startMarker);
    }
  }
}
// 4. CSS 块
removeBlock("    /* ===== 研报图示 ===== */", "  </style>", true);
// 清掉残留的孤立 </style> 之外内容已由 removeBlock 保证;再保险检查
{
  const marker = "const FIGS_DATA";
  const n = html.split(marker).length - 1;
  if (n !== 0) throw new Error("清理后仍有 FIGS_DATA 残留: " + n);
}

const figs = JSON.parse(fs.readFileSync(FIGS, "utf8"));

// 1. 构造 FIGS_DATA: id -> dataURL;feat-dist 合并条目挂第二张图
const figData = {};
for (const [rid, info] of Object.entries(figs)) {
  const p = `${FIGDIR}/${info.file}`;
  if (!fs.existsSync(p)) continue;
  const buf = fs.readFileSync(p);
  figData[rid] = {
    data: "data:image/png;base64," + buf.toString("base64"),
    page: info.page,
  };
}
if (figData["feat-dist2"]) {
  figData["feat-dist-2"] = { data: figData["feat-dist2"].data, page: figData["feat-dist2"].page };
}

// 2. 注入数据(在 TEXTS 注入之后)
const anchor = "    const BY_ID = Object.fromEntries(R.map((r) => [r.id, r]));";
if (!html.includes(anchor)) throw new Error("anchor missing");
const figJs = "const FIGS_DATA = " + JSON.stringify(figData) + ";\n\n    ";
html = html.replace(anchor, figJs + anchor);

// 3. renderPaper 里追加图示板块(在全文板块之后);点击缩放用事件委托
const renderPaperOld = "      return out;\n    }\n    function renderExample(r) {";
if (!html.includes(renderPaperOld)) throw new Error("renderPaper anchor missing");
const renderPaperNew = `      const figKeys = [r.id, r.id + "-2"];
      const figsArr = figKeys.map((k) => [k, FIGS_DATA[k]]).filter((p) => p[1]);
      if (figsArr.length) {
        out += '<div class="section figsec"><h3><span class="sec-icon">&#9635;</span>研报图示' + (figsArr.length > 1 ? '(' + figsArr.length + ' 张)' : '') + '</h3>';
        for (const [k, f] of figsArr) {
          out += '<div class="fig-wrap"><div class="fig-page-tag">原报告第 ' + f.page + ' 页</div><img class="qp-fig" src="' + f.data + '" alt="report figure" loading="lazy" /></div>';
        }
        out += '<p class="fig-note">点击图片可放大 / 缩小。图为原研报核心实证结果(净值/分组/IC 等),帮助理解因子效果。</p></div>';
      }
      return out;
    }
    function renderExample(r) {`;
html = html.replace(renderPaperOld, renderPaperNew);

// 3b. 事件委托 + 目录高亮(追加到 route() 之前)
const routeAnchor = "    function route() {";
if (!html.includes(routeAnchor)) throw new Error("route anchor missing");
html = html.replace(
  routeAnchor,
  `    document.addEventListener("click", (e) => {
      if (e.target && e.target.classList && e.target.classList.contains("qp-fig")) {
        e.target.classList.toggle("zoomed");
      }
    });
    function route() {`
);

// 4. 图示板块 CSS(插到 .paper-text 规则后)
const cssAnchor = "  </style>";
const figCSS = `    /* ===== 研报图示 ===== */
    .section.figsec { background: #fffef9; }
    .fig-wrap { text-align: center; margin: 8px 0; position: relative; }
    .fig-page-tag {
      display: inline-block; font-size: 11px; color: var(--faint);
      background: var(--warm, #fff3d6); border-radius: 10px; padding: 1px 10px; margin-bottom: 4px;
    }
    .fig-wrap img {
      max-width: 100%; max-height: 480px;
      border: 1px solid var(--line-strong); border-radius: 10px;
      box-shadow: var(--shadow); cursor: zoom-in;
      transition: max-height 0.2s ease;
      background: #fff;
    }
    .fig-wrap img.zoomed {
      max-height: none; max-width: 100%; cursor: zoom-out;
    }
    .fig-note { font-size: 12px; color: var(--faint); text-align: center; margin-top: 6px; }
  </style>`;
html = html.replace(cssAnchor, figCSS);

// 5. 注入完成后自检:不允许出现两份
if ((html.match(/const FIGS_DATA/g) || []).length !== 1) {
  throw new Error("FIGS_DATA 注入次数异常: " + (html.match(/const FIGS_DATA/g) || []).length);
}

fs.writeFileSync(HTML, html);
console.log("HTML 嵌入完成:", (fs.statSync(HTML).size / 1024 / 1024).toFixed(2), "MB,", Object.keys(figData).length, "张图");
