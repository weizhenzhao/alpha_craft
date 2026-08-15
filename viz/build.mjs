// 构建脚本：用 esbuild 把 app/main.js 及其依赖打包成单文件 dist/bundle.js，
// 并生成 dist/index.html（把 <script type=module src=/app/main.js> 换成 <script src=/dist/bundle.js>）。
// 开发时仍用原生 ESM（index.html 直接加载 /app/main.js），无需本脚本。
import * as esbuild from "esbuild";
import { readFileSync, writeFileSync, mkdirSync, existsSync, copyFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const SRC = join(__dirname, "app", "main.js");
const DIST = join(__dirname, "dist");
const BUNDLE = join(DIST, "bundle.js");
const INDEX_SRC = join(__dirname, "index.html");
const INDEX_DIST = join(DIST, "index.html");

if (!existsSync(join(__dirname, "node_modules", "esbuild"))) {
  console.error("esbuild 未安装，请先运行: npm install");
  process.exit(1);
}

console.log("[1/3] esbuild 打包 app/main.js -> dist/bundle.js ...");
await esbuild.build({
  entryPoints: [SRC],
  bundle: true,
  format: "iife",        // 立即执行函数，不需要 type=module
  target: "es2020",
  minify: true,
  sourcemap: false,
  outfile: BUNDLE,
  banner: { js: "// alpha_craft viz bundle — auto-generated, do not edit" },
  logLevel: "info",
});

console.log("[2/3] 生成 dist/index.html（替换 script 标签）...");
let html = readFileSync(INDEX_SRC, "utf-8");
// 开发版：<script type="module" src="/app/main.js?v=35"></script>
// 生产版：<script src="/dist/bundle.js"></script>
html = html.replace(
  /<script\s+type="module"\s+src="\/app\/main\.js[^"]*"><\/script>/,
  '<script src="/dist/bundle.js"></script>',
);
mkdirSync(DIST, { recursive: true });
writeFileSync(INDEX_DIST, html, "utf-8");

console.log("[3/3] 复制 plotly.min.js 到 dist/ ...");
copyFileSync(join(__dirname, "plotly.min.js"), join(DIST, "plotly.min.js"));
// 生产 index.html 里 plotly 路径是 /plotly.min.js，需改成 /dist/plotly.min.js
let prodHtml = readFileSync(INDEX_DIST, "utf-8");
prodHtml = prodHtml.replace('/plotly.min.js', '/dist/plotly.min.js');
writeFileSync(INDEX_DIST, prodHtml, "utf-8");

console.log("\n✓ 构建完成。产物在 viz/dist/：");
console.log("  - dist/bundle.js      (打包+压缩后的前端)");
console.log("  - dist/plotly.min.js  (复制)");
console.log("  - dist/index.html     (生产版入口)");
console.log("\n部署方式：");
console.log("  1. 生产环境用同一个 server.py（已加 /dist/ 路由）");
console.log("  2. 浏览器访问 http://localhost:8765/dist/index.html");
console.log("  3. 或把 dist/index.html 设为默认首页");
console.log("\n开发方式（不变）：npm run dev  →  http://localhost:8765/  (原生 ESM)");
