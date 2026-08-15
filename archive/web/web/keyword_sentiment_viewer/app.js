/**
 * 单栏分页加载：默认仅首屏一页；每页 PAGE_SIZE 条，滑到底再加载下一页。无顶栏；默认连接 SSE。
 */
(function () {
  const PAGE_SIZE = 10;

  let allModelItems = [];
  let contentMap = {};
  /** SSE 推到前端的条目，点开详情后即移除高亮（news_id 字符串） */
  const unreadLiveNewsIds = new Set();

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatNextDayLine(st) {
    const pct = st.next_day_pct;
    const d = st.next_trade_date;
    if (pct == null || pct === "" || Number.isNaN(Number(pct))) {
      return `<p class="next-day muted">次日涨跌幅：—</p>`;
    }
    const n = Number(pct);
    const sign = n > 0 ? "+" : "";
    const cls = n > 0 ? "up" : n < 0 ? "down" : "flat";
    const datePart = d
      ? ` <span class="next-day-date">（${escapeHtml(String(d))} 收盘）</span>`
      : "";
    return `<p class="next-day ${cls}">次日涨跌幅：${sign}${n.toFixed(2)}%${datePart}</p>`;
  }

  function dirFromImpact(impact) {
    const im = String(impact || "").toLowerCase();
    if (im === "positive") return { dir: "看涨", dirCls: "up", label: "大模型·正向" };
    if (im === "negative") return { dir: "看跌", dirCls: "down", label: "大模型·负向" };
    if (im === "neutral") return { dir: "中性", dirCls: "neutral", label: "大模型·中性" };
    return { dir: "—", dirCls: "neutral", label: im };
  }

  const TYPEWRITER_CPS = 15;

  function startTypewriter(el, opts) {
    if (!el || el.dataset.twDone === "1") return;
    const cps = (opts && opts.cps) || TYPEWRITER_CPS;
    const full = el.textContent;
    if (!full || !full.trim()) {
      el.dataset.twDone = "1";
      return;
    }
    el.dataset.twDone = "1";
    if (el._twTimer) {
      clearTimeout(el._twTimer);
      delete el._twTimer;
    }
    el.textContent = "";
    el.classList.add("reason-typewriting");
    let i = 0;
    const ms = Math.max(8, 1000 / cps);
    function step() {
      if (!el.isConnected) {
        el.classList.remove("reason-typewriting");
        delete el._twTimer;
        return;
      }
      if (i <= full.length) {
        el.textContent = full.slice(0, i);
        i += 1;
        el._twTimer = setTimeout(step, ms);
      } else {
        el.classList.remove("reason-typewriting");
        delete el._twTimer;
      }
    }
    step();
  }

  let cardReasonIo = null;
  function ensureCardReasonObserver(scrollRoot) {
    if (cardReasonIo) return cardReasonIo;
    cardReasonIo = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (!e.isIntersecting) continue;
          const card = e.target;
          cardReasonIo.unobserve(card);
          card.querySelectorAll(".reason").forEach((p, idx) => {
            setTimeout(() => startTypewriter(p, { cps: TYPEWRITER_CPS }), idx * 50);
          });
        }
      },
      { root: scrollRoot, rootMargin: "100px 0px 120px 0px", threshold: 0 }
    );
    return cardReasonIo;
  }

  function observeCardReasons(card, scrollRoot) {
    ensureCardReasonObserver(scrollRoot).observe(card);
  }

  function renderModelCard(it) {
    const stocksRows = it.stocks || [];
    const hasStocksRows = stocksRows.length > 0;
    const stocksHtml = stocksRows
      .map((st) => {
        const { dir, dirCls } = dirFromImpact(st.impact);
        const reason = st.reason ? `<p class="reason">${escapeHtml(st.reason)}</p>` : "";
        const nextDay = formatNextDayLine(st);
        return `<li class="stock-line">
          <div class="row-main">
            <span class="code">${escapeHtml(st.code)}</span>
            <span class="name">${escapeHtml(st.name)}</span>
            <span class="dir ${dirCls}">${escapeHtml(dir)}（大模型）</span>
          </div>
          ${reason}
          ${nextDay}
        </li>`;
      })
      .join("");

    const summary = it.summary ? `<p class="summary">${escapeHtml(it.summary)}</p>` : "";
    const preview = it.content_preview
      ? `<p class="summary">${escapeHtml(it.content_preview)}</p>`
      : "";

    const li = document.createElement("li");
    li.className = "card card--clickable";
    const nidStr = String(it.news_id);
    li.dataset.newsId = nidStr;
    if (unreadLiveNewsIds.has(nidStr)) {
      li.classList.add("card--new");
    }
    li.setAttribute("tabindex", "0");
    li.setAttribute("aria-label", "打开全文：" + (it.title || "新闻").slice(0, 120));
    const stockUlId = hasStocksRows ? `stocks-ul-${nidStr}` : "";
    const peekBtnHtml = !hasStocksRows
      ? ""
      : `<button type="button" class="stockpeek-btn" aria-expanded="false" aria-controls="${stockUlId}">AI 分析</button>`;
    li.innerHTML = `
      <div class="card-head">
        <h2 class="card-title">${escapeHtml(it.title || "")}</h2>
        <span class="date">${escapeHtml(it.published_at || it.publish_date || "")} · id ${escapeHtml(String(it.news_id))}</span>
      </div>
      ${summary}
      ${preview}
      ${peekBtnHtml}
      <ul ${stockUlId ? `id="${stockUlId}" ` : ""}class="stocks${hasStocksRows ? " stocks--has-rows" : ""}" aria-label="AI 分析">${stocksHtml}</ul>
    `;
    return li;
  }

  function modelItemByNewsId(nid) {
    const k = String(nid);
    return allModelItems.find((x) => String(x.news_id) === k) || null;
  }

  function fullContentFor(nid) {
    const k = String(nid);
    if (k in contentMap) return String(contentMap[k] ?? "");
    const m = modelItemByNewsId(k);
    return String((m && m.content) || "");
  }

  function buildDetailStocksHtml(m) {
    const mst = (m && m.stocks) || [];
    if (!mst.length) return '<p class="detail-muted">无股票行</p>';
    return mst
      .map((sm) => {
        const name = escapeHtml(sm.name || "");
        const ccode = escapeHtml(sm.code);
        const dM = dirFromImpact(sm.impact);
        const merged = {
          next_day_pct: sm.next_day_pct,
          next_trade_date: sm.next_trade_date,
        };
        const r = (sm.reason || "").trim();
        const reasonHtml = r ? `<p class="detail-reason">${escapeHtml(r)}</p>` : "";
        return `<div class="detail-stock-card">
          <div class="detail-stock-row">
            <span class="detail-code">${ccode}</span>
            <span class="detail-name">${name}</span>
            <span class="dir ${dM.dirCls}">${escapeHtml(dM.dir)}（大模型）</span>
          </div>
          ${formatNextDayLine(merged)}
          ${reasonHtml}
        </div>`;
      })
      .join("");
  }

  function closeDetailModal() {
    document.getElementById("detailModal").hidden = true;
    document.body.classList.remove("detail-open");
  }

  function clearNewHighlightForNews(nid) {
    const k = String(nid);
    unreadLiveNewsIds.delete(k);
    const list = document.getElementById("list-model");
    if (!list) return;
    list.querySelectorAll(".card--clickable").forEach((el) => {
      if (String(el.dataset.newsId) !== k) return;
      el.classList.remove("card--new", "card--live-push");
    });
  }

  function openDetailModal(nid) {
    clearNewHighlightForNews(nid);
    const m = modelItemByNewsId(nid);
    const title = (m && m.title) || "";
    document.getElementById("detailTitle").textContent = title;
    const pub = (m && (m.published_at || m.publish_date)) || "";
    document.getElementById("detailMeta").textContent = `${pub} · id ${nid}`;
    const sumEl = document.getElementById("detailSummary");
    const summaryText = (m && m.summary) || "";
    if (summaryText) {
      sumEl.hidden = false;
      sumEl.textContent = summaryText;
    } else {
      sumEl.hidden = true;
      sumEl.textContent = "";
    }
    const raw = fullContentFor(nid).trim();
    document.getElementById("detailBody").textContent = raw || "（无正文）";
    document.getElementById("detailStocks").innerHTML = buildDetailStocksHtml(m);
    requestAnimationFrame(() => {
      document.getElementById("detailStocks").querySelectorAll(".detail-reason").forEach((p, idx) => {
        p.removeAttribute("data-tw-done");
        setTimeout(() => startTypewriter(p, { cps: TYPEWRITER_CPS }), idx * 60);
      });
    });
    document.getElementById("detailModal").hidden = false;
    document.body.classList.add("detail-open");
    document.getElementById("detailClose").focus();
  }

  function bindDetailModal() {
    const mod = document.getElementById("detailModal");
    const main = document.getElementById("mainFeed");
    document.getElementById("detailClose").addEventListener("click", closeDetailModal);
    document.getElementById("detailBackdrop").addEventListener("click", closeDetailModal);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !mod.hidden) closeDetailModal();
    });
    main.addEventListener("click", (ev) => {
      const peekBtn = ev.target.closest(".stockpeek-btn");
      if (peekBtn) {
        ev.preventDefault();
        ev.stopPropagation();
        const card = peekBtn.closest(".card--clickable");
        if (!card || !main.contains(card)) return;
        const open = card.classList.toggle("card--stockpeek-open");
        peekBtn.setAttribute("aria-expanded", open ? "true" : "false");
        peekBtn.textContent = open ? "收起 AI 分析" : "AI 分析";
        return;
      }
      const card = ev.target.closest(".card--clickable");
      if (!card || !main.contains(card)) return;
      openDetailModal(card.dataset.newsId);
    });
    main.addEventListener("keydown", (ev) => {
      if (ev.target.closest(".stockpeek-btn")) return;
      const card = ev.target.closest(".card--clickable");
      if (!card || !main.contains(card)) return;
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openDetailModal(card.dataset.newsId);
      }
    });
  }

  function createColumn(scrollRoot, listEl, sentinelEl, endEl, renderCard) {
    let items = [];
    let nextIndex = 0;
    let io = null;

    function appendBatch() {
      if (nextIndex >= items.length) return;
      const end = Math.min(nextIndex + PAGE_SIZE, items.length);
      for (let i = nextIndex; i < end; i++) {
        const card = renderCard(items[i]);
        listEl.appendChild(card);
        observeCardReasons(card, scrollRoot);
      }
      nextIndex = end;
      if (nextIndex >= items.length) {
        if (io) io.disconnect();
        endEl.hidden = items.length === 0;
      }
    }

    function setupObserver() {
      if (io) io.disconnect();
      io = new IntersectionObserver(
        (entries) => {
          if (entries.some((e) => e.isIntersecting)) appendBatch();
        },
        { root: scrollRoot, rootMargin: "80px", threshold: 0 }
      );
      io.observe(sentinelEl);
    }

    /** 首屏装不下一页时（无可滚动区域），自动多加载几批直到能滚动或已加载完全部 */
    function fillUntilScrollable() {
      if (nextIndex >= items.length) return;
      if (scrollRoot.scrollHeight > scrollRoot.clientHeight + 8) return;
      appendBatch();
      requestAnimationFrame(fillUntilScrollable);
    }

    return {
      reset(newItems) {
        items = newItems || [];
        nextIndex = 0;
        listEl.innerHTML = "";
        endEl.hidden = true;
        if (!items.length) {
          listEl.innerHTML = '<li class="loading">暂无数据。</li>';
          endEl.hidden = true;
          return;
        }
        appendBatch();
        setupObserver();
        requestAnimationFrame(fillUntilScrollable);
      },
    };
  }

  const colModel = createColumn(
    document.getElementById("scroll-model"),
    document.getElementById("list-model"),
    document.getElementById("sentinel-model"),
    document.getElementById("end-model"),
    renderModelCard
  );

  bindDetailModal();

  const urlParams = new URLSearchParams(location.search);
  const liveViewerOn = urlParams.get("live") !== "0";
  let liveSource = null;

  function handleLiveSseMessage(ev) {
    let data;
    try {
      data = JSON.parse(ev.data);
    } catch (e) {
      return;
    }
    if (data.type === "live_ready" || data.type === "monitor_tick") {
      return;
    }
    if (data.type === "error" && data.message) {
      console.warn("[live]", data.message);
      return;
    }
    if (data.type !== "kimi_item" || !data.item) return;
    const it = data.item;
    const id = String(it.news_id);
    const hadDup = allModelItems.some((x) => String(x.news_id) === id);
    if (hadDup) {
      allModelItems = allModelItems.filter((x) => String(x.news_id) !== id);
    }
    allModelItems.unshift(it);
    unreadLiveNewsIds.add(id);
    if (it.content != null) contentMap[id] = String(it.content);
    colModel.reset(allModelItems);
    const firstCard = document.querySelector("#list-model .card--clickable");
    if (firstCard && String(firstCard.dataset.newsId) === id) {
      firstCard.classList.add("card--live-push");
    }
    const scrollModel = document.getElementById("scroll-model");
    if (scrollModel) scrollModel.scrollTop = 0;
  }

  function connectLiveSse() {
    if (!liveViewerOn) return;
    if (liveSource) return;
    try {
      liveSource = new EventSource(new URL("/live/events", location.origin).href);
    } catch (e) {
      console.warn("EventSource", e);
      return;
    }
    liveSource.onmessage = handleLiveSseMessage;
  }

  connectLiveSse();

  fetch("data.json")
    .then((r) => {
      if (!r.ok) throw new Error(r.status + " " + r.statusText);
      return r.json();
    })
    .then((data) => {
      let modelItems = data.model_items;
      if (!modelItems || !modelItems.length) {
        modelItems = data.items;
      }
      modelItems = modelItems || [];

      const fileIds = new Set(modelItems.map((x) => String(x.news_id)));
      const liveExtras = [];
      for (let i = 0; i < allModelItems.length; i++) {
        const id = String(allModelItems[i].news_id);
        if (!fileIds.has(id)) liveExtras.push(allModelItems[i]);
      }

      modelItems = [...liveExtras, ...modelItems];

      const serverNews = data.news_contents || {};
      contentMap = { ...serverNews, ...contentMap };

      allModelItems = modelItems;

      if (modelItems.length) {
        colModel.reset(modelItems);
      } else {
        colModel.reset([]);
      }
    })
    .catch((e) => {
      document.getElementById("list-model").innerHTML =
        '<li class="loading">无法加载 data.json（' +
        escapeHtml(e.message) +
        "）。请使用 live_server.py 或先执行 build_data.py。</li>";
    });
})();
