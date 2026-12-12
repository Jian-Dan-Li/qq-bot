const stickerProbRange = document.getElementById("stickerProbRange");
const stickerProbLabel = document.getElementById("stickerProbLabel");
stickerProbRange.addEventListener("input", () => {
  stickerProbLabel.textContent = stickerProbRange.value + "%";
});

function clearStickerPreviews() {
  previewObserver?.disconnect();
  previewObserver = null;
  previewRequest?.abort();
  previewRequest = null;
  for (const url of previewURLs) URL.revokeObjectURL(url);
  previewURLs.clear();
}

function stickerPath(category, name) {
  return `/api/stickers/${encodeURIComponent(category)}/${encodeURIComponent(name)}`;
}

async function loadStickerPreview(el, item, signal) {
  const generation = authGeneration;
  try {
    const res = await adminFetch(stickerPath(item.category, item.name), { signal });
    if (generation !== authGeneration || signal.aborted) return;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    if (generation !== authGeneration || signal.aborted) return;
    const url = URL.createObjectURL(blob);
    previewURLs.add(url);
    const img = element("img");
    img.alt = item.name;
    img.addEventListener("error", () => {
      if (signal.aborted) return;
      URL.revokeObjectURL(url);
      previewURLs.delete(url);
      el.textContent = "预览不可用";
      img.replaceWith(el);
    });
    img.src = url;
    el.replaceWith(img);
  } catch (error) {
    if (generation === authGeneration && !signal.aborted && error.name !== "AbortError") {
      el.textContent = "预览不可用";
    }
  }
}

function renderStickers() {
  clearStickerPreviews();
  const summary = lastStickerSummary;
  if (!summary || !authenticated) return;
  const cats = summary.categories || {};
  const counts = summary.counts || {};
  const itemsByCat = summary.items || {};
  const tabsEl = document.getElementById("stickerTabs");
  const gridEl = document.getElementById("stickerGrid");

  const tabs = [["all", "全部", summary.total || 0],
    ...Object.entries(cats).map(([cat, label]) => [cat, label, counts[cat] || 0])];
  tabsEl.replaceChildren(...tabs.map(([cat, label, count]) => {
    const button = actionButton("sticker-tab", `${label} (${count})`, () => {
      if (selectedStickerFilter === cat) return;
      selectedStickerFilter = cat;
      renderStickers();
    });
    button.classList.toggle("active", selectedStickerFilter === cat);
    return button;
  }));

  const items = selectedStickerFilter === "all" ? Object.values(itemsByCat).flat() : itemsByCat[selectedStickerFilter] || [];
  if (!items.length) {
    gridEl.replaceChildren(element("div", "meta", "该分类暂无表情包"));
    scheduleRailScrollSync();
    return;
  }

  previewRequest = new AbortController();
  const { signal } = previewRequest;
  const previews = new Map();
  const cards = items.map(it => {
    const card = element("div", "sticker-item");
    const placeholder = element("div", "sticker-preview meta", "预览");
    const kb = Math.max(1, Math.round((it.size || 0) / 1024));
    const label = element("div", "sticker-meta", `${cats[it.category] || it.category} · ${kb}KB`);
    card.append(placeholder, label, actionButton("danger small", "删除", () => deleteSticker(it.category, it.name)));
    previews.set(placeholder, it);
    return card;
  });
  gridEl.replaceChildren(...cards);
  scheduleRailScrollSync();
  const observer = new IntersectionObserver(entries => {
    if (signal.aborted) return;
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      observer.unobserve(target);
      loadStickerPreview(target, previews.get(target), signal);
      previews.delete(target);
    }
  }, { rootMargin: "160px" });
  previewObserver = observer;
  for (const placeholder of previews.keys()) observer.observe(placeholder);
}

document.getElementById("saveStickerCfgBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("stickerMsg");
  msgEl.className = "msg";
  msgEl.textContent = "正在保存表情包设置...";
  try {
    const res = await adminFetch("/api/stickers/settings", {
      method: "POST",
      body: JSON.stringify({
        enabled: document.getElementById("stickerEnabledInput").checked,
        prob: Number(stickerProbRange.value) / 100.0,
      }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    msgEl.className = "msg ok";
    msgEl.textContent = `已保存：${body.sticker_enabled ? "已启用" : "已关闭"}，概率 ${Math.round(body.sticker_prob * 100)}%`;
  } catch (err) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "请求异常：" + err;
  }
});

document.getElementById("uploadStickerBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("stickerMsg");
  const input = document.getElementById("stickerFileInput");
  const cat = document.getElementById("stickerUploadCategory").value;
  if (!input.files || !input.files.length) {
    msgEl.className = "msg err";
    msgEl.textContent = "请先选择图片文件。";
    return;
  }
  msgEl.className = "msg";
  msgEl.textContent = `正在上传 ${input.files.length} 张图片...`;
  const form = new FormData();
  form.append("category", cat);
  for (const f of input.files) form.append("file", f);
  try {
    const res = await adminFetch("/api/stickers/upload", {
      method: "POST",
      body: form,
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `上传失败 (${res.status})：${body.error || body.errors?.join("；") || "未知错误"}`;
      return;
    }
    input.value = "";
    lastStickerSummary = body.stickers;
    lastStickerKey = JSON.stringify((body.stickers || {}).items || {});
    selectedStickerFilter = cat;
    renderStickers();
    const errHint = (body.errors && body.errors.length) ? `（失败 ${body.errors.length} 张：${body.errors.join("; ")}）` : "";
    msgEl.className = (body.uploaded && body.uploaded.length) ? "msg ok" : "msg err";
    msgEl.textContent = `已上传 ${(body.uploaded || []).length} 张到 ${cat}${errHint}`;
  } catch (err) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "上传异常：" + err;
  }
});

async function deleteSticker(cat, name) {
  const generation = authGeneration;
  const msgEl = document.getElementById("stickerMsg");
  msgEl.className = "msg";
  try {
    const res = await adminFetch(stickerPath(cat, name), { method: "DELETE" });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `删除失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    lastStickerSummary = body.stickers;
    lastStickerKey = JSON.stringify((body.stickers || {}).items || {});
    renderStickers();
    msgEl.className = "msg ok";
    msgEl.textContent = `已删除 ${name}`;
  } catch (error) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "删除失败，请重试。";
  }
}
