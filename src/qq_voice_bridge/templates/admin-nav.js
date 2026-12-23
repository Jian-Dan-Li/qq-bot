const railEl = document.querySelector(".rail");
const railNav = document.querySelector(".rail-nav");
const railLinks = Array.from(document.querySelectorAll(".rail-link"));
const railItems = railLinks
  .map(link => {
    const href = typeof link.getAttribute === "function" ? link.getAttribute("href") : link.href;
    const id = typeof href === "string" && href.startsWith("#") ? href.slice(1) : "";
    const section = id ? document.getElementById(id) : null;
    return section ? { link, section, id } : null;
  })
  .filter(Boolean);

let activeRailLink = railLinks.find(link => link.classList?.contains?.("active")) || railLinks[0] || null;
let railClickTimer = null;
let railScrollRaf = null;

function syncRailNavAffordance() {
  if (!railNav) return;
  const sw = typeof railNav.scrollWidth === "number" ? railNav.scrollWidth : 0;
  const cw = typeof railNav.clientWidth === "number" ? railNav.clientWidth : 0;
  // Clamp Safari overscroll before updating the edge masks.
  const sl = Math.max(0, Math.min(sw - cw, Number(railNav.scrollLeft) || 0));
  const canScroll = sw > cw + 2;
  const hasLeft = canScroll && sl > 2;
  const hasRight = canScroll && (sl + cw) < (sw - 2);
  railNav.classList?.toggle?.("can-scroll-left", hasLeft);
  railNav.classList?.toggle?.("can-scroll-right", hasRight);
  railNav.setAttribute?.("data-scroll-left", hasLeft ? "true" : "false");
  railNav.setAttribute?.("data-scroll-right", hasRight ? "true" : "false");
}

function setActiveRailLink(targetLink, { scrollNav = true, behavior = null } = {}) {
  if (!targetLink) return;
  const changed = activeRailLink !== targetLink;
  activeRailLink = targetLink;
  railLinks.forEach(a => a.classList.toggle("active", a === targetLink));
  if (!changed || !scrollNav || !railNav) return;
  if (typeof railNav.scrollWidth === "number" && typeof railNav.clientWidth === "number"
      && railNav.scrollWidth > railNav.clientWidth) {
    const linkRect = targetLink.getBoundingClientRect();
    const navRect = railNav.getBoundingClientRect();
    const center = railNav.scrollLeft + linkRect.left - navRect.left + linkRect.width / 2;
    const left = Math.min(railNav.scrollWidth - railNav.clientWidth, Math.max(0, center - railNav.clientWidth / 2));
    if (typeof railNav.scrollTo === "function") {
      railNav.scrollTo({ left, behavior: behavior || scrollBehavior() });
    } else {
      railNav.scrollLeft = left;
    }
  }
  syncRailNavAffordance();
}

function prefersReducedMotion() {
  try {
    return typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches === true;
  } catch {
    return false;
  }
}

function scrollBehavior() {
  return prefersReducedMotion() ? "auto" : "smooth";
}

function getRailTriggerOffset() {
  const railRect = typeof railEl?.getBoundingClientRect === "function" ? railEl.getBoundingClientRect() : null;
  const isTopBar = railRect && railRect.height > 0 && railRect.height < 140;
  return (isTopBar ? railRect.height : 68) + 28;
}

function getRailScrollOffset(section) {
  try {
    if (section && typeof window.getComputedStyle === "function") {
      const style = window.getComputedStyle(section);
      const margin = parseFloat(style?.scrollMarginTop || "");
      if (Number.isFinite(margin) && margin > 0) return margin;
    }
  } catch {
    // Ignore style lookup failures in lightweight environments.
  }
  const railRect = typeof railEl?.getBoundingClientRect === "function" ? railEl.getBoundingClientRect() : null;
  const isTopBar = railRect && railRect.height > 0 && railRect.height < 140;
  return isTopBar ? railRect.height + 12 : 0;
}

function scrollToSection(item, behavior) {
  if (!item || typeof item.section?.getBoundingClientRect !== "function") return false;
  const rect = item.section.getBoundingClientRect();
  const scrollY = typeof window.scrollY === "number" ? window.scrollY : 0;
  const top = Math.max(0, rect.top + scrollY - getRailScrollOffset(item.section));
  if (typeof window.scrollTo === "function") {
    window.scrollTo({ top, behavior: behavior || scrollBehavior() });
    return true;
  }
  return false;
}

function updateHash(id) {
  if (!id) return;
  const hash = "#" + id;
  try {
    const current = typeof window.location?.hash === "string" ? window.location.hash : "";
    if (current === hash) return;
    if (window.history && typeof window.history.pushState === "function") {
      window.history.pushState(null, "", hash);
    } else if (window.location) {
      window.location.hash = hash;
    }
  } catch {
    // History updates are best-effort.
  }
}

function syncActiveRailFromScroll() {
  if (!railItems.length || railClickTimer !== null) return;

  const docEl = document.documentElement;
  const scrollY = typeof window.scrollY === "number" ? window.scrollY : 0;
  const innerH = typeof window.innerHeight === "number" ? window.innerHeight : 0;
  const scrollH = typeof docEl?.scrollHeight === "number" ? docEl.scrollHeight : 0;

  if (scrollH > innerH && innerH > 0 && innerH + scrollY >= scrollH - 4) {
    setActiveRailLink(railItems[railItems.length - 1].link);
    return;
  }

  const triggerY = getRailTriggerOffset();
  let current = railItems[0];
  for (const item of railItems) {
    if (typeof item.section.getBoundingClientRect !== "function") continue;
    const rect = item.section.getBoundingClientRect();
    if (rect.top <= triggerY) {
      current = item;
    } else {
      break;
    }
  }
  setActiveRailLink(current.link);
}

function scheduleRailScrollSync() {
  if (railScrollRaf !== null) return;
  if (typeof window.requestAnimationFrame === "function") {
    railScrollRaf = window.requestAnimationFrame(() => {
      railScrollRaf = null;
      syncActiveRailFromScroll();
      syncRailNavAffordance();
    });
  } else {
    syncActiveRailFromScroll();
    syncRailNavAffordance();
  }
}

function lockRailScroll() {
  clearTimeout(railClickTimer);
  railClickTimer = setTimeout(() => {
    railClickTimer = null;
    scheduleRailScrollSync();
  }, 650);
}

function handleHashNavigation() {
  const raw = typeof window.location?.hash === "string" ? window.location.hash.slice(1) : "";
  let id = raw;
  try {
    id = decodeURIComponent(raw);
  } catch {
    // Keep the raw fragment when it is not valid percent-encoding.
  }
  const item = id ? railItems.find(entry => entry.id === id) : null;
  if (!item) {
    scheduleRailScrollSync();
    return;
  }
  lockRailScroll();
  setActiveRailLink(item.link);
  scrollToSection(item, scrollBehavior());
}

railLinks.forEach(link => {
  link.addEventListener("click", event => {
    const item = railItems.find(entry => entry.link === link);
    lockRailScroll();
    setActiveRailLink(link);
    if (!item) return;
    event?.preventDefault?.();
    updateHash(item.id);
    scrollToSection(item, scrollBehavior());
  });
});

if (railItems.length) {
  window.addEventListener("scroll", scheduleRailScrollSync, { passive: true });
  window.addEventListener("resize", scheduleRailScrollSync, { passive: true });
  window.addEventListener("hashchange", handleHashNavigation);
  window.addEventListener("popstate", handleHashNavigation);
  const workspace = document.querySelector(".workspace");
  if (workspace && window.ResizeObserver) {
    new window.ResizeObserver(scheduleRailScrollSync).observe(workspace);
  }
}
if (railNav && typeof railNav.addEventListener === "function") {
  if (window.ResizeObserver) new window.ResizeObserver(syncRailNavAffordance).observe(railNav);
  railNav.addEventListener("scroll", syncRailNavAffordance, { passive: true });
  syncRailNavAffordance();
}
