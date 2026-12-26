"use strict";

const menu = document.querySelector(".nav-toggle");
const navigation = document.querySelector(".nav-links");
function closeMenu() {
  menu.setAttribute("aria-expanded", "false");
  navigation.classList.remove("open");
}
menu.addEventListener("click", () => {
  const open = menu.getAttribute("aria-expanded") !== "true";
  menu.setAttribute("aria-expanded", String(open));
  navigation.classList.toggle("open", open);
});
navigation.querySelectorAll("a").forEach(link => link.addEventListener("click", closeMenu));
document.addEventListener("keydown", event => { if (event.key === "Escape") closeMenu(); });

// Keep keyboard behavior and selected state consistent for both tab groups.
function setupTabs(list, onSelect) {
  const tabs = [...list.querySelectorAll('[role="tab"]')];
  function select(tab, focus = false) {
    tabs.forEach(item => {
      item.setAttribute("aria-selected", String(item === tab));
      item.tabIndex = item === tab ? 0 : -1;
    });
    onSelect(tab);
    if (focus) tab.focus();
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", event => {
      const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
      if (!keys.includes(event.key)) return;
      event.preventDefault();
      const target = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
        : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      select(tabs[target], true);
    });
  });
}
setupTabs(document.querySelector(".variant-tabs"), tab => {
  const refreshed = tab.dataset.guidance === "r";
  const panel = document.querySelector("#guidance-panel");
  const description = document.querySelector("#guidance-description");
  description.replaceChildren();
  const label = document.createElement("strong");
  label.textContent = refreshed ? "Refreshed guidance. " : "Persistent guidance. ";
  description.append(label, document.createTextNode(refreshed
    ? "Use the refreshed L3 target for the short midpoint solve."
    : "Retain the existing L3 target at the midpoint of the guidance window."));
  const target = document.querySelector("#next-target");
  target.textContent = refreshed ? "Target B" : "Target A";
  target.classList.toggle("refreshed", refreshed);
  panel.setAttribute("aria-labelledby", tab.id);
});
setupTabs(document.querySelector(".demo-tabs"), tab => {
  document.querySelectorAll(".demo-panel").forEach(panel => {
    const active = panel.id === tab.getAttribute("aria-controls");
    if (!active) panel.querySelector("video").pause();
    panel.hidden = !active;
  });
});

const viewer = document.querySelector("#figure-viewer");
const viewerStage = document.querySelector("#viewer-stage");
const zoomButton = document.querySelector("#viewer-zoom");
document.querySelectorAll("[data-figure]").forEach(link => link.addEventListener("click", event => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || !viewer.showModal) return;
  event.preventDefault();
  const image = document.querySelector("#viewer-image");
  image.src = link.getAttribute("href");
  image.alt = link.querySelector("img").alt;
  document.querySelector("#viewer-title").textContent = link.dataset.title;
  document.querySelector("#viewer-download").href = link.getAttribute("href");
  viewerStage.classList.remove("zoomed");
  zoomButton.textContent = "Zoom in";
  viewer.showModal();
  viewerStage.scrollTo(0, 0);
  document.documentElement.classList.add("modal-open");
}));
zoomButton.addEventListener("click", () => {
  const zoomed = viewerStage.classList.toggle("zoomed");
  zoomButton.textContent = zoomed ? "Fit to screen" : "Zoom in";
});
document.querySelector("#viewer-close").addEventListener("click", () => viewer.close());
viewer.addEventListener("click", event => {
  if (event.target !== viewer) return;
  const box = viewer.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) viewer.close();
});
viewer.addEventListener("close", () => document.documentElement.classList.remove("modal-open"));

document.querySelectorAll("[data-copy]").forEach(button => button.addEventListener("click", async () => {
  const target = document.getElementById(button.dataset.copy);
  try {
    await navigator.clipboard.writeText(target.textContent);
    button.querySelector("span").textContent = "Copied";
    document.querySelector("#copy-status").textContent = "Copied to clipboard";
    setTimeout(() => { button.querySelector("span").textContent = "Copy"; }, 1800);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(target);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    document.querySelector("#copy-status").textContent = "Text selected. Use your browser's copy command.";
  }
}));

if ("IntersectionObserver" in window) {
  const links = [...navigation.querySelectorAll("a")];
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      links.forEach(link => {
        if (link.hash === "#" + entry.target.id) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      });
    });
  }, { rootMargin: "-15% 0px -65% 0px" });
  links.forEach(link => { const section = document.querySelector(link.hash); if (section) observer.observe(section); });
}
