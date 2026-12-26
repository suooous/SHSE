"use strict";
const menu = document.querySelector(".nav-toggle");
const links = document.querySelector(".nav-links");
menu.addEventListener("click", () => {
  const open = menu.getAttribute("aria-expanded") !== "true";
  menu.setAttribute("aria-expanded", String(open));
  links.classList.toggle("open", open);
});
links.querySelectorAll("a").forEach(a => a.addEventListener("click", () => {
  menu.setAttribute("aria-expanded", "false"); links.classList.remove("open");
}));
const tabs = [...document.querySelectorAll('[role="tab"]')];
function select(tab) {
  tabs.forEach(t => { t.setAttribute("aria-selected", String(t === tab)); t.tabIndex = t === tab ? 0 : -1; });
  const refreshed = tab.dataset.method === "r";
  const target = document.querySelector("#second-target");
  target.textContent = refreshed ? "L3 target B" : "L3 target A";
  target.classList.toggle("refreshed", refreshed);
  document.querySelector("#schedule-description").textContent = refreshed
    ? "Use the refreshed L3 target for the short midpoint solve."
    : "Retain the existing L3 target at the midpoint of the guidance window.";
  document.querySelector("#schedule-panel").setAttribute("aria-labelledby", tab.id);
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => select(tab));
  tab.addEventListener("keydown", event => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = tabs[event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (i + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    select(next); next.focus();
  });
});
document.querySelectorAll("[data-copy]").forEach(button => button.addEventListener("click", async () => {
  const text = document.getElementById(button.dataset.copy).textContent;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
    document.getElementById("copy-status").textContent = "Copied to clipboard";
    setTimeout(() => { button.textContent = "Copy"; }, 1800);
  } catch {
    const selection = window.getSelection(), range = document.createRange();
    range.selectNodeContents(document.getElementById(button.dataset.copy));
    selection.removeAllRanges(); selection.addRange(range);
    document.getElementById("copy-status").textContent = "Text selected. Use your browser's copy command.";
  }
}));
