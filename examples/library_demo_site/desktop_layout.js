"use strict";

(() => {
  let viewport = window;
  try {
    // Studio iframes use the same PC window even when their panels are narrow.
    if (window.top.location.origin === window.location.origin) viewport = window.top;
  } catch {
    // Cross-origin embeds can only use their own viewport.
  }
  const narrow = viewport.matchMedia("(max-width: 1024px)");
  const update = () => {
    if (narrow.matches) document.documentElement.dataset.pcAccess = "blocked";
    else delete document.documentElement.dataset.pcAccess;
  };
  narrow.addEventListener("change", update);
  update();
})();
