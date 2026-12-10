/* ══════════════════════════════════════════════════════════════
   MEDIBOT EMBEDDED FLOATING WIDGET — HAPLO NAVY-VOID AESTHETIC
   Strictly enforces chatbot-only booking across the hospital portal.
   ══════════════════════════════════════════════════════════════ */
(() => {
  const launcher = document.createElement("button");
  launcher.id = "medibot-widget-launcher";
  launcher.type = "button";
  launcher.setAttribute("data-cur", "chat");
  launcher.setAttribute("aria-expanded", "false");
  launcher.setAttribute("aria-label", "Open MediBot Lafora guidance chat");
  launcher.innerHTML = `<span style="display:inline-grid;place-items:center;width:18px;height:18px;border-radius:2px;background:#ffffff;color:#091423;font-weight:600;font-size:11px;line-height:1;">L</span><span>Lafora Guidance</span>`;
  Object.assign(launcher.style, {
    position: "fixed",
    right: "clamp(12px, 3vw, 22px)",
    bottom: "max(16px, env(safe-area-inset-bottom, 16px))",
    zIndex: "9999",
    minHeight: "44px",
    padding: "10px 16px",
    borderRadius: "2px",
    border: "1px solid rgba(143, 195, 230, 0.55)",
    background: "#091423",
    color: "#ffffff",
    fontWeight: "500",
    fontSize: "12.5px",
    letterSpacing: "0.02em",
    fontFamily: "'Poppins', 'Helvetica Neue', Arial, sans-serif",
    boxShadow: "0 14px 36px rgba(2, 4, 9, 0.55)",
    cursor: "pointer",
    display: "inline-flex",
    alignItems: "center",
    gap: "9px",
    transition: "border-color 180ms cubic-bezier(0.16, 1, 0.3, 1), transform 180ms cubic-bezier(0.16, 1, 0.3, 1)",
  });

  const panel = document.createElement("div");
  panel.id = "medibot-widget-panel";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", "MediBot Assistant");
  panel.setAttribute("aria-hidden", "true");
  Object.assign(panel.style, {
    position: "fixed",
    right: "clamp(12px, 3vw, 22px)",
    bottom: "74px",
    width: "min(440px, calc(100vw - 24px))",
    height: "min(640px, calc(100dvh - 96px))",
    borderRadius: "4px",
    overflow: "hidden",
    boxShadow: "0 24px 64px rgba(2, 4, 9, 0.72)",
    border: "1px solid rgba(143, 195, 230, 0.4)",
    background: "#060b14",
    zIndex: "9999",
    display: "none",
  });

  const iframe = document.createElement("iframe");
  iframe.src = "/?embed=1";
  iframe.title = "MediBot Assistant Widget";
  Object.assign(iframe.style, {
    width: "100%",
    height: "100%",
    border: "none",
    background: "#060b14",
  });

  let iframeLoaded = false;
  let pendingPrompt = null;
  iframe.addEventListener("load", () => {
    iframeLoaded = true;
    if (pendingPrompt) {
      iframe.contentWindow.postMessage(
        { type: "medibot_prompt", prompt: pendingPrompt },
        window.location.origin
      );
      pendingPrompt = null;
    }
  });

  panel.appendChild(iframe);

  let isOpen = false;
  function setOpen(open) {
    isOpen = Boolean(open);
    panel.style.display = isOpen ? "block" : "none";
    panel.setAttribute("aria-hidden", String(!isOpen));
    launcher.setAttribute("aria-expanded", String(isOpen));
    launcher.innerHTML = isOpen
      ? `<span>✕ Close Guide</span>`
      : `<span style="display:inline-grid;place-items:center;width:18px;height:18px;border-radius:2px;background:#ffffff;color:#091423;font-weight:600;font-size:11px;line-height:1;">L</span><span>Lafora Guidance</span>`;
    if (isOpen) {
      iframe.focus();
    }
  }

  launcher.addEventListener("click", () => setOpen(!isOpen));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && isOpen) {
      setOpen(false);
      launcher.focus();
    }
  });

  window.openMediBotChat = (initialPrompt = null) => {
    setOpen(true);
    if (!initialPrompt) return;
    if (iframeLoaded && iframe.contentWindow) {
      iframe.contentWindow.postMessage(
        { type: "medibot_prompt", prompt: initialPrompt },
        window.location.origin
      );
    } else {
      pendingPrompt = initialPrompt;
    }
  };

  document.body.appendChild(panel);
  document.body.appendChild(launcher);
})();
