/* ══════════════════════════════════════════════════════════════
   HAPLO MOTION ENGINE & ACCESSIBLE OVERLAY CONTROLLER
   - Preloader milestones
   - Fine-pointer custom cursor
   - Lenis smooth scroll + GSAP ScrollTrigger camera/mask choreography
   - Keyboard focus-trapped overlays/menus/drawers (Escape + outside click)
   ══════════════════════════════════════════════════════════════ */
(function () {
  "use strict";

  var $ = function (s, c) {
    return (c || document).querySelector(s);
  };
  var $$ = function (s, c) {
    return Array.prototype.slice.call((c || document).querySelectorAll(s));
  };
  var clamp = function (v, a, b) {
    return v < a ? a : v > b ? b : v;
  };

  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var hasGSAP = typeof window.gsap !== "undefined";
  var hasTHREE = typeof window.THREE !== "undefined";

  if (REDUCED) {
    document.documentElement.classList.add("reduced");
  }

  if (hasGSAP) {
    if (window.ScrollTrigger) window.gsap.registerPlugin(window.ScrollTrigger);
    window.gsap.config({ nullTargetWarn: false });
    if (window.CustomEase) {
      try {
        window.CustomEase.create("haplo", "0.16,1,0.3,1");
      } catch (e) {}
    }
  }

  // Reusable WCAG overlay manager (focus trap, Escape close, outside click, focus return)
  function createOverlayController(options) {
    var container = options.container;
    var activeClass = options.activeClass || "is-open";
    var closeBtn = options.closeBtn;
    var onToggle = options.onToggle || function () {};
    if (!container) return { open: function () {}, close: function () {}, isOpen: function () { return false; } };

    var lastFocused = null;
    var focusSelector =
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

    function isOpen() {
      return container.classList.contains(activeClass);
    }

    function getFocusable() {
      return $$(focusSelector, container).filter(function (el) {
        return el.offsetParent !== null || el === document.activeElement;
      });
    }

    function open(triggerEl) {
      lastFocused = triggerEl || document.activeElement;
      container.classList.add(activeClass);
      container.setAttribute("aria-hidden", "false");
      onToggle(true);
      var focusables = getFocusable();
      if (focusables.length) {
        setTimeout(function () {
          focusables[0].focus();
        }, 40);
      }
    }

    function close() {
      if (!isOpen()) return;
      container.classList.remove(activeClass);
      container.setAttribute("aria-hidden", "true");
      onToggle(false);
      if (lastFocused && typeof lastFocused.focus === "function") {
        lastFocused.focus();
      }
    }

    if (closeBtn) {
      closeBtn.addEventListener("click", close);
    }

    container.addEventListener("click", function (e) {
      if (e.target === container) close();
    });

    document.addEventListener("keydown", function (e) {
      if (!isOpen()) return;
      if (e.key === "Escape") {
        e.preventDefault();
        close();
        return;
      }
      if (e.key === "Tab") {
        var list = getFocusable();
        if (!list.length) return;
        var first = list[0];
        var last = list[list.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });

    return { open: open, close: close, isOpen: isOpen };
  }

  function initCursor() {
    var dot = $("#cur");
    var ring = $("#curRing");
    var label = $("#curLabel");
    if (!dot || !ring) return;
    if (REDUCED || window.matchMedia("(hover: none), (pointer: coarse)").matches) return;

    var mx = window.innerWidth / 2;
    var my = window.innerHeight / 2;
    var rx = mx;
    var ry = my;
    var shown = false;

    window.addEventListener(
      "mousemove",
      function (e) {
        mx = e.clientX;
        my = e.clientY;
        if (!shown) {
          shown = true;
          dot.style.opacity = "1";
          ring.style.opacity = "1";
        }
      },
      { passive: true }
    );

    document.addEventListener("mouseleave", function () {
      dot.style.opacity = "0";
      ring.style.opacity = "0";
      shown = false;
    });

    (function loop() {
      if (!document.hidden && !document.documentElement.classList.contains("light")) {
        rx += (mx - rx) * 0.18;
        ry += (my - ry) * 0.18;
        dot.style.transform = "translate3d(" + mx + "px," + my + "px,0)";
        ring.style.transform = "translate3d(" + rx + "px," + ry + "px,0)";
      }
      requestAnimationFrame(loop);
    })();

    document.addEventListener("mouseover", function (e) {
      var t = e.target.closest && e.target.closest("[data-cur]");
      if (t && label) {
        ring.classList.add("is-hot");
        label.textContent = t.getAttribute("data-cur");
      }
    });

    document.addEventListener("mouseout", function (e) {
      var t = e.target.closest && e.target.closest("[data-cur]");
      if (t) {
        ring.classList.remove("is-hot");
      }
    });
  }

  function revealUnmaskedLines(selector) {
    $$(selector || ".ln > span").forEach(function (s) {
      s.style.clipPath = "inset(0 0 0% 0)";
      s.style.transform = "none";
      s.style.filter = "none";
    });
  }

  function animateMaskOnce(selector, delaySec) {
    var nodes = $$(selector);
    if (!nodes.length) return;
    if (REDUCED || !hasGSAP) {
      revealUnmaskedLines(selector);
      return;
    }
    window.gsap.to(nodes, {
      clipPath: "inset(0 0 0% 0)",
      y: 0,
      filter: "blur(0px)",
      duration: 1.0,
      ease: "haplo",
      stagger: 0.065,
      delay: delaySec || 0.12,
      overwrite: "auto",
    });
  }

  // Full Haplo stage controller for /hospital-site
  function initStageExperience() {
    var stage = $("#stage");
    if (!stage) return;

    var PRE = { total: 6, done: 0, fill: $("#preFill"), num: $("#preNum"), el: $("#pre") };
    var preFinished = false;
    var heroRevealed = false;
    var glEngine = null;

    function revealHero() {
      if (heroRevealed) return;
      heroRevealed = true;
      if (REDUCED || !hasGSAP) {
        revealUnmaskedLines(".ln > span");
        return;
      }
      if (glEngine && glEngine.GL.prog > 0.012) return;
      animateMaskOnce('.panel[data-panel="1"] .ln > span', 0.35);
      window.gsap.to(".watch", { opacity: 1, duration: 0.9, delay: 0.85, overwrite: "auto" });
    }

    function preDone() {
      if (preFinished) return;
      preFinished = true;
      var go = function () {
        if (hasGSAP && !REDUCED && PRE.el) {
          window.gsap.to(PRE.el, {
            clipPath: "inset(0 0 100% 0)",
            duration: 1.0,
            ease: "haplo",
            delay: 0.1,
            onComplete: function () {
              PRE.el.style.display = "none";
            },
          });
          window.gsap.to(".pre__inner", { opacity: 0, y: -12, duration: 0.45, delay: 0.08 });
        } else if (PRE.el) {
          PRE.el.style.display = "none";
        }
        revealHero();
      };
      setTimeout(go, 80);
    }

    function preStep() {
      PRE.done = Math.min(PRE.total, PRE.done + 1);
      var p = PRE.done / PRE.total;
      if (PRE.fill) PRE.fill.style.transform = "scaleX(" + p + ")";
      if (PRE.num) PRE.num.textContent = String(Math.round(p * 100)).padStart(2, "0");
      if (PRE.done >= PRE.total) preDone();
    }

    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(preStep, preStep);
    } else {
      preStep();
    }
    // Fail-safe so blocked Google Fonts or throttled 4G never strand the preloader
    setTimeout(function () {
      if (!preFinished) preDone();
    }, 3200);

    // Lenis smooth scroll
    var lenis = null;
    if (typeof window.Lenis !== "undefined" && !REDUCED) {
      lenis = new window.Lenis({
        duration: 1.15,
        smoothWheel: true,
        lerp: 0.085,
        touchMultiplier: 1.4,
        easing: function (t) {
          return Math.min(1, 1.001 - Math.pow(2, -10 * t));
        },
      });
      if (hasGSAP && window.ScrollTrigger) {
        lenis.on("scroll", window.ScrollTrigger.update);
        window.gsap.ticker.add(function (t) {
          lenis.raf(t * 1000);
        });
        window.gsap.ticker.lagSmoothing(0);
      } else {
        var rafLenis = function (t) {
          lenis.raf(t);
          requestAnimationFrame(rafLenis);
        };
        requestAnimationFrame(rafLenis);
      }
    }

    initCursor();

    if (window.HaploGL) {
      glEngine = window.HaploGL.createHelixEngine({
        canvasId: "gl",
        mode: "stage",
        reduced: REDUCED,
        onStep: preStep,
        useGsapTicker: !REDUCED,
      });
    } else {
      for (var i = 0; i < 5; i++) preStep();
    }

    // Scroll timeline matching Haplo beat timings (0.02..0.24, 0.38..0.58, 0.74..0.92)
    function buildTimeline() {
      if (!hasGSAP || REDUCED) return null;
      var tl = window.gsap.timeline({ paused: true, defaults: { ease: "none" } });
      var IN = { clipPath: "inset(0 0 0% 0)", y: 0, filter: "blur(0px)" };
      var HID = { clipPath: "inset(0 0 100% 0)", y: "-.35em", filter: "blur(6px)" };
      var OUT = { clipPath: "inset(100% 0 0% 0)", y: ".15em", filter: "blur(3px)" };
      var lines = function (n) {
        return $$('.panel[data-panel="' + n + '"] .ln > span');
      };

      tl.set(lines(1), IN, 0);
      tl.set(".watch", { opacity: 1 }, 0);
      tl.to(lines(1), Object.assign({}, OUT, { duration: 0.05, stagger: 0.011, immediateRender: false }), 0.015);
      tl.to(".watch", { opacity: 0, duration: 0.05 }, 0.015);
      tl.set(lines(1), HID, 0.10);

      tl.fromTo(lines(2), HID, Object.assign({}, IN, { duration: 0.055, stagger: 0.011, immediateRender: false }), 0.20);
      tl.to(lines(2), Object.assign({}, OUT, { duration: 0.05, stagger: 0.011, immediateRender: false }), 0.375);
      tl.set(lines(2), HID, 0.46);

      tl.fromTo(lines(3), HID, Object.assign({}, IN, { duration: 0.055, stagger: 0.011, immediateRender: false }), 0.55);
      tl.to(lines(3), Object.assign({}, OUT, { duration: 0.05, stagger: 0.011, immediateRender: false }), 0.735);
      tl.set(lines(3), HID, 0.82);

      tl.fromTo(lines(1), HID, Object.assign({}, IN, { duration: 0.055, stagger: 0.011, immediateRender: false }), 0.87);
      tl.to(".watch", { opacity: 1, duration: 0.05 }, 0.90);
      tl.set({}, {}, 1);
      return tl;
    }

    var tl = buildTimeline();
    var IDX = $("#hudIdx");
    var FILL = $("#hudFill");

    if (hasGSAP && window.ScrollTrigger && !REDUCED) {
      var dbg = /[?&]p=([0-9.]+)/.exec(window.location.search);
      if (dbg && glEngine) {
        var pv = clamp(parseFloat(dbg[1]), 0, 1);
        glEngine.GL.prog = pv;
        if (tl) tl.progress(pv);
        heroRevealed = true;
        var track = $("#track");
        if (track) track.style.display = "none";
      } else {
        var proxy = { p: 0 };
        window.ScrollTrigger.create({
          trigger: "#track",
          start: "top top",
          end: "bottom bottom",
          scrub: 0.9,
          onUpdate: function (self) {
            if (!glEngine) return;
            var v = Math.abs(self.getVelocity());
            glEngine.GL.blurTarget = clamp((v - 400) / 900, 0, 6.5);
          },
        });

        window.gsap.to(proxy, {
          p: 1,
          ease: "none",
          scrollTrigger: { trigger: "#track", start: "top top", end: "bottom bottom", scrub: 0.9 },
          onUpdate: function () {
            if (glEngine) glEngine.GL.prog = proxy.p;
            if (tl) tl.progress(proxy.p);
            var beat = proxy.p < 0.14 ? 1 : proxy.p < 0.48 ? 2 : proxy.p < 0.83 ? 3 : 4;
            if (IDX) IDX.textContent = "0" + beat;
            if (FILL) FILL.style.transform = "scaleY(" + proxy.p + ")";
          },
        });

        window.gsap.ticker.add(function () {
          if (glEngine) glEngine.GL.blurTarget *= 0.9;
        });
      }
    } else {
      revealUnmaskedLines(".ln > span");
      preDone();
    }

    function updatePastStageState() {
      var labBand = $("#lab-overview");
      if (!labBand) return;
      var rect = labBand.getBoundingClientRect();
      var past = rect.top <= window.innerHeight * 0.78;
      document.body.classList.toggle("past-stage", past);
    }

    if (lenis) {
      lenis.on("scroll", updatePastStageState);
    } else {
      window.addEventListener("scroll", updatePastStageState, { passive: true });
    }
    window.addEventListener("resize", updatePastStageState, { passive: true });
    updatePastStageState();

    // Menu overlay controller
    var menuEl = $("#menu");
    var menuBtn = $(".hud__menu");
    var menuClose = $(".menu__close");
    var menuCtrl = createOverlayController({
      container: menuEl,
      activeClass: "is-open",
      closeBtn: menuClose,
      onToggle: function (open) {
        if (lenis) open ? lenis.stop() : lenis.start();
        if (menuBtn) menuBtn.setAttribute("aria-expanded", String(open));
      },
    });

    if (menuBtn) {
      menuBtn.addEventListener("click", function () {
        menuCtrl.open(menuBtn);
      });
    }

    var goto = { "#top": 0, "#triage": 0.31, "#calendar": 0.66, "#book": 0.97 };
    $$('#menu a[href^="#"], #menu button[data-scroll], .stage-footer button[data-scroll], [data-scroll]').forEach(
      function (ctrl) {
        ctrl.addEventListener("click", function (e) {
          var h = ctrl.getAttribute("href") || ctrl.getAttribute("data-scroll");
          if (!h) return;
          if (h === "#lab-overview") {
            e.preventDefault();
            menuCtrl.close();
            var targetEl = $("#lab-overview");
            if (!targetEl) return;
            if (lenis && !REDUCED) {
              lenis.scrollTo(targetEl, { duration: 1.35 });
            } else {
              targetEl.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth" });
            }
            return;
          }
          if (!(h in goto)) return;
          e.preventDefault();
          menuCtrl.close();
          if (REDUCED && h === "#top") {
            window.scrollTo({ top: 0, behavior: "auto" });
            return;
          }
          if (REDUCED) return;
          var trackEl = $("#track");
          var trackMax = trackEl
            ? Math.max(1, trackEl.offsetTop + trackEl.offsetHeight - window.innerHeight)
            : Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
          var y = goto[h] * trackMax;
          if (lenis) lenis.scrollTo(y, { duration: 1.4 });
          else window.scrollTo({ top: y, behavior: "smooth" });
        });
      }
    );

    window.HaploMotionStage = {
      scrollToRatio: function (r) {
        menuCtrl.close();
        var trackEl = $("#track");
        var max = trackEl
          ? Math.max(1, trackEl.offsetTop + trackEl.offsetHeight - window.innerHeight)
          : Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        var y = clamp(r, 0, 1) * max;
        if (lenis && !REDUCED) lenis.scrollTo(y, { duration: 1.4 });
        else window.scrollTo({ top: y, behavior: "smooth" });
      },
      menuCtrl: menuCtrl,
    };
  }

  window.HaploMotion = {
    initCursor: initCursor,
    initStageExperience: initStageExperience,
    createOverlayController: createOverlayController,
    animateMaskOnce: animateMaskOnce,
    revealUnmaskedLines: revealUnmaskedLines,
    isReduced: REDUCED,
  };
})();
