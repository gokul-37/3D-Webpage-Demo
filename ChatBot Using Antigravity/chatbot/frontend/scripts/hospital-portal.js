/* ══════════════════════════════════════════════════════════════
   LAFORA PORTAL INTERACTIONS (/hospital-site)
   - Initializes Haplo 3D Stage & Scroll Motion
   - Renders Educational & Lab Topics both below the scroll (#lab-overview)
     and inside the Slide-Over Drawer (#specialists-drawer) from /program/topics
   - Powers English spoken welcome intro button (.watch__btn)
   ══════════════════════════════════════════════════════════════ */
(function () {
  "use strict";

  function bootPortal() {
    if (window.HaploMotion) {
      window.HaploMotion.initStageExperience();
    }

    var drawerEl = document.getElementById("specialists-drawer");
    var closeDrawerBtn = document.getElementById("close-drawer-btn");
    var openDrawerBtns = document.querySelectorAll("[data-open-specialists]");

    var drawerFilters = document.getElementById("spec-filters");
    var drawerGrid = document.getElementById("spec-grid");
    var inlineFilters = document.getElementById("lab-topics-filters");
    var inlineGrid = document.getElementById("lab-topics-grid");

    var drawerCtrl =
      window.HaploMotion && drawerEl
        ? window.HaploMotion.createOverlayController({
            container: drawerEl,
            activeClass: "is-open",
            closeBtn: closeDrawerBtn,
          })
        : null;

    var cachedTopics = [];
    var activeCategory = "ALL";
    var topicsPromise = null;

    function escapeHtml(s) {
      return String(s || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function renderFilterBar(targetEl) {
      if (!targetEl) return;
      var cats = ["ALL"].concat(
        Array.from(
          new Set(
            cachedTopics.map(function (t) {
              return t.category;
            })
          )
        ).sort()
      );
      targetEl.innerHTML = "";
      cats.forEach(function (cat) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "spec-chip" + (activeCategory === cat ? " is-active" : "");
        btn.textContent = cat === "ALL" ? "All Topics & Lab Details" : cat;
        btn.setAttribute("aria-pressed", String(activeCategory === cat));
        btn.addEventListener("click", function () {
          activeCategory = cat;
          syncTopicViews();
        });
        targetEl.appendChild(btn);
      });
    }

    function renderTopicsGrid(targetEl, closeDrawerOnAsk) {
      if (!targetEl) return;
      var list =
        activeCategory === "ALL"
          ? cachedTopics
          : cachedTopics.filter(function (t) {
              return t.category === activeCategory;
            });
      targetEl.innerHTML = "";
      if (!list.length) {
        targetEl.textContent = "No guidance topics matched this category.";
        return;
      }
      list.forEach(function (topic) {
        var tile = document.createElement("article");
        tile.className = "doc-tile";
        tile.innerHTML =
          "<div>" +
          '<h3 class="doc-tile__name">' +
          escapeHtml(topic.title) +
          "</h3>" +
          '<div class="doc-tile__dept">' +
          escapeHtml(topic.category) +
          "</div>" +
          '<div class="doc-tile__meta">' +
          escapeHtml(topic.summary) +
          "<br/>" +
          escapeHtml(topic.details) +
          "</div>" +
          "</div>";

        var cta = document.createElement("button");
        cta.type = "button";
        cta.className = "doc-tile__cta";
        cta.textContent = "Ask MediBot";
        cta.addEventListener("click", function () {
          if (closeDrawerOnAsk && drawerCtrl) drawerCtrl.close();
          if (window.openMediBotChat) {
            window.openMediBotChat(topic.prompt || "Tell me about " + topic.title);
          }
        });
        tile.appendChild(cta);
        targetEl.appendChild(tile);
      });
    }

    function syncTopicViews() {
      renderFilterBar(inlineFilters);
      renderTopicsGrid(inlineGrid, false);
      renderFilterBar(drawerFilters);
      renderTopicsGrid(drawerGrid, true);
    }

    function ensureTopicsLoaded() {
      if (cachedTopics.length) {
        syncTopicViews();
        return Promise.resolve(cachedTopics);
      }
      if (topicsPromise) return topicsPromise;
      topicsPromise = fetch("/program/topics")
        .then(function (r) {
          return r.json();
        })
        .then(function (topics) {
          cachedTopics = Array.isArray(topics) ? topics : [];
          syncTopicViews();
          return cachedTopics;
        })
        .catch(function () {
          if (inlineGrid) inlineGrid.textContent = "Unable to load lab and guidance topics right now.";
          if (drawerGrid) drawerGrid.textContent = "Unable to load guidance topics right now.";
          return [];
        });
      return topicsPromise;
    }

    // Hydrate the below-scroll section automatically on load
    ensureTopicsLoaded();

    function openTopicsDrawer(triggerEl) {
      if (window.HaploMotionStage && window.HaploMotionStage.menuCtrl) {
        window.HaploMotionStage.menuCtrl.close();
      }
      if (drawerCtrl) drawerCtrl.open(triggerEl);
      ensureTopicsLoaded();
    }

    openDrawerBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        openTopicsDrawer(btn);
      });
    });

    // Guidance CTA triggers (Hero, Lab Band, Menu items)
    document.querySelectorAll("[data-chat-prompt]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var prompt = btn.getAttribute("data-chat-prompt");
        if (window.HaploMotionStage && window.HaploMotionStage.menuCtrl) {
          window.HaploMotionStage.menuCtrl.close();
        }
        if (window.openMediBotChat) {
          window.openMediBotChat(prompt || null);
        }
      });
    });

    // Spoken English audio walkthrough button (.watch__btn)
    var watchBtn = document.querySelector(".watch__btn");
    var watchLabel = document.querySelector(".watch__label");
    var speaking = false;
    if (watchBtn) {
      watchBtn.addEventListener("click", function () {
        var intro =
          (window.MEDIBOT_COPY && window.MEDIBOT_COPY.voiceIntro) ||
          "Welcome. Open MediBot to explore Lafora disease symptoms and testing guidance.";

        if ("speechSynthesis" in window && typeof SpeechSynthesisUtterance !== "undefined") {
          if (speaking) {
            window.speechSynthesis.cancel();
            speaking = false;
            if (watchLabel) watchLabel.textContent = "Hear Lafora Guide";
            return;
          }
          window.speechSynthesis.cancel();
          var utter = new SpeechSynthesisUtterance(intro);
          utter.lang = "en-US";
          speaking = true;
          if (watchLabel) watchLabel.textContent = "Speaking…";
          utter.onend = utter.onerror = function () {
            speaking = false;
            if (watchLabel) watchLabel.textContent = "Hear Lafora Guide";
          };
          window.speechSynthesis.speak(utter);
        }
        if (window.openMediBotChat) {
          window.openMediBotChat(null);
        }
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootPortal);
  } else {
    bootPortal();
  }
})();
