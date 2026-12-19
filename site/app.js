(function () {
  "use strict";

  var REDUCED_MOTION = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function currentPageName() {
    var path = (window.location.pathname || "").replace(/\\/g, "/");
    var file = path.split("/").pop();
    return file && file.length > 0 ? file.toLowerCase() : "index.html";
  }

  /* 1. Highlight active sidebar nav link */
  function initActiveNav() {
    var current = currentPageName();
    var links = document.querySelectorAll(".nav-link[href]");
    for (var i = 0; i < links.length; i++) {
      var link = links[i];
      var href = (link.getAttribute("href") || "").split("#")[0].split("?")[0];
      var target = href.split("/").pop().toLowerCase() || "index.html";
      var isActive = target === current;
      link.classList.toggle("active", isActive);
      if (isActive) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    }
  }

  /* 2. Auto-populate #page-toc from main.content h2[id] */
  function initPageToc(closeDrawer) {
    var toc = document.getElementById("page-toc");
    var tocGroup = document.getElementById("toc-group");
    if (!toc) return;

    var headings = document.querySelectorAll("main.content h2[id]");
    toc.textContent = "";

    if (!headings.length) {
      if (tocGroup) tocGroup.hidden = true;
      return;
    }

    if (tocGroup) tocGroup.hidden = false;

    var linkById = {};
    var frag = document.createDocumentFragment();

    for (var i = 0; i < headings.length; i++) {
      var h = headings[i];
      var id = h.getAttribute("id");
      if (!id) continue;

      var a = document.createElement("a");
      a.className = "toc-link";
      a.href = "#" + id;
      a.textContent = h.textContent.trim();
      a.dataset.tocTarget = id;

      a.addEventListener("click", function (ev) {
        var targetId = this.dataset.tocTarget;
        var el = document.getElementById(targetId);
        if (el) {
          ev.preventDefault();
          el.scrollIntoView({
            behavior: REDUCED_MOTION ? "auto" : "smooth",
            block: "start"
          });
          if (window.history && window.history.replaceState) {
            window.history.replaceState(null, "", "#" + targetId);
          }
        }
        if (typeof closeDrawer === "function") {
          closeDrawer();
        }
      });

      linkById[id] = a;
      frag.appendChild(a);
    }

    toc.appendChild(frag);

    function setActiveToc(id) {
      for (var key in linkById) {
        if (Object.prototype.hasOwnProperty.call(linkById, key)) {
          linkById[key].classList.toggle("active", key === id);
        }
      }
    }

    if ("IntersectionObserver" in window) {
      var observer = new IntersectionObserver(
        function (entries) {
          for (var j = 0; j < entries.length; j++) {
            if (entries[j].isIntersecting) {
              setActiveToc(entries[j].target.id);
              break;
            }
          }
        },
        { rootMargin: "-12% 0px -72% 0px", threshold: 0 }
      );
      for (var k = 0; k < headings.length; k++) {
        observer.observe(headings[k]);
      }
    }
  }

  /* 3. Wire #site-search to filter .section / TOC links / table rows */
  function initSearch() {
    var input = document.getElementById("site-search");
    var content = document.querySelector("main.content");
    if (!input || !content) return;

    var searchBox = input.closest(".sidebar-search");
    var status = document.createElement("div");
    status.className = "search-status";
    status.id = "search-status";
    status.setAttribute("aria-live", "polite");
    if (searchBox) {
      searchBox.appendChild(status);
    }

    var emptyNotice = document.createElement("div");
    emptyNotice.className = "search-empty";
    emptyNotice.hidden = true;
    var emptyText = document.createElement("span");
    var clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "btn";
    clearBtn.textContent = "Clear filter";
    clearBtn.addEventListener("click", function () {
      input.value = "";
      applyFilter("");
      input.focus();
    });
    emptyNotice.appendChild(emptyText);
    emptyNotice.appendChild(clearBtn);

    var hero = content.querySelector(".hero");
    if (hero && hero.nextSibling) {
      content.insertBefore(emptyNotice, hero.nextSibling);
    } else {
      content.insertBefore(emptyNotice, content.firstChild);
    }

    function applyFilter(raw) {
      var query = (raw || "").trim().toLowerCase();
      var sections = content.querySelectorAll(".section");
      var tocLinks = document.querySelectorAll("#page-toc .toc-link");

      if (!query) {
        for (var s = 0; s < sections.length; s++) {
          sections[s].hidden = false;
          var allRows = sections[s].querySelectorAll("tbody tr");
          for (var r = 0; r < allRows.length; r++) {
            allRows[r].hidden = false;
          }
        }
        for (var t = 0; t < tocLinks.length; t++) {
          tocLinks[t].hidden = false;
        }
        status.textContent = "";
        status.classList.remove("no-match");
        emptyNotice.hidden = true;
        return;
      }

      var visibleSections = 0;
      var matchedRowsTotal = 0;
      var filteredTables = 0;
      var visibleHeadingIds = {};

      for (var i = 0; i < sections.length; i++) {
        var sec = sections[i];
        var tables = sec.querySelectorAll("table");
        var secText = sec.textContent.toLowerCase();
        var secHasMatch = secText.indexOf(query) !== -1;

        var secRowMatches = 0;
        var secFilteredTable = false;

        if (tables.length > 0 && secHasMatch) {
          /* Check if the section heading itself matches so we don't hide rows unnecessarily */
          var headingEl = sec.querySelector("h2, h3");
          var headingMatches = headingEl && headingEl.textContent.toLowerCase().indexOf(query) !== -1;

          for (var ti = 0; ti < tables.length; ti++) {
            var rows = tables[ti].querySelectorAll("tbody tr");
            if (!rows.length) continue;

            var tableMatches = 0;
            for (var ri = 0; ri < rows.length; ri++) {
              if (rows[ri].textContent.toLowerCase().indexOf(query) !== -1) {
                tableMatches++;
              }
            }

            if (tableMatches > 0 && !headingMatches) {
              secFilteredTable = true;
              filteredTables++;
              for (var rj = 0; rj < rows.length; rj++) {
                var rowHit = rows[rj].textContent.toLowerCase().indexOf(query) !== -1;
                rows[rj].hidden = !rowHit;
                if (rowHit) secRowMatches++;
              }
            } else {
              for (var rk = 0; rk < rows.length; rk++) {
                rows[rk].hidden = false;
              }
            }
          }
        } else {
          var resetRows = sec.querySelectorAll("tbody tr");
          for (var rr = 0; rr < resetRows.length; rr++) {
            resetRows[rr].hidden = false;
          }
        }

        sec.hidden = !secHasMatch;
        if (secHasMatch) {
          visibleSections++;
          if (secFilteredTable) {
            matchedRowsTotal += secRowMatches;
          }
          var secHeadings = sec.querySelectorAll("h2[id]");
          for (var hi = 0; hi < secHeadings.length; hi++) {
            visibleHeadingIds[secHeadings[hi].id] = true;
          }
        }
      }

      for (var k = 0; k < tocLinks.length; k++) {
        var tocLink = tocLinks[k];
        var targetId = tocLink.dataset.tocTarget || "";
        var tocHit =
          Boolean(visibleHeadingIds[targetId]) ||
          tocLink.textContent.toLowerCase().indexOf(query) !== -1;
        tocLink.hidden = !tocHit;
      }

      if (visibleSections === 0) {
        status.textContent = "No matches";
        status.classList.add("no-match");
        emptyText.textContent = 'No sections on this page match "' + raw.trim() + '".';
        emptyNotice.hidden = false;
      } else {
        var label = visibleSections + (visibleSections === 1 ? " section" : " sections");
        if (filteredTables > 0 && matchedRowsTotal > 0) {
          label += " · " + matchedRowsTotal + (matchedRowsTotal === 1 ? " row" : " rows");
        }
        status.textContent = label;
        status.classList.remove("no-match");
        emptyNotice.hidden = true;
      }
    }

    input.addEventListener("input", function () {
      applyFilter(input.value);
    });

    input.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && input.value) {
        input.value = "";
        applyFilter("");
      }
    });
  }

  /* 4. Add a quiet Copy button inside every <pre> code block */
  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      return navigator.clipboard.writeText(text).catch(function () {
        return fallbackCopy(text);
      });
    }
    return fallbackCopy(text);
  }

  function fallbackCopy(text) {
    return new Promise(function (resolve, reject) {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        var ok = document.execCommand("copy");
        document.body.removeChild(ta);
        if (ok) resolve();
        else reject(new Error("Copy failed"));
      } catch (err) {
        document.body.removeChild(ta);
        reject(err);
      }
    });
  }

  function getPreCodeText(pre) {
    var code = pre.querySelector("code");
    if (code) {
      return code.textContent;
    }
    var clone = pre.cloneNode(true);
    var btns = clone.querySelectorAll(".copy-btn");
    for (var i = 0; i < btns.length; i++) {
      btns[i].parentNode.removeChild(btns[i]);
    }
    return clone.textContent;
  }

  function initCopyButtons() {
    var blocks = document.querySelectorAll("main.content pre");
    for (var i = 0; i < blocks.length; i++) {
      (function (pre) {
        if (pre.querySelector(".copy-btn")) return;

        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "copy-btn";
        btn.textContent = "Copy";
        btn.setAttribute("aria-label", "Copy code block");

        var timer = null;
        btn.addEventListener("click", function () {
          var text = getPreCodeText(pre).replace(/\n$/, "");
          copyText(text).then(
            function () {
              btn.textContent = "Copied";
              btn.classList.add("copied");
              if (timer) window.clearTimeout(timer);
              timer = window.setTimeout(function () {
                btn.textContent = "Copy";
                btn.classList.remove("copied");
              }, 1600);
            },
            function () {
              btn.textContent = "Failed";
              if (timer) window.clearTimeout(timer);
              timer = window.setTimeout(function () {
                btn.textContent = "Copy";
              }, 1600);
            }
          );
        });

        pre.appendChild(btn);
      })(blocks[i]);
    }
  }

  /* 5. Wire mobile drawer #nav-toggle and #nav-close */
  function initMobileNav() {
    var sidebar = document.getElementById("sidebar");
    var toggleBtn = document.getElementById("nav-toggle");
    var closeBtn = document.getElementById("nav-close");
    if (!sidebar) return function () {};

    var backdrop = document.createElement("div");
    backdrop.className = "sidebar-backdrop";
    backdrop.setAttribute("aria-hidden", "true");
    document.body.appendChild(backdrop);

    function openDrawer() {
      sidebar.classList.add("open");
      document.body.classList.add("nav-open");
      if (toggleBtn) toggleBtn.setAttribute("aria-expanded", "true");
    }

    function closeDrawer(returnFocus) {
      sidebar.classList.remove("open");
      document.body.classList.remove("nav-open");
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", "false");
        if (returnFocus) toggleBtn.focus();
      }
    }

    if (toggleBtn) {
      toggleBtn.setAttribute("aria-expanded", "false");
      toggleBtn.addEventListener("click", function () {
        if (sidebar.classList.contains("open")) {
          closeDrawer(false);
        } else {
          openDrawer();
        }
      });
    }

    if (closeBtn) {
      closeBtn.addEventListener("click", function () {
        closeDrawer(true);
      });
    }

    backdrop.addEventListener("click", function () {
      closeDrawer(false);
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && sidebar.classList.contains("open")) {
        closeDrawer(true);
      }
    });

    var navLinks = sidebar.querySelectorAll(".nav-link");
    for (var i = 0; i < navLinks.length; i++) {
      navLinks[i].addEventListener("click", function () {
        closeDrawer(false);
      });
    }

    return function () {
      closeDrawer(false);
    };
  }

  function boot() {
    initActiveNav();
    var closeDrawer = initMobileNav();
    initPageToc(closeDrawer);
    initSearch();
    initCopyButtons();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
