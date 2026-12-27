/* Night Shift: the write-up view. The text and figures are static (paper/build.py writes them);
   this file only keeps the section links in the header in step with the page. */
(function () {
  "use strict";

  function navSpy() {
    if (!("IntersectionObserver" in window)) return;
    var links = {};
    document.querySelectorAll('.bar__nav a[href^="#"]').forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting && links[en.target.id]) {
          Object.keys(links).forEach(function (k) { links[k].removeAttribute("aria-current"); });
          var a = links[en.target.id];
          a.setAttribute("aria-current", "true");
          var nav = a.parentNode;
          if (nav.scrollWidth > nav.clientWidth + 1) {
            var left = a.offsetLeft - nav.offsetLeft, right = left + a.offsetWidth;
            if (left < nav.scrollLeft || right > nav.scrollLeft + nav.clientWidth) nav.scrollLeft = Math.max(0, left - 16);
          }
        }
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    Object.keys(links).forEach(function (id) { var s = document.getElementById(id); if (s) io.observe(s); });
  }
  // When the part links do not fit (phones), fade the side that has more links, so the strip reads as scrollable.
  function navStrip() {
    var nav = document.querySelector(".bar__nav");
    if (!nav) return;
    var mark = function () {
      var more = nav.scrollWidth > nav.clientWidth + 1;
      nav.classList.toggle("is-more-right", more && nav.scrollLeft + nav.clientWidth < nav.scrollWidth - 2);
      nav.classList.toggle("is-more-left", more && nav.scrollLeft > 2);
    };
    nav.addEventListener("scroll", mark, { passive: true });
    window.addEventListener("resize", mark);
    document.addEventListener("hai:viewchange", mark);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(mark);
    mark();
  }

  navStrip();
  navSpy();
})();
