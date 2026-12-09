// --vh: one percent of the window's height, in the page's own CSS pixels.
//
// On desktops styles.css scales the page to 80% with `html { zoom: 0.8 }`. Chrome and Firefox shrink
// `vh` under that zoom, Safari does not, so no CSS formula is right in every browser: `calc(1vh / 0.8)`
// (the stylesheet's first guess, used until this runs) makes the page 25% taller than a Safari window.
// A fixed element with `inset: 0` always covers the window exactly, and its offsetHeight is in the
// page's own (zoomed) pixels in every engine, so a hundredth of it is the --vh every engine needs.

/** The --vh value for a full-window element `probeHeight` CSS pixels tall; null when it isn't laid out. */
export function vhValue(probeHeight: number): string | null {
  return probeHeight > 0 ? `${probeHeight / 100}px` : null;
}

/** Sets --vh on <html> from a hidden full-window probe and keeps it right on resize. Returns an undo. */
export function syncViewportHeight(doc: Document = document, win: Window = window): () => void {
  const probe = doc.createElement("div");
  probe.setAttribute("aria-hidden", "true");
  probe.style.cssText = "position:fixed;inset:0;visibility:hidden;pointer-events:none;z-index:-1";
  doc.body.appendChild(probe);
  const update = () => {
    const vh = vhValue(probe.offsetHeight);
    if (vh) doc.documentElement.style.setProperty("--vh", vh);
  };
  update();
  win.addEventListener("resize", update);
  return () => {
    win.removeEventListener("resize", update);
    probe.remove();
    doc.documentElement.style.removeProperty("--vh");
  };
}
