import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/newsreader"; // the brand name's serif, bundled (no external font request)
import App from "./App";
import "./styles.css";
import { syncViewportHeight } from "./lib/viewport";

syncViewportHeight(); // --vh for the desktop scale, right in Safari too (lib/viewport.ts)

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
