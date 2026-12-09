import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/newsreader";
import "../styles.css";
import "./admin.css";
import AdminApp from "./AdminApp";
import { syncViewportHeight } from "../lib/viewport";

syncViewportHeight(); // --vh for the desktop scale, right in Safari too (lib/viewport.ts)

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <AdminApp />
  </StrictMode>,
);
