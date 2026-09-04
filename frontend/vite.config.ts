import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      // Without this, Vite's dev-server file watcher recurses into Rust's
      // own build output (src-tauri/target/) -- and colliding with Cargo
      // actively writing a build-script .exe there crashes the whole dev
      // server with an EBUSY file-lock error (confirmed empirically).
      // Standard exclusion in Tauri's own Vite template; this project was
      // just missing it.
      ignored: ["**/src-tauri/**"],
    },
  },
});
