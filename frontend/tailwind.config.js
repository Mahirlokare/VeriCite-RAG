/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        serif: ['"Source Serif 4"', "Georgia", "Cambria", "serif"],
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      colors: {
        canvas: "#F8F7F4",
        surface: "#FFFFFF",
        subtle: "#F2F0EB",
        hairline: {
          DEFAULT: "#E4E1DA",
          strong: "#D1CDC3",
        },
        ink: {
          DEFAULT: "#14171A",
          secondary: "#4B5563",
          muted: "#6B7280",
        },
        accent: {
          DEFAULT: "#174E63",
          hover: "#113B4B",
          tint: "#EAF3F6",
          border: "#B8D5E0",
        },
        supported: {
          DEFAULT: "#146C43",
          tint: "#ECF7F1",
          border: "#B7E1CA",
        },
        unsupported: {
          DEFAULT: "#945500",
          tint: "#FEF6E7",
          border: "#F2D399",
        },
        contradicted: {
          DEFAULT: "#B42318",
          tint: "#FEF0EE",
          border: "#F5B8B1",
        },
      },
      boxShadow: {
        card: "0 1px 2px rgba(20, 23, 26, 0.04)",
        popover: "0 8px 24px rgba(20, 23, 26, 0.08), 0 1px 2px rgba(20, 23, 26, 0.04)",
      },
    },
  },
  plugins: [],
};
