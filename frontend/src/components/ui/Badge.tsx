import type { ReactNode } from "react";

export type BadgeVariant =
  | "neutral"
  | "accent"
  | "supported"
  | "unsupported"
  | "contradicted";

interface BadgeProps {
  variant?: BadgeVariant;
  children: ReactNode;
  className?: string;
}

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  neutral: "bg-subtle text-ink-secondary border-hairline",
  accent: "bg-accent-tint text-accent border-accent-border",
  supported: "bg-supported-tint text-supported border-supported-border",
  unsupported: "bg-unsupported-tint text-unsupported border-unsupported-border",
  contradicted: "bg-contradicted-tint text-contradicted border-contradicted-border",
};

export function Badge({ variant = "neutral", children, className = "" }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] font-medium leading-tight tracking-[0.01em] ${VARIANT_CLASSES[variant]} ${className}`}
    >
      {children}
    </span>
  );
}
