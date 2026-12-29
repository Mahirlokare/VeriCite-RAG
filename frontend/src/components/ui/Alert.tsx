import type { ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";

export type AlertVariant = "info" | "success" | "warning" | "error";

interface AlertProps {
  variant?: AlertVariant;
  title?: string;
  children: ReactNode;
  onDismiss?: () => void;
  className?: string;
}

const CONFIG: Record<
  AlertVariant,
  { wrap: string; icon: typeof Info; role: "status" | "alert" }
> = {
  info: {
    wrap: "bg-accent-tint border-accent-border text-accent-hover",
    icon: Info,
    role: "status",
  },
  success: {
    wrap: "bg-supported-tint border-supported-border text-[#0F5132]",
    icon: CheckCircle2,
    role: "status",
  },
  warning: {
    wrap: "bg-unsupported-tint border-unsupported-border text-[#714000]",
    icon: AlertTriangle,
    role: "status",
  },
  error: {
    wrap: "bg-contradicted-tint border-contradicted-border text-[#8B1A12]",
    icon: XCircle,
    role: "alert",
  },
};

export function Alert({
  variant = "info",
  title,
  children,
  onDismiss,
  className = "",
}: AlertProps) {
  const cfg = CONFIG[variant];
  const Icon = cfg.icon;
  return (
    <div
      role={cfg.role}
      className={`flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-sm ${cfg.wrap} ${className}`}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <div className="min-w-0 flex-1 text-[13px] leading-relaxed">
        {title && <p className="font-semibold">{title}</p>}
        <div>{children}</div>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss notification"
          className="rounded p-0.5 opacity-70 transition-opacity hover:opacity-100"
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
