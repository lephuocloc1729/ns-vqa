import type { SystemInfo } from "../lib/types";

/** The system switch (comparison mode, turned on in the admin site): which system answers the next
 *  question. The B systems are the ablation's (Chapter 4): rules only, no RAG, none of the live
 *  server's later additions; a demonstration, not a measurement. Hidden while the list is empty. */
export default function SystemPicker({ items, value, busy, onChange }: {
  items: SystemInfo[];
  value: string;
  busy: boolean;
  onChange: (id: string) => void;
}) {
  if (!items.length) return null;
  const cur = items.find((s) => s.id === value);
  return (
    <section className="systems" aria-label="Chọn hệ thống trả lời" data-testid="system-picker">
      <div className="systems-row" role="radiogroup">
        {items.map((s) => (
          <button key={s.id} type="button" role="radio" aria-checked={s.id === value} aria-label={s.label}
            className={`system-btn${s.id === value ? " on" : ""}`} disabled={busy || !s.available}
            title={s.available ? s.note : `${s.label}: ${s.reason}`} onClick={() => onChange(s.id)}>
            {s.label}
          </button>
        ))}
      </div>
      <div className="muted small systems-note">
        {cur?.note}
        {value !== "signcite" && " Hệ thống trong bảng so sánh (ablation) của luận văn, để minh hoạ, không phải đo lường."}
      </div>
    </section>
  );
}

/** "Hỏi bằng …": the same photo and question again, with another available system. */
export function AskWith({ items, current, busy, onAsk }: {
  items: SystemInfo[];
  current: string;
  busy: boolean;
  onAsk: (id: string) => void;
}) {
  const others = items.filter((s) => s.id !== current && s.available);
  if (!others.length) return null;
  return (
    <div className="ask-with" data-testid="ask-with">
      {others.map((s) => (
        <button key={s.id} type="button" className="ask-with-btn" disabled={busy} onClick={() => onAsk(s.id)}>
          Hỏi bằng {s.label}
        </button>
      ))}
    </div>
  );
}

export function systemLabel(items: SystemInfo[], id: string): string {
  return items.find((s) => s.id === id)?.label ?? (id === "signcite" ? "SignCite (Claude)" : id);
}
