import { useCallback, useEffect, useState } from "react";
import { admin, type Compare } from "./api";

/** Comparison mode (the system switch, app/api/compare.py): lets visitors ask with B-Qwen or B-YOLO,
 *  the ablation's self-hosted systems, beside SignCite. They need the GPU (the RAG's own 27B server). */
export default function CompareCard({ onError }: { onError: (e: unknown) => void }) {
  const [c, setC] = useState<Compare | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(() => admin.compare().then(setC, onError), [onError]);
  useEffect(() => {
    load();
  }, [load]);
  if (!c) return null;
  const toggle = async () => {
    setBusy(true);
    try {
      setC(await admin.setCompareEnabled(!c.enabled));
    } catch (e) {
      onError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className={c.enabled ? "adm-card adm-site-login adm-site-open" : "adm-card adm-site-login"}>
      <label className="adm-switch">
        <input type="checkbox" role="switch" checked={c.enabled} disabled={busy} aria-label="Chế độ so sánh hệ thống"
          onChange={() => void toggle()} />
        <span className="adm-switch-track" aria-hidden="true" />
        <b>{c.enabled ? "Chế độ so sánh đang bật" : "Chế độ so sánh đang tắt"}</b>
      </label>
      <p className="adm-muted">
        Khi bật, người dùng chọn được B-Qwen hoặc B-YOLO (các hệ thống trong bảng so sánh của luận văn: chỉ hệ luật,
        không RAG) bên cạnh SignCite. Hai hệ thống này dùng mô hình Qwen3.5-27B trên GPU thuê, chung máy với RAG.
      </p>
      <ul className="adm-muted">
        {c.items.filter((s) => !s.default).map((s) => (
          <li key={s.id}>{s.available ? "● " : "○ "}{s.label}: {s.reason}</li>
        ))}
      </ul>
      <button type="button" disabled={busy} onClick={() => load()}>Kiểm tra lại</button>
    </div>
  );
}
