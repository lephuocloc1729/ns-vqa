import { CONFIDENCE, fmtSeconds, stageLabel } from "../lib/labels";
import { localPlates, lowConfidenceRelied, outOfScope, suspectedCopies } from "../lib/notes";
import type { Stage } from "../lib/turn";
import type { SignBox, TurnOut } from "../lib/types";
import { Warning } from "./Icons";
import ProofTree from "./ProofTree";

export const RAG_BADGE = "Trả lời bằng hệ thống RAG";

function Notes({ t, signs }: { t: TurnOut; signs: SignBox[] }) {
  const notes: { kind: "warn" | "info"; body: React.ReactNode; id: string }[] = [];
  const proof = t.proof;
  const uncertain = proof?.uncertain_signs ?? [];
  const label = (id: string) => {
    const i = signs.findIndex((s) => s.id === id);
    return i >= 0 ? `biển ${i + 1} (${signs[i].code ?? "?"})` : id;
  };
  // an "unknown" verdict gets no note of its own (owner, 2026-11-27); the answer text already says it
  if (t.answered_by === "not_decided" && !outOfScope(t)) {
    const why = (proof?.reasons ?? []).filter((r) => r.truth === "unknown" && r.detail).map((r) => r.detail as string);
    notes.push({
      id: "unknown", kind: "warn",
      body: (
        <>
          <strong>Chưa đủ dữ kiện để kết luận.</strong> Hệ luật chưa quyết định được và chế độ dự phòng đang tắt.
          {why.length > 0 && <ul>{why.slice(0, 5).map((w, i) => <li key={i}>{w}</li>)}</ul>}
        </>
      ),
    });
  }
  if (t.basis.includes("reading_choice")) {
    notes.push({
      id: "reading", kind: "warn",
      body: (
        <>
          <strong>Có biển đọc chưa chắc.</strong> Câu trả lời dùng cách đọc có độ tin cậy cao nhất
          {uncertain.length ? ` cho ${uncertain.map(label).join(", ")}` : ""}.
          {proof?.note && <div className="muted">{proof.note}</div>}
        </>
      ),
    });
  } else if (uncertain.length && t.answered_by === "rules") {
    notes.push({
      id: "uncertain", kind: "warn",
      body: <>Không đọc rõ {uncertain.map(label).join(", ")}; kết luận có thể thay đổi nếu đọc được biển này.</>,
    });
  }
  // only the low-confidence signs the answer rests on; the dotted box already marks the others
  const low = lowConfidenceRelied(signs, proof);
  if (low.length) {
    notes.push({
      id: "low", kind: "warn",
      body: (
        <>
          Câu trả lời dựa vào biển đọc với độ tin cậy {CONFIDENCE.low}:{" "}
          {low.map((x) => `biển ${x.n} (${x.s.code ?? "?"})`).join(", ")}. Hãy kiểm tra lại khung trên ảnh.
        </>
      ),
    });
  }
  if (t.basis.includes("suspected_copy")) {
    const copies = suspectedCopies(signs, proof).map((x) => `biển ${x.n} (${x.s.code ?? "?"})`).join(", ");
    notes.push({
      id: "copy", kind: "warn",
      body: (
        <>
          {copies ? `${copies[0].toUpperCase()}${copies.slice(1)}` : "Một biển đọc với độ tin cậy thấp"} có thể là
          một biển bị đọc hai lần nên không được tính. Nếu đó là biển thật, kết luận có thể khác. Hãy kiểm tra lại
          khung trên ảnh.
        </>
      ),
    });
  }
  if (t.basis.includes("non_standard_plate")) {
    const plates = localPlates(proof);
    notes.push({
      id: "local", kind: "info",
      body: plates.length ? (
        <>
          Câu trả lời dựa trên chữ ghi trên biển phụ:{" "}
          {plates.map((p, i) => <span key={i}>{i > 0 && ", "}<strong>“{p.text}”</strong></span>)}{" "}
          (biển phụ địa phương, không có trong QCVN 41).
        </>
      ) : (
        <>Câu trả lời dựa trên chữ ghi trên một biển phụ địa phương (không có trong QCVN 41).</>
      ),
    });
  }
  if (t.answered_by === "fallback" && !t.basis.includes("rag")) {
    notes.push({ id: "fb", kind: "warn", body: <>Trả lời bởi mô hình dự phòng – chưa được hệ luật kiểm chứng.</> });
  }
  if (!notes.length) return null;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }} data-testid="notes">
      {notes.map((n) => <div key={n.id} className={`notice ${n.kind}`}>{n.body}</div>)}
    </div>
  );
}

export { Notes };

export function RagBadge() {
  return (
    <div className="rag-badge" role="note" data-testid="rag-badge">
      <Warning size={16} /> {RAG_BADGE}
    </div>
  );
}

/** The laws the RAG used: always visible, kept apart from the rule citations. */
export function RagSources({ t }: { t: TurnOut }) {
  return (
    <div className="rag-box" data-testid="rag">
      {t.retrieved.length > 0 ? (
        <>
          <div className="section-title">Điều luật RAG đã tìm và dùng</div>
          {t.retrieved.map((r, i) => (
            <details key={`${r.law_id}-${r.article_id}-${i}`} open={i === 0}>
              <summary>
                <strong>{r.law_id} – {r.article_id}</strong>
                <span className="muted">
                  {r.rank != null ? ` · hạng ${r.rank}` : ""}
                  {r.score != null ? ` · điểm ${Number(r.score).toFixed(3)}` : ""}
                </span>
              </summary>
              {r.text ? <div className="law-text">{r.text}</div> : <p className="muted">Không có văn bản.</p>}
            </details>
          ))}
        </>
      ) : (
        <p className="muted">RAG không trả về điều luật nào.</p>
      )}
    </div>
  );
}

/** Folded under the answer: the rule citations, the proof and the stage timings. */
export function Evidence({ t, signs, stages }: { t: TurnOut; signs: SignBox[]; stages: Stage[] }) {
  return (
    <div className="evidence" data-testid="evidence">
      {t.citations.length > 0 && (
        <div>
          <div className="section-title">Căn cứ của hệ luật</div>
          <div className="chips" data-testid="citations">
            {t.citations.map((c) => <span key={c} className="chip">{c}</span>)}
          </div>
        </div>
      )}
      {t.proof && (t.proof.reasons ?? []).length > 0 && <ProofTree proof={t.proof} signs={signs} explanation={t.explanation} />}
      {stages.length > 1 && (
        <div>
          <div className="section-title">Các bước xử lý</div>
          <ul className="stages" data-testid="stages">
            {stages.map((s, i) => (
              <li key={i} data-stage={s.name}><span>{stageLabel(s)}</span><span className="t">{fmtSeconds(s.t)}</span></li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export const hasEvidence = (t: TurnOut, stages: Stage[]) =>
  t.citations.length > 0 || (t.proof?.reasons ?? []).length > 0 || stages.length > 1;
