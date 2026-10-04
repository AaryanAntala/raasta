import { useState } from "react";
import { api } from "../api";

function reviewer(): string {
  try {
    return localStorage.getItem("raasta.reviewer") ?? "";
  } catch {
    return "";
  }
}

/** Accept or reject an item; the decision goes to this session's audit log (it never changes the results). */
export default function Review({ corridorId, itemType, itemId }: { corridorId: string; itemType: "finding" | "plan_item" | "segment"; itemId: string }) {
  const [name, setName] = useState(reviewer);
  const [done, setDone] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const send = async (decision: "accept" | "reject") => {
    setError(null);
    if (!name.trim()) {
      setError("Enter your name first: every decision is signed.");
      return;
    }
    try {
      localStorage.setItem("raasta.reviewer", name.trim());
    } catch {
      /* not remembered in a private window */
    }
    try {
      const e = await api.review(corridorId, { item_type: itemType, item_id: itemId, decision, reviewer_name: name.trim() });
      setDone(`${decision === "accept" ? "Accepted" : "Rejected"} by ${e.actor} (entry ${e.seq})`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  if (done) return <p className="small ok">{done}</p>;
  return (
    <div className="review">
      <input aria-label="Reviewer name" placeholder="Your name" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} />
      <button onClick={() => send("accept")}>Accept</button>
      <button onClick={() => send("reject")}>Reject</button>
      {error && <span className="error small"> {error}</span>}
    </div>
  );
}
