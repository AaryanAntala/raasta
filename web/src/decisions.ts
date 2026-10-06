import { useCallback, useEffect, useState } from "react";
import { api, type Decision, type PlanChoice } from "./api";

export type { Decision } from "./api";

const EVENT = "raasta:decision";
const REVIEWER_KEY = "raasta.reviewer";

/** Latest decision per item, read from this session's audit log. Re-read whenever any decision is made. */
export function useDecisions(): Map<string, Decision> {
  const [decisions, setDecisions] = useState<Map<string, Decision>>(() => new Map());
  const load = useCallback(() => {
    api.auditLog().then(
      (log) => {
        const next = new Map<string, Decision>();
        for (const e of log.entries) {
          if (e.action.startsWith("review.")) next.set(String(e.payload.item_id), e.action.slice("review.".length) as Decision);
        }
        setDecisions(next);
      },
      () => setDecisions(new Map()),
    );
  }, []);
  useEffect(() => {
    load();
    window.addEventListener(EVENT, load);
    return () => window.removeEventListener(EVENT, load);
  }, [load]);
  return decisions;
}

/** Tell every open view that the audit log changed. */
export function announceDecision(): void {
  window.dispatchEvent(new Event(EVENT));
}

/** The reviewer's name, remembered in this browser; it signs every decision. */
export function useReviewer(): [string, (name: string) => void] {
  const [name, setName] = useState(() => {
    try {
      return localStorage.getItem(REVIEWER_KEY) ?? "";
    } catch {
      return "";
    }
  });
  const update = (value: string) => {
    setName(value);
    try {
      localStorage.setItem(REVIEWER_KEY, value);
    } catch {
      /* private window: the name is kept for this page only */
    }
  };
  return [name, update];
}

export async function sendDecision(
  corridorId: string,
  itemType: "finding" | "plan_item",
  itemId: string,
  decision: Decision,
  reviewer: string,
  note?: string,
): Promise<void> {
  await api.review(corridorId, { item_type: itemType, item_id: itemId, decision, reviewer_name: reviewer.trim(), note });
  announceDecision();
}

/** The plan last chosen on the plan page, so the reports page can sign it (this tab only). */
export function rememberPlan(corridorId: string, choice: PlanChoice): void {
  try {
    sessionStorage.setItem(`raasta.plan.${corridorId}`, JSON.stringify(choice));
  } catch {
    /* storage blocked: the reports page asks to choose a plan first */
  }
}

export function chosenPlan(corridorId: string): PlanChoice | null {
  try {
    const raw = sessionStorage.getItem(`raasta.plan.${corridorId}`);
    return raw ? (JSON.parse(raw) as PlanChoice) : null;
  } catch {
    return null;
  }
}
