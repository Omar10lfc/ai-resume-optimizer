import { readSessionValue, removeSessionValue, writeSessionValue } from "./storage.ts";
import type { OptimizationResult, RunStatusSnapshot } from "../types.ts";

export const ACTIVE_SESSION_KEY = "cantoActiveSession";

/** Read the trimmed active run session ID from session-scoped storage. */
export async function readActiveSession(): Promise<string> {
  return (await readSessionValue(ACTIVE_SESSION_KEY)).trim();
}

/** Persist a trimmed active session ID, or clear the key when blank. */
export async function writeActiveSession(session: string): Promise<void> {
  const trimmed = session.trim();
  if (!trimmed) {
    await removeSessionValue(ACTIVE_SESSION_KEY);
    return;
  }
  await writeSessionValue(ACTIVE_SESSION_KEY, trimmed);
}

/** Clear any stored active run session ID. */
export async function clearActiveSession(): Promise<void> {
  await removeSessionValue(ACTIVE_SESSION_KEY);
}

export type ReattachAction =
  | { kind: "restore_result"; result: OptimizationResult }
  | { kind: "show_error"; message: string }
  | { kind: "restore_review"; missingSkills: string }
  | { kind: "prompt_reattach_file"; missingSkills: string }
  | { kind: "ignore" };

/** Decide how the UI should restore a previously started session after reload. */
export function resolveReattachAction(
  snapshot: RunStatusSnapshot,
  ctx: { hasPastedResume: boolean; resumeMode: "upload" | "paste" },
): ReattachAction {
  if (snapshot.status === "done") {
    if (
      snapshot.result &&
      typeof snapshot.result === "object" &&
      !Array.isArray(snapshot.result)
    ) {
      return { kind: "restore_result", result: snapshot.result };
    }
    return { kind: "ignore" };
  }

  if (snapshot.status === "failed") {
    const message = typeof snapshot.error === "string" ? snapshot.error.trim() : "";
    return {
      kind: "show_error",
      message: message || "The previous run did not finish.",
    };
  }

  if (snapshot.status === "awaiting_notes") {
    const missingSkills =
      typeof snapshot.missing_skills === "string" ? snapshot.missing_skills : "";
    if (ctx.resumeMode === "paste" && ctx.hasPastedResume) {
      return { kind: "restore_review", missingSkills };
    }
    return { kind: "prompt_reattach_file", missingSkills };
  }

  return { kind: "ignore" };
}
