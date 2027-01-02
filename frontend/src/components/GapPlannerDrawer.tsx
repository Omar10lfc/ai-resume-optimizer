import { useEffect, useId, useRef, useState, type FC, type FormEvent } from "react";
import { Check, Plus, Trash, X } from "@phosphor-icons/react";
import {
  createGapPlan,
  deleteGapPlan,
  fetchGapPlans,
  graduateGapPlan,
  updateGapPlan,
} from "../api";
import { validateEvidenceUrl } from "../lib/bragTimeline";
import { formatInt } from "../lib/format";
import type { GapMilestone, GapPlan, GapPlanStatus } from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoDialog } from "./ui/CantoPrimitives";

const MAX_PLANS = 50;
const MAX_MILESTONES = 12;

const STATUS_LABELS: Record<GapPlanStatus, string> = {
  planned: "Planned",
  in_progress: "In progress",
  completed: "Completed",
};

const STATUS_BADGE_CLASSES: Record<GapPlanStatus, string> = {
  planned: "bg-inset border-line text-ink-2",
  in_progress: "bg-gold-tint border-gold/25 text-gold",
  completed: "bg-ok-tint border-ok/25 text-ok",
};

function makeStarterMilestones(skill: string): GapMilestone[] {
  const labelSkill = skill.trim() || "this skill";
  return [
    { id: "m-1", label: `Build a small working demo using ${labelSkill}`, done: false },
    { id: "m-2", label: "Test edge cases and document one trade-off", done: false },
    { id: "m-3", label: "Write a short outcome note with repo or doc link", done: false },
  ];
}

export interface GapPlannerDrawerProps {
  open: boolean;
  initialSkill?: string | null;
  initialExampleRoles?: string[];
  onClose: () => void;
  onPlanGraduated?: () => void;
}

export const GapPlannerDrawer: FC<GapPlannerDrawerProps> = ({
  open,
  initialSkill = null,
  initialExampleRoles = [],
  onClose,
  onPlanGraduated,
}) => {
  if (!open) return null;
  return (
    <GapPlannerDialog
      key={initialSkill || "all"}
      initialSkill={initialSkill}
      initialExampleRoles={initialExampleRoles}
      onClose={onClose}
      onPlanGraduated={onPlanGraduated}
    />
  );
};

const GapPlannerDialog: FC<{
  initialSkill: string | null;
  initialExampleRoles: string[];
  onClose: () => void;
  onPlanGraduated?: () => void;
}> = ({ initialSkill, initialExampleRoles, onClose, onPlanGraduated }) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const skillInputId = `${baseId}-skill`;
  const projTitleId = `${baseId}-project-title`;
  const urlInputId = `${baseId}-url`;
  const closeRef = useRef<HTMLButtonElement>(null);
  const projTitleRef = useRef<HTMLInputElement>(null);
  const skillRef = useRef<HTMLInputElement>(null);
  const urlRef = useRef<HTMLInputElement>(null);
  const graduateUrlRef = useRef<HTMLInputElement>(null);
  const submittingRef = useRef(false);
  const milestoneSeqRef = useRef(0);

  const [plans, setPlans] = useState<GapPlan[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState("");
  const [createOpen, setCreateOpen] = useState(false);

  const [skill, setSkill] = useState(initialSkill ?? "");
  const [projectTitle, setProjectTitle] = useState("");
  const [milestones, setMilestones] = useState<GapMilestone[]>(() =>
    makeStarterMilestones(initialSkill ?? ""),
  );
  const [evidenceUrl, setEvidenceUrl] = useState("");
  const [saving, setSaving] = useState(false);

  const [busyPlanId, setBusyPlanId] = useState<number | null>(null);
  const [armedDeleteId, setArmedDeleteId] = useState<number | null>(null);
  const [newMilestoneDraft, setNewMilestoneDraft] = useState<Record<number, string>>({});
  const [graduatePlanId, setGraduatePlanId] = useState<number | null>(null);
  const [graduateStory, setGraduateStory] = useState("");
  const [graduateUrl, setGraduateUrl] = useState("");

  useEffect(() => {
    let active = true;
    void fetchGapPlans()
      .then((loaded) => {
        if (!active) return;
        setPlans(loaded);
        if (initialSkill) {
          const norm = initialSkill.trim().toLowerCase();
          const hasPlan = loaded.some((p) => p.skill.trim().toLowerCase() === norm);
          if (!hasPlan && loaded.length < MAX_PLANS) {
            setCreateOpen(true);
          }
        }
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Could not load skill plans.");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [initialSkill]);

  useEffect(() => {
    if (!loading && createOpen) {
      if (skillRef.current && skillRef.current.value.trim()) projTitleRef.current?.focus();
      else skillRef.current?.focus();
    }
  }, [loading, createOpen]);

  const openNewPlan = (seedSkill = "") => {
    setError(null);
    setArmedDeleteId(null);
    setGraduatePlanId(null);
    setSkill(seedSkill);
    setProjectTitle("");
    setMilestones(makeStarterMilestones(seedSkill));
    setEvidenceUrl("");
    setCreateOpen(true);
  };

  const handleCreateSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (saving || submittingRef.current) return;
    setError(null);
    setStatusMsg("");
    const cleanSkill = skill.trim();
    const cleanTitle = projectTitle.trim();
    if (!cleanSkill) {
      setError("Enter the skill you want to build proof for.");
      skillRef.current?.focus();
      return;
    }
    if (!cleanTitle) {
      setError("Add a short mini-project title.");
      projTitleRef.current?.focus();
      return;
    }
    const urlCheck = validateEvidenceUrl(evidenceUrl);
    if (!urlCheck.ok) {
      setError(urlCheck.error);
      urlRef.current?.focus();
      return;
    }
    const cleanedMilestones = milestones
      .map((m, idx) => ({ id: m.id || `m-${idx + 1}`, label: m.label.trim(), done: m.done }))
      .filter((m) => m.label.length > 0)
      .slice(0, MAX_MILESTONES);

    submittingRef.current = true;
    setSaving(true);
    try {
      const created = await createGapPlan({
        skill: cleanSkill,
        project_title: cleanTitle,
        milestones: cleanedMilestones,
        evidence_url: urlCheck.url,
      });
      setPlans((prev) => [created, ...prev.filter((p) => p.id !== created.id)]);
      setCreateOpen(false);
      setStatusMsg(`Created plan for ${created.skill}.`);
      closeRef.current?.focus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create skill plan.");
    } finally {
      submittingRef.current = false;
      setSaving(false);
    }
  };

  const handleToggleMilestone = async (plan: GapPlan, milestoneId: string) => {
    if (busyPlanId !== null) return;
    const nextMilestones = plan.milestones.map((m) =>
      m.id === milestoneId ? { ...m, done: !m.done } : m,
    );
    setBusyPlanId(plan.id);
    setError(null);
    try {
      const updated = await updateGapPlan(plan.id, { milestones: nextMilestones });
      setPlans((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
      setStatusMsg(`Updated milestone on ${updated.project_title}. Status: ${STATUS_LABELS[updated.status]}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update milestone.");
    } finally {
      setBusyPlanId(null);
    }
  };

  const handleAddMilestoneToPlan = async (plan: GapPlan) => {
    const label = (newMilestoneDraft[plan.id] ?? "").trim();
    if (!label || busyPlanId !== null || plan.milestones.length >= MAX_MILESTONES) return;
    milestoneSeqRef.current += 1;
    const nextMilestones: GapMilestone[] = [
      ...plan.milestones,
      { id: `m-${plan.milestones.length + 1}-${milestoneSeqRef.current}`, label: label.slice(0, 160), done: false },
    ];
    setBusyPlanId(plan.id);
    setError(null);
    try {
      const updated = await updateGapPlan(plan.id, { milestones: nextMilestones });
      setPlans((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
      setNewMilestoneDraft((prev) => ({ ...prev, [plan.id]: "" }));
      setStatusMsg(`Added milestone to ${updated.project_title}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add milestone.");
    } finally {
      setBusyPlanId(null);
    }
  };

  const handleDeletePlan = async (plan: GapPlan) => {
    if (busyPlanId !== null) return;
    setBusyPlanId(plan.id);
    setError(null);
    try {
      await deleteGapPlan(plan.id);
      setPlans((prev) => prev.filter((p) => p.id !== plan.id));
      setArmedDeleteId(null);
      if (graduatePlanId === plan.id) setGraduatePlanId(null);
      setStatusMsg(`Deleted plan ${plan.project_title}.`);
      closeRef.current?.focus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete plan.");
    } finally {
      setBusyPlanId(null);
    }
  };

  const openGraduateForm = (plan: GapPlan) => {
    setError(null);
    setArmedDeleteId(null);
    setGraduatePlanId(plan.id);
    const doneLabels = plan.milestones.filter((m) => m.done).map((m) => m.label);
    setGraduateStory(
      doneLabels.length > 0
        ? `Built ${plan.project_title} using ${plan.skill}. Completed: ${doneLabels.join("; ")}.`
        : `Built ${plan.project_title} using ${plan.skill}.`,
    );
    setGraduateUrl(plan.evidence_url);
  };

  const handleGraduateSubmit = async (plan: GapPlan, e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (busyPlanId !== null) return;
    setError(null);
    const urlCheck = validateEvidenceUrl(graduateUrl);
    if (!urlCheck.ok) {
      setError(urlCheck.error);
      graduateUrlRef.current?.focus();
      return;
    }
    setBusyPlanId(plan.id);
    try {
      const res = await graduateGapPlan(plan.id, {
        title: plan.project_title,
        story: graduateStory.trim(),
        project_tag: plan.skill.slice(0, 60),
        evidence_url: urlCheck.url,
      });
      setPlans((prev) => prev.map((p) => (p.id === res.plan.id ? res.plan : p)));
      setGraduatePlanId(null);
      setStatusMsg(
        res.created
          ? `Added ${res.proof_item.title} to your Proof Vault.`
          : `Already logged in your Proof Vault as ${res.proof_item.title}.`,
      );
      onPlanGraduated?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not graduate plan to Proof Vault.");
    } finally {
      setBusyPlanId(null);
    }
  };

  return (
    <CantoDialog
      open
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeRef}
      backdropClassName="backdrop-blur-sm"
      popupClassName="w-[min(100vw-1.5rem,44rem)] max-w-2xl p-0 max-h-[90dvh] flex flex-col overflow-hidden"
    >
      <div className="shrink-0 flex items-center justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0">
          <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink truncate">
            Close the gap planner
          </h2>
          <p className="text-[13px] text-ink-3 truncate">
            {initialSkill
              ? `Build verified proof for ${initialSkill}`
              : `${formatInt(plans.length)} of ${MAX_PLANS} mini-project plans`}
          </p>
        </div>
        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="Close skill planner"
          className="w-10 h-10 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer shrink-0"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto px-5 py-4 space-y-4">
        <p role="status" className="sr-only">
          {statusMsg}
        </p>

        {error && <InlineAlert message={error} />}

        {createOpen ? (
          <form onSubmit={(e) => void handleCreateSubmit(e)} className="space-y-3.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[14px] font-semibold text-ink">New mini-project plan</h3>
              <button
                type="button"
                onClick={() => {
                  setCreateOpen(false);
                  setError(null);
                }}
                className="btn btn-ghost btn-sm min-h-9"
              >
                Cancel
              </button>
            </div>
            {initialExampleRoles.length > 0 && initialSkill && (
              <p className="text-[13px] text-ink-2">
                Asked in: {initialExampleRoles.slice(0, 3).join(", ")}
              </p>
            )}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label htmlFor={skillInputId} className="field-label">
                  Skill gap
                </label>
                <input
                  ref={skillRef}
                  id={skillInputId}
                  type="text"
                  maxLength={80}
                  value={skill}
                  onChange={(e) => setSkill(e.target.value)}
                  placeholder="e.g. Kubernetes"
                  className="input input-sm"
                />
              </div>
              <div>
                <label htmlFor={projTitleId} className="field-label">
                  Mini-project title
                </label>
                <input
                  ref={projTitleRef}
                  id={projTitleId}
                  type="text"
                  maxLength={120}
                  value={projectTitle}
                  onChange={(e) => setProjectTitle(e.target.value)}
                  placeholder="e.g. Deploy Go API with Helm on Kind"
                  className="input input-sm"
                />
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="field-label">Milestones (up to {MAX_MILESTONES})</span>
                <button
                  type="button"
                  disabled={milestones.length >= MAX_MILESTONES}
                  onClick={() => {
                    milestoneSeqRef.current += 1;
                    const newId = `m-new-${milestoneSeqRef.current}`;
                    setMilestones((prev) => [
                      ...prev,
                      { id: newId, label: "", done: false },
                    ]);
                  }}
                  className="btn btn-ghost btn-sm min-h-9 text-accent"
                >
                  <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Add step</span>
                </button>
              </div>
              {milestones.map((m, idx) => (
                <div key={m.id} className="flex items-center gap-2">
                  <input
                    type="text"
                    aria-label={`Milestone ${idx + 1}`}
                    maxLength={160}
                    value={m.label}
                    onChange={(e) => {
                      const val = e.target.value;
                      setMilestones((prev) =>
                        prev.map((row) => (row.id === m.id ? { ...row, label: val } : row)),
                      );
                    }}
                    placeholder={`Step ${idx + 1}`}
                    className="input input-sm flex-1"
                  />
                  {milestones.length > 1 && (
                    <button
                      type="button"
                      onClick={() => setMilestones((prev) => prev.filter((row) => row.id !== m.id))}
                      aria-label={`Remove milestone ${idx + 1}`}
                      className="w-9 h-9 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-danger hover:bg-danger-tint cursor-pointer shrink-0"
                    >
                      <Trash weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  )}
                </div>
              ))}
            </div>

            <div>
              <label htmlFor={urlInputId} className="field-label">
                Repo or doc link (optional, https://)
              </label>
              <input
                ref={urlRef}
                id={urlInputId}
                type="url"
                maxLength={500}
                value={evidenceUrl}
                onChange={(e) => setEvidenceUrl(e.target.value)}
                placeholder="https://github.com/you/project"
                className="input input-sm"
              />
            </div>

            <div className="flex items-center justify-end gap-2 pt-2 border-t border-line">
              <button
                type="button"
                onClick={() => {
                  setCreateOpen(false);
                  setError(null);
                }}
                className="btn btn-secondary min-h-10"
              >
                Cancel
              </button>
              <button type="submit" disabled={saving} className="btn btn-primary min-h-10">
                {saving ? "Saving..." : "Save plan"}
              </button>
            </div>
          </form>
        ) : loading ? (
          <p role="status" className="py-6 text-[13px] text-ink-3">
            Loading skill plans...
          </p>
        ) : (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-[13px] text-ink-2 max-w-[52ch] leading-relaxed">
                Turn recurring role gaps into small, real projects. Once finished, log the work straight into your Proof Vault.
              </p>
              <button
                type="button"
                disabled={plans.length >= MAX_PLANS}
                onClick={() => openNewPlan(initialSkill ?? "")}
                className="btn btn-primary min-h-10 shrink-0"
              >
                <Plus weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>New plan</span>
              </button>
            </div>

            {plans.length >= MAX_PLANS && (
              <p role="status" className="text-2xs text-ink-3">
                You reached the {MAX_PLANS}-plan limit. Delete an old plan to add another.
              </p>
            )}

            {plans.length === 0 ? (
              <div className="rounded-md2 border border-dashed border-line-strong p-6 text-center space-y-1.5">
                <p className="text-[14px] font-semibold text-ink">No gap plans yet</p>
                <p className="text-[13px] text-ink-2">
                  Pick a recurring skill from Journey and create a focused mini-project plan.
                </p>
              </div>
            ) : (
              <ul className="space-y-4">
                {(initialSkill
                  ? [...plans].sort((a, b) => {
                      const norm = initialSkill.trim().toLowerCase();
                      const aMatch = a.skill.trim().toLowerCase() === norm ? 1 : 0;
                      const bMatch = b.skill.trim().toLowerCase() === norm ? 1 : 0;
                      return bMatch - aMatch;
                    })
                  : plans
                ).map((plan) => {
                  const totalM = plan.milestones.length;
                  const doneM = plan.milestones.filter((m) => m.done).length;
                  const ratio = totalM > 0 ? doneM / totalM : plan.status === "completed" ? 1 : 0;
                  const isBusy = busyPlanId === plan.id;
                  const isArmed = armedDeleteId === plan.id;
                  const isGraduating = graduatePlanId === plan.id;
                  const urlCheck = validateEvidenceUrl(plan.evidence_url);
                  const safeUrl = urlCheck.ok ? urlCheck.url : "";

                  return (
                    <li key={plan.id} className="panel p-4 space-y-3">
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="min-w-0 space-y-1">
                          <h3 className="font-serif text-[16px] font-semibold text-ink [overflow-wrap:anywhere]">
                            {plan.project_title}
                          </h3>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="px-2 py-0.5 rounded-sm2 bg-accent-tint border border-accent/25 text-2xs font-semibold text-accent">
                              {plan.skill}
                            </span>
                            <span
                              className={`px-2 py-0.5 rounded-sm2 border text-2xs font-semibold ${STATUS_BADGE_CLASSES[plan.status]}`}
                            >
                              {STATUS_LABELS[plan.status]}
                            </span>
                            {plan.graduated_proof_id !== null && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-ok-tint border border-ok/25 text-2xs font-semibold text-ok">
                                <Check weight="bold" className="w-3 h-3" aria-hidden="true" />
                                <span>In Proof Vault</span>
                              </span>
                            )}
                          </div>
                        </div>
                        <span className="text-2xs text-ink-3 tabular-nums shrink-0">
                          {totalM > 0 ? `${formatInt(doneM)}/${formatInt(totalM)} done` : "No milestones"}
                        </span>
                      </div>

                      <div aria-hidden="true" className="h-1.5 w-full rounded-full bg-inset overflow-hidden">
                        <div
                          className="h-full w-full origin-left rtl:origin-right rounded-full bg-accent transition-transform duration-[220ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                          style={{ transform: `scaleX(${Math.max(0, Math.min(1, ratio))})` }}
                        />
                      </div>

                      {plan.milestones.length > 0 && (
                        <ul className="space-y-1.5">
                          {plan.milestones.map((m) => (
                            <li key={m.id}>
                              <label className="flex items-start gap-2.5 min-h-8 py-1 text-[13px] cursor-pointer">
                                <input
                                  type="checkbox"
                                  disabled={isBusy}
                                  checked={m.done}
                                  onChange={() => void handleToggleMilestone(plan, m.id)}
                                  className="mt-0.5 accent-[var(--accent)] shrink-0"
                                />
                                <span
                                  className={
                                    m.done ? "text-ink-3 line-through [overflow-wrap:anywhere]" : "text-ink [overflow-wrap:anywhere]"
                                  }
                                >
                                  {m.label}
                                </span>
                              </label>
                            </li>
                          ))}
                        </ul>
                      )}

                      {plan.milestones.length < MAX_MILESTONES && (
                        <div className="flex items-center gap-2">
                          <input
                            type="text"
                            maxLength={160}
                            aria-label={`Add milestone to ${plan.project_title}`}
                            value={newMilestoneDraft[plan.id] ?? ""}
                            onChange={(e) =>
                              setNewMilestoneDraft((prev) => ({ ...prev, [plan.id]: e.target.value }))
                            }
                            onKeyDown={(e) => {
                              if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                                e.preventDefault();
                                void handleAddMilestoneToPlan(plan);
                              }
                            }}
                            placeholder="Add another milestone..."
                            className="input input-sm flex-1"
                          />
                          <button
                            type="button"
                            disabled={isBusy || !(newMilestoneDraft[plan.id] ?? "").trim()}
                            onClick={() => void handleAddMilestoneToPlan(plan)}
                            className="btn btn-secondary btn-sm min-h-9 shrink-0"
                          >
                            Add
                          </button>
                        </div>
                      )}

                      {isGraduating && (
                        <form
                          onSubmit={(e) => void handleGraduateSubmit(plan, e)}
                          className="rounded-md2 border border-accent/25 bg-accent-tint p-3.5 space-y-2.5"
                        >
                          <p className="text-[13px] font-semibold text-ink">
                            Log completed proof to Proof Vault
                          </p>
                          <textarea
                            rows={3}
                            maxLength={4000}
                            aria-label="Outcome story for Proof Vault"
                            value={graduateStory}
                            onChange={(e) => setGraduateStory(e.target.value)}
                            className="input font-sans text-[13px] resize-y"
                          />
                          <input
                            ref={graduateUrlRef}
                            type="url"
                            maxLength={500}
                            aria-label="Evidence link for Proof Vault"
                            value={graduateUrl}
                            onChange={(e) => setGraduateUrl(e.target.value)}
                            placeholder="https://github.com/you/project (optional)"
                            className="input input-sm"
                          />
                          <div className="flex flex-wrap items-center justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setGraduatePlanId(null)}
                              className="btn btn-ghost btn-sm min-h-9"
                            >
                              Cancel
                            </button>
                            <button type="submit" disabled={isBusy} className="btn btn-primary btn-sm min-h-9">
                              {isBusy ? "Logging..." : "Graduate to Proof Vault"}
                            </button>
                          </div>
                        </form>
                      )}

                      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                        <div className="flex flex-wrap items-center gap-2">
                          {safeUrl && (
                            <a
                              href={safeUrl}
                              target="_blank"
                              rel="noreferrer noopener"
                              className="inline-flex items-center min-h-9 text-[13px] text-accent underline underline-offset-2 font-medium"
                            >
                              Project link
                              <span className="sr-only"> (opens in a new tab)</span>
                            </a>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          {plan.graduated_proof_id === null && !isGraduating && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => openGraduateForm(plan)}
                              className="btn btn-primary btn-sm min-h-9"
                            >
                              Log to Proof Vault
                            </button>
                          )}
                          {isArmed ? (
                            <span className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void handleDeletePlan(plan)}
                                aria-label={`Confirm delete plan ${plan.project_title}`}
                                className="btn btn-danger-primary btn-sm min-h-9"
                              >
                                {isBusy ? "Deleting..." : "Delete?"}
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => setArmedDeleteId(null)}
                                aria-label={`Cancel deleting plan ${plan.project_title}`}
                                className="btn btn-ghost btn-sm min-h-9"
                              >
                                Cancel
                              </button>
                            </span>
                          ) : (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => setArmedDeleteId(plan.id)}
                              aria-label={`Delete plan ${plan.project_title}`}
                              className="btn btn-ghost btn-sm min-h-9 text-ink-3 hover:text-danger"
                            >
                              <Trash weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </>
        )}
      </div>

      <div className="shrink-0 flex justify-end px-5 py-3 border-t border-line bg-surface">
        <button type="button" onClick={onClose} className="btn btn-secondary min-h-10">
          Close
        </button>
      </div>
    </CantoDialog>
  );
};

export default GapPlannerDrawer;
