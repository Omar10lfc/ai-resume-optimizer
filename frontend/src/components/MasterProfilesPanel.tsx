import { useEffect, useId, useMemo, useRef, useState, type FC, type FormEvent } from "react";
import { ArrowsLeftRight, Check, FileText, NotePencil, Plus, Trash, X } from "@phosphor-icons/react";
import {
  createResumeProfile,
  deleteResumeProfile,
  fetchResumeProfiles,
  updateResumeProfile,
} from "../api";
import { formatInt, formatTimestamp, isValidTimestamp, plural } from "../lib/format";
import {
  buildSnapshotLabelFromProof,
  detectResumeSections,
  formatVaultBulletDraft,
  hasMatchingBullet,
  insertBulletIntoResume,
} from "../lib/resumeGraduation";
import { scanProseHygiene } from "../lib/proseHygiene";
import type { ProofItem, ResumeProfile } from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoDialog } from "./ui/CantoPrimitives";

const MAX_PROFILES = 10;

function countWords(text: string): number {
  return (text || "").trim().split(/\s+/).filter(Boolean).length;
}

export interface MasterProfilesPanelProps {
  open: boolean;
  onClose: () => void;
  profiles: ResumeProfile[];
  activeProfileId: number | null;
  seedResumeText?: string;
  onProfilesChanged: (updated?: ResumeProfile) => void;
  onUseProfile: (profile: ResumeProfile) => void;
  onOpenGrowthDiff: (profileId: number, profile?: ResumeProfile) => void;
}

export const MasterProfilesPanel: FC<MasterProfilesPanelProps> = ({
  open,
  onClose,
  profiles,
  activeProfileId,
  seedResumeText = "",
  onProfilesChanged,
  onUseProfile,
  onOpenGrowthDiff,
}) => {
  if (!open) return null;
  return (
    <MasterProfilesDialog
      onClose={onClose}
      profiles={profiles}
      activeProfileId={activeProfileId}
      seedResumeText={seedResumeText}
      onProfilesChanged={onProfilesChanged}
      onUseProfile={onUseProfile}
      onOpenGrowthDiff={onOpenGrowthDiff}
    />
  );
};

const MasterProfilesDialog: FC<{
  onClose: () => void;
  profiles: ResumeProfile[];
  activeProfileId: number | null;
  seedResumeText: string;
  onProfilesChanged: (updated?: ResumeProfile) => void;
  onUseProfile: (profile: ResumeProfile) => void;
  onOpenGrowthDiff: (profileId: number, profile?: ResumeProfile) => void;
}> = ({
  onClose,
  profiles,
  activeProfileId,
  seedResumeText,
  onProfilesChanged,
  onUseProfile,
  onOpenGrowthDiff,
}) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const nameId = `${baseId}-name`;
  const roleId = `${baseId}-role`;
  const textId = `${baseId}-text`;
  const snapLabelId = `${baseId}-snap-label`;
  const closeRef = useRef<HTMLButtonElement>(null);
  const nameRef = useRef<HTMLInputElement>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);

  const [formMode, setFormMode] = useState<"closed" | "create" | "edit">(() =>
    profiles.length === 0 && seedResumeText.trim() ? "create" : "closed",
  );
  const [editingId, setEditingId] = useState<number | null>(null);
  const [name, setName] = useState("");
  const [targetRole, setTargetRole] = useState("");
  const [resumeText, setResumeText] = useState(() =>
    profiles.length === 0 ? seedResumeText.trim() : "",
  );
  const [isDefault, setIsDefault] = useState(() => profiles.length === 0);
  const [saveSnapshot, setSaveSnapshot] = useState(true);
  const [snapshotLabel, setSnapshotLabel] = useState("");
  const [saving, setSaving] = useState(false);
  const [armedDeleteId, setArmedDeleteId] = useState<number | null>(null);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState("");

  useEffect(() => {
    if (formMode !== "closed") {
      nameRef.current?.focus();
    }
  }, [formMode]);

  const openCreate = () => {
    setError(null);
    setArmedDeleteId(null);
    setEditingId(null);
    setName("");
    setTargetRole("");
    setResumeText(seedResumeText.trim());
    setIsDefault(profiles.length === 0);
    setSaveSnapshot(true);
    setSnapshotLabel("Initial version");
    setFormMode("create");
  };

  const openEdit = (profile: ResumeProfile) => {
    setError(null);
    setArmedDeleteId(null);
    setEditingId(profile.id);
    setName(profile.name);
    setTargetRole(profile.target_role);
    setResumeText(profile.resume_text);
    setIsDefault(profile.is_default);
    setSaveSnapshot(false);
    setSnapshotLabel("");
    setFormMode("edit");
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (saving) return;
    setError(null);
    setStatusMsg("");
    const cleanName = name.trim();
    const cleanText = resumeText.trim();
    if (!cleanName) {
      setError("Enter a profile name.");
      nameRef.current?.focus();
      return;
    }
    if (!cleanText) {
      setError("Add resume text for this profile.");
      textRef.current?.focus();
      return;
    }

    setSaving(true);
    try {
      if (formMode === "create") {
        const created = await createResumeProfile({
          name: cleanName,
          target_role: targetRole.trim(),
          resume_text: cleanText,
          is_default: isDefault,
          snapshot_label: snapshotLabel.trim() || "Initial version",
        });
        setStatusMsg(`Saved profile ${created.name}.`);
        setFormMode("closed");
        onProfilesChanged(created);
      } else if (editingId !== null) {
        const updated = await updateResumeProfile(editingId, {
          name: cleanName,
          target_role: targetRole.trim(),
          resume_text: cleanText,
          is_default: isDefault,
          create_snapshot: saveSnapshot,
          snapshot_label: snapshotLabel.trim() || "Manual edit",
        });
        setStatusMsg(`Updated profile ${updated.name}.`);
        setFormMode("closed");
        setEditingId(null);
        onProfilesChanged(updated);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save profile.");
    } finally {
      setSaving(false);
    }
  };

  const handleSetDefault = async (profile: ResumeProfile) => {
    if (busyId !== null) return;
    setBusyId(profile.id);
    setError(null);
    try {
      const updated = await updateResumeProfile(profile.id, { is_default: true });
      setStatusMsg(`${updated.name} is now the default profile.`);
      onProfilesChanged(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not set default profile.");
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (profile: ResumeProfile) => {
    if (busyId !== null) return;
    setBusyId(profile.id);
    setError(null);
    try {
      await deleteResumeProfile(profile.id);
      setArmedDeleteId(null);
      setStatusMsg(`Deleted profile ${profile.name}.`);
      if (editingId === profile.id) {
        setFormMode("closed");
        setEditingId(null);
      }
      onProfilesChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete profile.");
    } finally {
      setBusyId(null);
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
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-md2 bg-accent-tint text-accent border border-accent/20 shrink-0">
            <FileText weight="bold" className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink truncate">
              Master Resume profiles
            </h2>
            <p className="text-[13px] text-ink-3 tabular-nums">
              {formatInt(profiles.length)} of {MAX_PROFILES} saved
            </p>
          </div>
        </div>
        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="Close Master Resume profiles"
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

        {formMode !== "closed" ? (
          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[14px] font-semibold text-ink">
                {formMode === "create" ? "New Master Resume profile" : "Edit Master Resume profile"}
              </h3>
              <button
                type="button"
                onClick={() => {
                  setFormMode("closed");
                  setEditingId(null);
                  setError(null);
                }}
                className="btn btn-ghost btn-sm min-h-9"
              >
                Cancel
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label htmlFor={nameId} className="field-label">
                  Profile name
                </label>
                <input
                  ref={nameRef}
                  id={nameId}
                  type="text"
                  maxLength={60}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g. Backend Staff"
                  className="input input-sm"
                />
              </div>
              <div>
                <label htmlFor={roleId} className="field-label">
                  Target role (optional)
                </label>
                <input
                  id={roleId}
                  type="text"
                  maxLength={100}
                  value={targetRole}
                  onChange={(e) => setTargetRole(e.target.value)}
                  placeholder="e.g. Staff Backend Engineer"
                  className="input input-sm"
                />
              </div>
            </div>
            <div>
              <label htmlFor={textId} className="field-label">
                Resume text (Markdown or plain text)
              </label>
              <textarea
                ref={textRef}
                id={textId}
                rows={10}
                maxLength={50000}
                value={resumeText}
                onChange={(e) => setResumeText(e.target.value)}
                placeholder="## Experience&#10;- Shipped payment APIs handling 12k RPS."
                className="input font-sans text-[13px] resize-y min-h-[12rem]"
              />
              <p className="text-2xs text-ink-3 mt-1 tabular-nums">
                {plural(countWords(resumeText), "word")} · saved locally
              </p>
            </div>
            <div className="space-y-2 pt-1">
              <label className="flex items-center gap-2 text-[13px] text-ink-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={isDefault}
                  onChange={(e) => setIsDefault(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span>Use as default profile in Craft</span>
              </label>
              {formMode === "edit" && (
                <label className="flex items-center gap-2 text-[13px] text-ink-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={saveSnapshot}
                    onChange={(e) => setSaveSnapshot(e.target.checked)}
                    className="accent-[var(--accent)]"
                  />
                  <span>Save a version snapshot for Career Growth Diff</span>
                </label>
              )}
              {(formMode === "create" || saveSnapshot) && (
                <div>
                  <label htmlFor={snapLabelId} className="field-label">
                    Snapshot label
                  </label>
                  <input
                    id={snapLabelId}
                    type="text"
                    maxLength={80}
                    value={snapshotLabel}
                    onChange={(e) => setSnapshotLabel(e.target.value)}
                    placeholder={formMode === "create" ? "Initial version" : "e.g. Updated Q1 metrics"}
                    className="input input-sm"
                  />
                </div>
              )}
            </div>
            <div className="flex items-center justify-end gap-2 pt-2 border-t border-line">
              <button
                type="button"
                onClick={() => {
                  setFormMode("closed");
                  setEditingId(null);
                  setError(null);
                }}
                className="btn btn-secondary min-h-10"
              >
                Cancel
              </button>
              <button type="submit" disabled={saving} className="btn btn-primary min-h-10">
                {saving ? "Saving..." : formMode === "create" ? "Save profile" : "Save changes"}
              </button>
            </div>
          </form>
        ) : (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-[13px] text-ink-2 max-w-[52ch] leading-relaxed">
                Keep named base resumes for different tracks, switch in one click, and promote verified Career Log wins into snapshots.
              </p>
              <button
                type="button"
                disabled={profiles.length >= MAX_PROFILES}
                onClick={openCreate}
                className="btn btn-primary min-h-10 shrink-0"
              >
                <Plus weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>New profile</span>
              </button>
            </div>
            {profiles.length >= MAX_PROFILES && (
              <p role="status" className="text-2xs text-ink-3">
                You reached the {MAX_PROFILES}-profile limit. Delete an unused profile to add another.
              </p>
            )}

            {profiles.length === 0 ? (
              <div className="rounded-md2 border border-dashed border-line-strong p-6 text-center space-y-1.5">
                <p className="text-[14px] font-semibold text-ink">No Master Resume profiles yet</p>
                <p className="text-[13px] text-ink-2 max-w-[48ch] mx-auto">
                  Save your current resume as a track (for example Backend, ML, or Tech Lead) to switch fast and track growth over time.
                </p>
              </div>
            ) : (
              <ul className="divide-y divide-line border border-line rounded-md2 bg-surface">
                {profiles.map((profile) => {
                  const isActive = activeProfileId === profile.id;
                  const isArmed = armedDeleteId === profile.id;
                  const isBusy = busyId === profile.id;
                  return (
                    <li key={profile.id} className="p-4 space-y-2.5">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <div className="min-w-0 space-y-0.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <h3 className="font-serif text-[16px] font-semibold text-ink [overflow-wrap:anywhere]">
                              {profile.name}
                            </h3>
                            {profile.is_default && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-accent-tint border border-accent/25 text-2xs font-semibold text-accent">
                                Default
                              </span>
                            )}
                            {isActive && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-info-tint border border-info/25 text-2xs font-semibold text-info">
                                In Craft
                              </span>
                            )}
                          </div>
                          {profile.target_role && (
                            <p className="text-[13px] text-ink-2">{profile.target_role}</p>
                          )}
                        </div>
                        <p className="text-2xs text-ink-3 tabular-nums">
                          {plural(countWords(profile.resume_text), "word")} · {plural(profile.snapshot_count, "snapshot")}
                          {isValidTimestamp(profile.updated_at) ? ` · ${formatTimestamp(profile.updated_at)}` : ""}
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => {
                            onUseProfile(profile);
                            onClose();
                          }}
                          className="btn btn-secondary btn-sm min-h-9"
                        >
                          <Check weight="bold" className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
                          <span>Use in Craft</span>
                        </button>
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onOpenGrowthDiff(profile.id, profile)}
                          className="btn btn-secondary btn-sm min-h-9"
                        >
                          <ArrowsLeftRight weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Growth diff</span>
                        </button>
                        {!profile.is_default && (
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => void handleSetDefault(profile)}
                            className="btn btn-ghost btn-sm min-h-9"
                          >
                            Set default
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => openEdit(profile)}
                          aria-label={`Edit profile ${profile.name}`}
                          className="btn btn-ghost btn-sm min-h-9"
                        >
                          <NotePencil weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Edit</span>
                        </button>
                        {isArmed ? (
                          <span className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => void handleDelete(profile)}
                              aria-label={`Confirm delete profile ${profile.name}`}
                              className="btn btn-danger-primary btn-sm min-h-9"
                            >
                              {isBusy ? "Deleting..." : "Delete?"}
                            </button>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => setArmedDeleteId(null)}
                              aria-label={`Cancel deleting profile ${profile.name}`}
                              className="btn btn-ghost btn-sm min-h-9"
                            >
                              Cancel
                            </button>
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => setArmedDeleteId(profile.id)}
                            aria-label={`Delete profile ${profile.name}`}
                            className="btn btn-ghost btn-sm min-h-9 text-ink-3 hover:text-danger"
                          >
                            <Trash weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>Delete</span>
                          </button>
                        )}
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

export interface PromoteToProfileModalProps {
  open: boolean;
  item: ProofItem | null;
  baseResumeText?: string;
  onClose: () => void;
  onPromoted?: (profile: ResumeProfile) => void;
  onOpenGrowthDiff?: (profileId: number, profile?: ResumeProfile) => void;
}

export const PromoteToProfileModal: FC<PromoteToProfileModalProps> = ({
  open,
  item,
  baseResumeText = "",
  onClose,
  onPromoted,
  onOpenGrowthDiff,
}) => {
  if (!open || !item) return null;
  return (
    <PromoteToProfileDialog
      key={item.id}
      item={item}
      baseResumeText={baseResumeText}
      onClose={onClose}
      onPromoted={onPromoted}
      onOpenGrowthDiff={onOpenGrowthDiff}
    />
  );
};

const PromoteToProfileDialog: FC<{
  item: ProofItem;
  baseResumeText: string;
  onClose: () => void;
  onPromoted?: (profile: ResumeProfile) => void;
  onOpenGrowthDiff?: (profileId: number, profile?: ResumeProfile) => void;
}> = ({ item, baseResumeText, onClose, onPromoted, onOpenGrowthDiff }) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const profileSelectId = `${baseId}-profile`;
  const newNameId = `${baseId}-new-name`;
  const newTextId = `${baseId}-new-text`;
  const sectionId = `${baseId}-section`;
  const bulletId = `${baseId}-bullet`;
  const snapLabelId = `${baseId}-snap-label`;
  const bulletRef = useRef<HTMLTextAreaElement>(null);
  const doneBtnRef = useRef<HTMLButtonElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);

  const draft = useMemo(() => formatVaultBulletDraft(item), [item]);
  const [profiles, setProfiles] = useState<ResumeProfile[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedProfileId, setSelectedProfileId] = useState<number | null>(null);
  const [newProfileName, setNewProfileName] = useState("Master Resume");
  const [newProfileText, setNewProfileText] = useState(
    () => baseResumeText.trim() || "## Experience\n",
  );
  const [selectedSectionId, setSelectedSectionId] = useState<string>("");
  const [bullet, setBullet] = useState(draft.bullet);
  const [snapshotLabel, setSnapshotLabel] = useState(buildSnapshotLabelFromProof(item));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedProfile, setSavedProfile] = useState<ResumeProfile | null>(null);

  useEffect(() => {
    let active = true;
    void fetchResumeProfiles()
      .then((list) => {
        if (!active) return;
        setProfiles(list);
        if (list.length > 0) {
          setSelectedProfileId(list[0].id);
        }
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Could not load Master Resume profiles.");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!loading && !savedProfile) {
      bulletRef.current?.focus();
    } else if (savedProfile) {
      doneBtnRef.current?.focus();
    }
  }, [loading, savedProfile]);

  const targetProfile = profiles.find((p) => p.id === selectedProfileId) ?? null;
  const activeResumeBody = targetProfile ? targetProfile.resume_text : newProfileText;
  const sections = useMemo(() => detectResumeSections(activeResumeBody), [activeResumeBody]);
  const effectiveSectionId =
    sections.some((s) => s.id === selectedSectionId) ? selectedSectionId : (sections[0]?.id ?? "__end__");
  const proseHits = useMemo(() => scanProseHygiene(bullet), [bullet]);
  const isDuplicate = useMemo(
    () => hasMatchingBullet(activeResumeBody, bullet),
    [activeResumeBody, bullet],
  );

  const handlePromote = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (saving) return;
    setError(null);
    const cleanBullet = bullet.trim();
    if (!cleanBullet || cleanBullet === "-") {
      setError("Write a resume bullet before saving.");
      bulletRef.current?.focus();
      return;
    }

    setSaving(true);
    try {
      const nextText = insertBulletIntoResume(activeResumeBody, effectiveSectionId, cleanBullet);
      const label = snapshotLabel.trim() || buildSnapshotLabelFromProof(item);
      let updated: ResumeProfile;
      if (targetProfile) {
        updated = await updateResumeProfile(targetProfile.id, {
          resume_text: nextText,
          create_snapshot: true,
          snapshot_label: label,
        });
      } else {
        const cleanName = newProfileName.trim() || "Master Resume";
        updated = await createResumeProfile({
          name: cleanName,
          resume_text: nextText,
          is_default: true,
          snapshot_label: label,
        });
      }
      setSavedProfile(updated);
      onPromoted?.(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not promote entry to Master Resume.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <CantoDialog
      open
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeBtnRef}
      backdropClassName="backdrop-blur-sm"
      popupClassName="w-[min(100vw-1.5rem,38rem)] max-w-xl p-0 max-h-[90dvh] flex flex-col overflow-hidden"
    >
      <div className="shrink-0 flex items-center justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0">
          <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink truncate">
            Promote to Master Resume
          </h2>
          <p className="text-[13px] text-ink-3 truncate">{item.title}</p>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close promote dialog"
          className="w-10 h-10 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer shrink-0"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto px-5 py-4 space-y-4">
        {error && <InlineAlert message={error} />}

        {savedProfile ? (
          <div className="space-y-4 py-2">
            <div
              role="status"
              className="rounded-md2 border border-accent/25 bg-accent-tint p-4 space-y-1.5"
            >
              <p className="text-[14px] font-semibold text-ink">
                Added to {savedProfile.name}
              </p>
              <p className="text-[13px] text-ink-2 leading-relaxed">
                Your verified bullet is saved and a new snapshot was recorded so you can track growth over time.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2">
              {onOpenGrowthDiff && (
                <button
                  type="button"
                  onClick={() => {
                    const prof = savedProfile;
                    onClose();
                    onOpenGrowthDiff(prof.id, prof);
                  }}
                  className="btn btn-secondary min-h-10"
                >
                  <ArrowsLeftRight weight="bold" className="w-4 h-4" aria-hidden="true" />
                  <span>Compare growth diff</span>
                </button>
              )}
              <button ref={doneBtnRef} type="button" onClick={onClose} className="btn btn-primary min-h-10">
                Done
              </button>
            </div>
          </div>
        ) : loading ? (
          <p role="status" className="py-6 text-[13px] text-ink-3">
            Loading Master Resume profiles...
          </p>
        ) : (
          <form onSubmit={(e) => void handlePromote(e)} className="space-y-3.5">
            {profiles.length > 0 ? (
              <div>
                <label htmlFor={profileSelectId} className="field-label">
                  Target Master Resume profile
                </label>
                <select
                  id={profileSelectId}
                  value={selectedProfileId ?? ""}
                  onChange={(e) => {
                    setSelectedProfileId(Number(e.target.value));
                    setSelectedSectionId("");
                  }}
                  className="input input-sm"
                >
                  {profiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}{p.is_default ? " (default)" : ""}
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <div className="rounded-md2 border border-line bg-inset p-3.5 space-y-3">
                <p className="text-[13px] text-ink-2 leading-relaxed">
                  Create your first Master Resume profile to hold this bullet and future snapshots.
                </p>
                <div>
                  <label htmlFor={newNameId} className="field-label">
                    Profile name
                  </label>
                  <input
                    id={newNameId}
                    type="text"
                    maxLength={60}
                    value={newProfileName}
                    onChange={(e) => setNewProfileName(e.target.value)}
                    className="input input-sm"
                  />
                </div>
                <div>
                  <label htmlFor={newTextId} className="field-label">
                    Base resume text
                  </label>
                  <textarea
                    id={newTextId}
                    rows={5}
                    maxLength={50000}
                    value={newProfileText}
                    onChange={(e) => setNewProfileText(e.target.value)}
                    className="input font-sans text-[13px] resize-y"
                  />
                </div>
              </div>
            )}

            <div>
              <label htmlFor={sectionId} className="field-label">
                Insert under section
              </label>
              <select
                id={sectionId}
                value={effectiveSectionId}
                onChange={(e) => setSelectedSectionId(e.target.value)}
                className="input input-sm"
              >
                {sections.map((sec) => (
                  <option key={sec.id} value={sec.id}>
                    {sec.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor={bulletId} className="field-label">
                Bullet to append (edit before saving)
              </label>
              <textarea
                ref={bulletRef}
                id={bulletId}
                rows={4}
                value={bullet}
                onChange={(e) => setBullet(e.target.value)}
                className="input font-sans text-[13px] resize-y"
              />
              {proseHits.length > 0 && (
                <p role="status" className="text-2xs text-warn mt-1.5 leading-relaxed">
                  Style note: consider replacing {proseHits.join(", ")} with plain wording.
                </p>
              )}
              {isDuplicate && (
                <p role="status" className="text-2xs text-warn mt-1.5 leading-relaxed">
                  A matching bullet is already in this profile.
                </p>
              )}
            </div>

            <div>
              <label htmlFor={snapLabelId} className="field-label">
                Snapshot label
              </label>
              <input
                id={snapLabelId}
                type="text"
                maxLength={80}
                value={snapshotLabel}
                onChange={(e) => setSnapshotLabel(e.target.value)}
                className="input input-sm"
              />
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2 pt-2 border-t border-line">
              <button type="button" onClick={onClose} className="btn btn-secondary min-h-10">
                Cancel
              </button>
              <button type="submit" disabled={saving} className="btn btn-primary min-h-10">
                {saving ? "Saving..." : "Add bullet & save snapshot"}
              </button>
            </div>
          </form>
        )}
      </div>
    </CantoDialog>
  );
};

export default MasterProfilesPanel;
