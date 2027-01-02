import { useEffect, useId, useRef, useState, type FC, type FormEvent } from "react";
import { ArrowsLeftRight, Plus, X } from "@phosphor-icons/react";
import { createResumeProfileSnapshot, fetchResumeProfileSnapshots } from "../api";
import { formatTimestamp, isValidTimestamp } from "../lib/format";
import type { ResumeProfile, ResumeProfileSnapshot } from "../types";
import { DiffView } from "./DiffView";
import { InlineAlert } from "./InlineAlert";
import { CantoDialog } from "./ui/CantoPrimitives";

export interface GrowthDiffModalProps {
  open: boolean;
  profile: ResumeProfile | null;
  onClose: () => void;
  onSnapshotSaved?: () => void;
}

const CURRENT_OPTION = "__current__";

export const GrowthDiffModal: FC<GrowthDiffModalProps> = ({
  open,
  profile,
  onClose,
  onSnapshotSaved,
}) => {
  if (!open || !profile) return null;
  return (
    <GrowthDiffDialog
      key={profile.id}
      profile={profile}
      onClose={onClose}
      onSnapshotSaved={onSnapshotSaved}
    />
  );
};

const GrowthDiffDialog: FC<{
  profile: ResumeProfile;
  onClose: () => void;
  onSnapshotSaved?: () => void;
}> = ({ profile, onClose, onSnapshotSaved }) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const beforeId = `${baseId}-before`;
  const afterId = `${baseId}-after`;
  const snapLabelId = `${baseId}-snap-label`;
  const closeRef = useRef<HTMLButtonElement>(null);

  const [snapshots, setSnapshots] = useState<ResumeProfileSnapshot[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [beforeKey, setBeforeKey] = useState<string>(CURRENT_OPTION);
  const [afterKey, setAfterKey] = useState<string>(CURRENT_OPTION);
  const [newLabel, setNewLabel] = useState("");
  const [savingSnap, setSavingSnap] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

  useEffect(() => {
    let active = true;
    void fetchResumeProfileSnapshots(profile.id)
      .then((list) => {
        if (!active) return;
        setSnapshots(list);
        if (list.length >= 2) {
          setBeforeKey(String(list[1].id));
          setAfterKey(String(list[0].id));
        } else if (list.length === 1) {
          setBeforeKey(String(list[0].id));
          setAfterKey(CURRENT_OPTION);
        } else {
          setBeforeKey(CURRENT_OPTION);
          setAfterKey(CURRENT_OPTION);
        }
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Could not load resume snapshots.");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [profile.id]);

  const resolveText = (key: string): string => {
    if (key === CURRENT_OPTION) return profile.resume_text;
    const found = snapshots.find((s) => String(s.id) === key);
    return found ? found.resume_text : "";
  };

  const handleSaveSnapshot = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (savingSnap) return;
    setSavingSnap(true);
    setError(null);
    setStatusMsg("");
    try {
      const created = await createResumeProfileSnapshot(profile.id, {
        label: newLabel.trim() || "Saved snapshot",
        resume_text: profile.resume_text,
      });
      const next = [created, ...snapshots.filter((s) => s.id !== created.id)].slice(0, 20);
      setSnapshots(next);
      if (next.length >= 2) {
        setBeforeKey(String(next[1].id));
        setAfterKey(String(next[0].id));
      } else {
        setBeforeKey(String(created.id));
        setAfterKey(CURRENT_OPTION);
      }
      setNewLabel("");
      setStatusMsg(`Saved snapshot ${created.label}.`);
      onSnapshotSaved?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save snapshot.");
    } finally {
      setSavingSnap(false);
    }
  };

  const formatSnapOption = (snap: ResumeProfileSnapshot): string => {
    const ts = isValidTimestamp(snap.created_at) ? ` (${formatTimestamp(snap.created_at)})` : "";
    return `${snap.label || "Saved snapshot"}${ts}`;
  };

  const beforeText = resolveText(beforeKey);
  const afterText = resolveText(afterKey);
  const isIdentical = Boolean(beforeText && afterText && beforeText.trim() === afterText.trim());

  return (
    <CantoDialog
      open
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeRef}
      backdropClassName="backdrop-blur-sm"
      popupClassName="w-[min(100vw-1.5rem,56rem)] max-w-4xl p-0 max-h-[90dvh] flex flex-col overflow-hidden"
    >
      <div className="shrink-0 flex items-center justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-md2 bg-accent-tint text-accent border border-accent/20 shrink-0">
            <ArrowsLeftRight weight="bold" className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink truncate">
              Career growth diff
            </h2>
            <p className="text-[13px] text-ink-3 truncate">{profile.name}</p>
          </div>
        </div>
        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="Close career growth diff"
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

        {loading ? (
          <p role="status" className="py-8 text-[13px] text-ink-3">
            Loading saved snapshots...
          </p>
        ) : (
          <>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <label htmlFor={beforeId} className="field-label">
                  Earlier version
                </label>
                <select
                  id={beforeId}
                  value={beforeKey}
                  onChange={(e) => setBeforeKey(e.target.value)}
                  className="input input-sm"
                >
                  {snapshots.map((snap) => (
                    <option key={snap.id} value={String(snap.id)}>
                      {formatSnapOption(snap)}
                    </option>
                  ))}
                  <option value={CURRENT_OPTION}>Current profile</option>
                </select>
              </div>
              <div className="space-y-1">
                <label htmlFor={afterId} className="field-label">
                  Later version
                </label>
                <select
                  id={afterId}
                  value={afterKey}
                  onChange={(e) => setAfterKey(e.target.value)}
                  className="input input-sm"
                >
                  <option value={CURRENT_OPTION}>Current profile</option>
                  {snapshots.map((snap) => (
                    <option key={snap.id} value={String(snap.id)}>
                      {formatSnapOption(snap)}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {snapshots.length < 2 && (
              <p className="rounded-md2 border border-line bg-inset px-3.5 py-2.5 text-[13px] text-ink-2 leading-relaxed">
                This profile has {snapshots.length === 1 ? "1 saved snapshot" : "no saved snapshots yet"}. Save another snapshot or promote a Career Log entry to compare versions over time.
              </p>
            )}

            <form
              onSubmit={(e) => void handleSaveSnapshot(e)}
              className="flex flex-col sm:flex-row sm:items-end gap-2.5 p-3.5 rounded-md2 border border-line bg-inset"
            >
              <div className="flex-1 min-w-0 space-y-1">
                <label htmlFor={snapLabelId} className="field-label">
                  Save snapshot of current profile
                </label>
                <input
                  id={snapLabelId}
                  type="text"
                  maxLength={80}
                  value={newLabel}
                  onChange={(e) => setNewLabel(e.target.value)}
                  placeholder="e.g. Q1 2027 baseline"
                  className="input input-sm"
                />
              </div>
              <button
                type="submit"
                disabled={savingSnap}
                className="btn btn-secondary min-h-10 shrink-0"
              >
                <Plus weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{savingSnap ? "Saving..." : "Save snapshot"}</span>
              </button>
            </form>

            {isIdentical ? (
              <div className="rounded-md2 border border-dashed border-line-strong p-6 text-center space-y-1">
                <p className="text-[14px] font-semibold text-ink">No line differences yet</p>
                <p className="text-[13px] text-ink-2">
                  Pick two different snapshots or update this profile with a new Career Log bullet.
                </p>
              </div>
            ) : (
              <DiffView
                original={beforeText}
                optimized={afterText}
                beforeLabel="Earlier"
                afterLabel="Later"
              />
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

export default GrowthDiffModal;
