import { useEffect, useId, useMemo, useRef, useState, type FC } from "react";
import { ArrowRight, Plus, Trash, X } from "@phosphor-icons/react";
import { fetchApplication, fetchApplicationsPage } from "../api";
import { evaluateTrackFit, type TrackFitInputItem } from "../lib/trackFit";
import type { ProofItem } from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoDialog } from "./ui/CantoPrimitives";

export interface TrackFitModalProps {
  open: boolean;
  onClose: () => void;
  vaultItems: ProofItem[];
  baseResumeText?: string;
  onPositionTrack: (payload: { targetRole: string; targetJd: string }) => void;
  onAddProofForSkill: (skill: string) => void;
}

const DEFAULT_TRACKS: TrackFitInputItem[] = [
  { id: "track-1", name: "", jdText: "" },
  { id: "track-2", name: "", jdText: "" },
];

export const TrackFitModal: FC<TrackFitModalProps> = ({
  open,
  onClose,
  vaultItems,
  baseResumeText = "",
  onPositionTrack,
  onAddProofForSkill,
}) => {
  if (!open) return null;
  return (
    <TrackFitDialog
      onClose={onClose}
      vaultItems={vaultItems}
      baseResumeText={baseResumeText}
      onPositionTrack={onPositionTrack}
      onAddProofForSkill={onAddProofForSkill}
    />
  );
};

const TrackFitDialog: FC<Omit<TrackFitModalProps, "open">> = ({
  onClose,
  vaultItems,
  baseResumeText = "",
  onPositionTrack,
  onAddProofForSkill,
}) => {
  const titleId = useId();
  const [tracks, setTracks] = useState<TrackFitInputItem[]>(DEFAULT_TRACKS);
  const [loadingJourney, setLoadingJourney] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadNote, setLoadNote] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const addTrackBtnRef = useRef<HTMLButtonElement>(null);
  const trackInputRefs = useRef(new Map<string, HTMLInputElement>());
  const unmountedRef = useRef(false);
  const nextIdRef = useRef(3);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  const results = useMemo(
    () => evaluateTrackFit({ tracks, vaultItems, baseResumeText }),
    [tracks, vaultItems, baseResumeText],
  );

  const trackById = useMemo(() => {
    const map = new Map<string, TrackFitInputItem>();
    for (const t of tracks) map.set(t.id, t);
    return map;
  }, [tracks]);

  const updateTrack = (id: string, patch: Partial<TrackFitInputItem>) => {
    setTracks((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));
  };

  const addTrack = () => {
    if (tracks.length >= 4) return;
    const id = `track-${nextIdRef.current++}`;
    setTracks((prev) => [...prev, { id, name: "", jdText: "" }]);
  };

  const removeTrack = (id: string) => {
    if (tracks.length <= 2) return;
    const idx = tracks.findIndex((t) => t.id === id);
    const nextTracks = tracks.filter((t) => t.id !== id);
    setTracks(nextTracks);
    const focusTarget = nextTracks[Math.max(0, idx - 1)];
    queueMicrotask(() => {
      if (focusTarget) {
        trackInputRefs.current.get(focusTarget.id)?.focus();
      } else {
        addTrackBtnRef.current?.focus();
      }
    });
  };

  const handleLoadFromJourney = async () => {
    if (loadingJourney) return;
    setLoadingJourney(true);
    setLoadError(null);
    setLoadNote(null);
    try {
      const page = await fetchApplicationsPage({ limit: 8, offset: 0 });
      if (unmountedRef.current) return;
      const apps = page.applications ?? [];
      if (apps.length === 0) {
        setLoadNote("No saved chapters found in Journey yet. Paste 2 job descriptions below.");
        return;
      }
      const details = await Promise.all(
        apps.slice(0, 6).map((summary) => fetchApplication(summary.id).catch(() => null)),
      );
      if (unmountedRef.current) return;
      const loaded = details
        .filter((d): d is NonNullable<typeof d> => Boolean(d && d.job_text && d.job_text.trim()))
        .slice(0, 4)
        .map((d, idx) => ({
          id: `journey-${d.id}-${idx}`,
          name: d.title?.trim() || `Chapter ${d.id}`,
          jdText: d.job_text.trim(),
        }));
      if (loaded.length === 0) {
        setLoadNote("Your saved Journey chapters do not have job descriptions yet.");
        return;
      }
      if (loaded.length === 1) {
        setTracks([loaded[0], { id: `track-${nextIdRef.current++}`, name: "", jdText: "" }]);
        setLoadNote("Loaded 1 chapter from Journey. Paste a second JD to compare.");
      } else {
        setTracks(loaded);
        setLoadNote(`Loaded ${loaded.length} chapters from Journey.`);
      }
    } catch (err) {
      if (!unmountedRef.current) {
        setLoadError(err instanceof Error ? err.message : "Could not load Journey chapters.");
      }
    } finally {
      if (!unmountedRef.current) {
        setLoadingJourney(false);
      }
    }
  };

  return (
    <CantoDialog
      open
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeBtnRef}
      popupClassName="p-0 max-w-3xl w-[min(100vw-1.5rem,48rem)] max-h-[88dvh] flex flex-col overflow-hidden"
    >
      <header className="shrink-0 flex items-start justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0 space-y-1">
          <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink leading-snug">
            Track fit check
          </h2>
          <p className="text-[13px] text-ink-2 max-w-[65ch] leading-relaxed">
            Compare 2 to 4 target roles against your real Proof Vault and base resume before committing to a resume track.
          </p>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close track fit check"
          className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </header>

      <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-5 space-y-6">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={loadingJourney}
            onClick={() => void handleLoadFromJourney()}
            className="btn btn-secondary btn-sm min-h-9"
          >
            {loadingJourney ? "Loading Journey..." : "Load from Journey chapters"}
          </button>
          {tracks.length < 4 && (
            <button
              ref={addTrackBtnRef}
              type="button"
              onClick={addTrack}
              className="btn btn-ghost btn-sm min-h-9"
            >
              <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Add track</span>
            </button>
          )}
        </div>

        {loadError && <InlineAlert message={loadError} />}
        {loadNote && (
          <p role="status" className="text-[13px] text-ink-2">
            {loadNote}
          </p>
        )}

        <section className="space-y-4" aria-label="Tracks to compare">
          {tracks.map((track, idx) => {
            const nameId = `${titleId}-name-${track.id}`;
            const jdId = `${titleId}-jd-${track.id}`;
            return (
              <div key={track.id} className="pb-4 border-b border-line space-y-2.5 last:border-b-0 last:pb-0">
                <div className="flex items-end gap-2">
                  <div className="min-w-0 flex-1 space-y-1">
                    <label htmlFor={nameId} className="block text-[13px] font-semibold text-ink">
                      Track {idx + 1} name
                    </label>
                    <input
                      ref={(el) => {
                        if (el) trackInputRefs.current.set(track.id, el);
                        else trackInputRefs.current.delete(track.id);
                      }}
                      id={nameId}
                      type="text"
                      maxLength={80}
                      value={track.name}
                      onChange={(e) => updateTrack(track.id, { name: e.target.value })}
                      placeholder={idx === 0 ? "e.g., Product Data Scientist" : "e.g., Analytics Engineer"}
                      className="input"
                    />
                  </div>
                  {tracks.length > 2 && (
                    <button
                      type="button"
                      onClick={() => removeTrack(track.id)}
                      aria-label={`Remove track ${idx + 1}`}
                      className="w-10 h-10 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-danger [@media(hover:hover)_and_(pointer:fine)]:hover:bg-danger-tint cursor-pointer"
                    >
                      <Trash weight="regular" className="w-4 h-4" aria-hidden="true" />
                    </button>
                  )}
                </div>
                <div className="space-y-1">
                  <label htmlFor={jdId} className="block text-[13px] font-medium text-ink-2">
                    Representative job description
                  </label>
                  <textarea
                    id={jdId}
                    rows={3}
                    value={track.jdText}
                    onChange={(e) => updateTrack(track.id, { jdText: e.target.value })}
                    placeholder="Paste role responsibilities and required skills..."
                    className="input leading-relaxed"
                  />
                </div>
              </div>
            );
          })}
        </section>

        <section className="pt-4 border-t border-line space-y-4" aria-label="Track fit ranking">
          <h3 className="font-serif text-[18px] font-semibold text-ink">
            Evidence overlap ranking
          </h3>
          {results.length === 0 ? (
            <p className="text-[13px] text-ink-3 max-w-[65ch]">
              Enter at least one track name and paste its job description above to compare real evidence overlap.
            </p>
          ) : (
            <ul className="divide-y divide-line">
              {results.map((item) => {
                const rawTrack = trackById.get(item.id);
                const topGap = item.missingTerms[0] ?? null;
                return (
                  <li key={item.id} className="py-4 first:pt-0 last:pb-0 space-y-3">
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2 min-w-0">
                        <span className="text-[15px] font-semibold text-ink [overflow-wrap:anywhere]">
                          {item.name}
                        </span>
                        {item.isTopFit && (
                          <span className="px-2 py-0.5 rounded-sm2 bg-ok-tint border border-ok/30 text-[13px] font-semibold text-ok">
                            Top fit
                          </span>
                        )}
                      </div>
                      <span className="text-[15px] font-semibold text-ink tabular-nums shrink-0">
                        {item.overlapPct}% overlap
                      </span>
                    </div>

                    <div aria-hidden="true" className="h-2 w-full rounded-full bg-inset overflow-hidden">
                      <div
                        className="h-full w-full origin-left rtl:origin-right rounded-full bg-accent transition-transform duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                        style={{ transform: `scaleX(${Math.max(0, Math.min(1, item.overlapPct / 100))})` }}
                      />
                    </div>

                    <p className="text-[13px] text-ink-2 max-w-[65ch] leading-relaxed">
                      {item.positioningNote}
                    </p>

                    {item.matchedVaultStories.length > 0 && (
                      <div className="space-y-1">
                        <span className="text-[13px] font-semibold text-ink-2">
                          Matched Proof Vault stories
                        </span>
                        <div className="flex flex-wrap gap-1.5">
                          {item.matchedVaultStories.map((story) => (
                            <span
                              key={story.id}
                              className="px-2.5 py-1 rounded-sm2 border border-ok/25 bg-ok-tint text-[13px] text-ok font-medium [overflow-wrap:anywhere]"
                            >
                              {story.title}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    {item.missingTerms.length > 0 && (
                      <div className="space-y-1">
                        <span className="text-[13px] font-semibold text-ink-2">
                          Not in your proof yet
                        </span>
                        <div className="flex flex-wrap gap-1.5">
                          {item.missingTerms.slice(0, 8).map((term) => (
                            <span
                              key={term}
                              className="px-2.5 py-1 rounded-sm2 border border-line bg-inset text-[13px] text-ink-2 [overflow-wrap:anywhere]"
                            >
                              {term}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() =>
                          onPositionTrack({
                            targetRole: item.name,
                            targetJd: rawTrack?.jdText ?? "",
                          })
                        }
                        className="btn btn-secondary btn-sm min-h-9"
                      >
                        <span>Position LinkedIn for this track</span>
                        <ArrowRight weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                      {topGap && (
                        <button
                          type="button"
                          onClick={() => onAddProofForSkill(topGap)}
                          className="btn btn-ghost btn-sm min-h-9 max-w-full text-left [overflow-wrap:anywhere]"
                        >
                          <Plus weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          <span>Add proof for {topGap}</span>
                        </button>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>

      <footer className="shrink-0 flex items-center justify-end gap-2 px-5 py-3.5 border-t border-line bg-surface">
        <button type="button" onClick={onClose} className="btn btn-primary min-h-10 px-4">
          Done
        </button>
      </footer>
    </CantoDialog>
  );
};

export default TrackFitModal;
