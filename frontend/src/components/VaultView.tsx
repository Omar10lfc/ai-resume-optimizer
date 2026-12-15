import type { FC } from "react";
import { X } from "@phosphor-icons/react";

export interface VaultViewProps {
  initialDraftSkill?: string | null;
  onClearInitialDraftSkill?: () => void;
  onVaultChanged?: () => void;
}

/**
 * Proof Vault workspace shell. Stores reusable candidate stories and outcomes
 * matched against role gaps during Craft reviews.
 */
export const VaultView: FC<VaultViewProps> = ({
  initialDraftSkill,
  onClearInitialDraftSkill,
}) => {
  const draftSkill = initialDraftSkill?.trim() || "";

  return (
    <section className="panel p-6 sm:p-8 space-y-3 animate-in">
      <h1 className="canto-h1">Your living proof</h1>
      <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
        Keep your real stories, measurable outcomes, and skills in one calm place so Canto can match honest proof to future roles.
      </p>
      {draftSkill && (
        <div
          role="status"
          className="inline-flex flex-wrap items-center gap-2.5 px-3 py-2 rounded-md2 bg-accent-tint border border-accent/25 text-xs text-ink"
        >
          <span className="font-medium">Preparing proof for {draftSkill}</span>
          <button
            type="button"
            onClick={() => onClearInitialDraftSkill?.()}
            aria-label={`Clear draft skill ${draftSkill}`}
            className="inline-flex items-center gap-1 min-h-8 px-2 rounded-sm2 text-accent hover:bg-raised press-scale cursor-pointer font-medium"
          >
            <X weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Clear</span>
          </button>
        </div>
      )}
    </section>
  );
};

export default VaultView;
