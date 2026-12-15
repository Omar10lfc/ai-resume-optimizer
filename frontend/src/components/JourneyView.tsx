import type { FC } from "react";
import type { ApplicationDetail } from "../types";

export interface JourneyViewProps {
  onCraftSavedChapter: (app: ApplicationDetail) => void;
  onAddProofForSkill: (skill: string) => void;
  refreshToken?: number;
}

/**
 * Journey workspace shell. Lists saved/tailored chapters, application stages,
 * and recurring skill gaps across roles.
 */
export const JourneyView: FC<JourneyViewProps> = () => {
  return (
    <section className="panel p-6 sm:p-8 space-y-3 animate-in">
      <h1 className="canto-h1">Your journey</h1>
      <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
        Every chapter you bookmark or tailor settles here so you can follow its progress and spot what roles keep asking for.
      </p>
    </section>
  );
};

export default JourneyView;
