/**
 * Pure deterministic Track / Niche Fit Diagnostic.
 * Compares 2-4 target roles or job descriptions against real Proof Vault
 * stories and base resume text using word-boundary verification. Zero LLM calls.
 */

import type { ProofItem } from "../types.ts";
import {
  cleanProseText,
  containsEvidenceTerm,
  extractEvidenceKeywords,
} from "./proseHygiene.ts";

export interface TrackFitInputItem {
  id: string;
  name: string;
  jdText: string;
}

export interface MatchedVaultStory {
  id: number;
  title: string;
  matchedTerms: string[];
}

export interface TrackFitResult {
  id: string;
  name: string;
  overlapPct: number;
  matchedTerms: string[];
  missingTerms: string[];
  matchedVaultStories: MatchedVaultStory[];
  isTopFit: boolean;
  positioningNote: string;
}

export interface EvaluateTrackFitInput {
  tracks: ReadonlyArray<TrackFitInputItem>;
  vaultItems: ReadonlyArray<ProofItem>;
  baseResumeText?: string;
}

/**
 * Evaluate and rank target tracks by verified real-evidence overlap.
 * Never claims a skill as matched unless it passes a strict word-boundary
 * check against Proof Vault entries or base resume text.
 */
export function evaluateTrackFit(input: EvaluateTrackFitInput): TrackFitResult[] {
  const activeTracks = input.tracks.filter(
    (track) => track.name.trim().length > 0 || track.jdText.trim().length > 0,
  );
  if (activeTracks.length === 0) return [];

  const vaultText = input.vaultItems
    .map((item) => [item.title, item.story, ...(item.skills ?? [])].join(" "))
    .join("\n");
  const fullEvidenceText = `${vaultText}\n${input.baseResumeText ?? ""}`.trim();

  const evaluated: TrackFitResult[] = activeTracks.map((track) => {
    const name = cleanProseText(track.name) || "Untitled track";
    const jdKeywords = extractEvidenceKeywords(track.jdText, 18);
    const matchedTerms: string[] = [];
    const missingTerms: string[] = [];

    for (const kw of jdKeywords) {
      if (fullEvidenceText && containsEvidenceTerm(fullEvidenceText, kw)) {
        matchedTerms.push(kw);
      } else {
        missingTerms.push(kw);
      }
    }

    const overlapPct =
      jdKeywords.length > 0
        ? Math.round((matchedTerms.length / jdKeywords.length) * 100)
        : 0;

    const matchedVaultStories: MatchedVaultStory[] = [];
    for (const item of input.vaultItems) {
      const itemHay = [item.title, item.story, ...(item.skills ?? [])].join(" ");
      const storyHits = matchedTerms.filter((term) => containsEvidenceTerm(itemHay, term));
      if (storyHits.length > 0) {
        matchedVaultStories.push({
          id: item.id,
          title: cleanProseText(item.title),
          matchedTerms: storyHits,
        });
      }
    }
    matchedVaultStories.sort(
      (a, b) => b.matchedTerms.length - a.matchedTerms.length || a.id - b.id,
    );

    let positioningNote: string;
    if (jdKeywords.length === 0) {
      positioningNote = "Paste a job description for this track to measure real overlap.";
    } else if (matchedTerms.length === 0) {
      positioningNote = `No direct evidence matched ${name} yet. Add proof before committing a dedicated resume track.`;
    } else if (missingTerms.length === 0) {
      positioningNote = `Every extracted requirement for ${name} is backed by your existing proof.`;
    } else {
      positioningNote = `Backed by ${matchedTerms.length} of ${jdKeywords.length} signals. Biggest missing proof: ${missingTerms.slice(0, 2).join(", ")}.`;
    }

    return {
      id: track.id,
      name,
      overlapPct,
      matchedTerms,
      missingTerms,
      matchedVaultStories: matchedVaultStories.slice(0, 4),
      isTopFit: false,
      positioningNote,
    };
  });

  evaluated.sort(
    (a, b) =>
      b.overlapPct - a.overlapPct ||
      b.matchedTerms.length - a.matchedTerms.length ||
      a.name.localeCompare(b.name),
  );

  if (evaluated.length >= 2 && evaluated[0].overlapPct > 0) {
    evaluated[0].isTopFit = true;
  }

  return evaluated;
}
