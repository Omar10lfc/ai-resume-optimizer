import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { BookmarkSimpleIcon, NotePencilIcon } from "@phosphor-icons/react";
import { SAMPLE_BULLETS, SAMPLE_CANDIDATE } from "../data/site";

type StageView = "sheet" | "workspace";

export function AuthorshipStage() {
  const [view, setView] = useState<StageView>("sheet");
  const [selectedId, setSelectedId] = useState<string>(SAMPLE_BULLETS[0].id);
  const reduceMotion = useReducedMotion();

  const selected =
    SAMPLE_BULLETS.find((item) => item.id === selectedId) ?? SAMPLE_BULLETS[0];

  const transition = reduceMotion
    ? { duration: 0 }
    : { duration: 0.22, ease: [0.22, 1, 0.36, 1] as const };

  return (
    <div className="w-full max-w-5xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <p className="text-[0.875rem] text-ink-3">
          {view === "sheet"
            ? `${SAMPLE_CANDIDATE.summaryLine} (sample data, click any bullet)`
            : "Canto Craft workspace showing a clipped job posting beside your baseline resume"}
        </p>

        <div
          role="tablist"
          aria-label="Preview view"
          className="inline-flex rounded-md2 border border-line bg-inset p-1"
        >
          {(
            [
              { id: "sheet", label: "Authorship Sheet" },
              { id: "workspace", label: "Chrome workspace" },
            ] as const
          ).map((tab) => {
            const active = view === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setView(tab.id)}
                className={`min-h-8 rounded-sm2 px-3 text-[0.875rem] font-medium transition-[background-color,color,box-shadow] duration-150 cursor-pointer ${
                  active
                    ? "bg-surface text-ink shadow-card"
                    : "text-ink-2 hover:text-ink"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="card-surface overflow-hidden">
        <AnimatePresence mode="wait" initial={false}>
          {view === "sheet" ? (
            <motion.div
              key="sheet-view"
              initial={reduceMotion ? false : { opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={reduceMotion ? undefined : { opacity: 0, y: -4 }}
              transition={transition}
              className="grid grid-cols-1 lg:grid-cols-12"
            >
              <div className="lg:col-span-7 p-6 sm:p-8 border-b lg:border-b-0 lg:border-r border-line space-y-5 text-left">
                <div className="pb-4 border-b border-line flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <h2 className="font-serif text-[1.45rem] font-semibold tracking-[-0.01em] text-ink">
                      {SAMPLE_CANDIDATE.name}
                    </h2>
                    <p className="text-[0.875rem] text-ink-3">
                      {SAMPLE_CANDIDATE.role} application for {SAMPLE_CANDIDATE.company}
                    </p>
                  </div>
                </div>

                <ul className="space-y-3" aria-label="Sample resume bullets">
                  {SAMPLE_BULLETS.map((bullet) => {
                    const isSelected = bullet.id === selected.id;
                    const isVault = bullet.kind === "vault";
                    return (
                      <li key={bullet.id}>
                        <button
                          type="button"
                          aria-pressed={isSelected}
                          onClick={() => setSelectedId(bullet.id)}
                          className={`w-full text-left rounded-md2 border px-4 py-3.5 transition-[background-color,border-color,transform] duration-150 cursor-pointer flex items-start gap-3 active:scale-[0.99] ${
                            isSelected
                              ? isVault
                                ? "bg-gold-tint border-gold/40"
                                : "bg-accent-tint border-accent/40"
                              : "bg-canvas border-transparent hover:border-line-strong hover:bg-raised-hover"
                          }`}
                        >
                          <span
                            className={`mt-2 h-2.5 w-2.5 shrink-0 rounded-full ${
                              isVault ? "bg-gold-mark" : "bg-accent"
                            }`}
                            aria-hidden="true"
                          />
                          <span className="text-[0.95rem] leading-relaxed text-ink">
                            {bullet.text}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>

              <div className="lg:col-span-5 p-6 sm:p-8 bg-inset/50 text-left flex flex-col">
                <AnimatePresence mode="wait" initial={false}>
                  <motion.div
                    key={selected.id}
                    initial={reduceMotion ? false : { opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={reduceMotion ? undefined : { opacity: 0, y: -4 }}
                    transition={transition}
                    className="space-y-5"
                  >
                    <div
                      className={`inline-flex items-center gap-2 text-[0.875rem] font-semibold ${
                        selected.kind === "vault" ? "text-gold" : "text-accent"
                      }`}
                    >
                      {selected.kind === "vault" ? (
                        <BookmarkSimpleIcon size={16} weight="fill" aria-hidden="true" />
                      ) : (
                        <NotePencilIcon size={16} weight="bold" aria-hidden="true" />
                      )}
                      <span>
                        {selected.kind === "vault"
                          ? "Added from Proof Vault"
                          : "Refined from your draft"}
                      </span>
                    </div>

                    <div className="space-y-1.5">
                      <p className="text-[0.875rem] font-semibold text-ink">
                        {selected.originLabel}
                      </p>
                      <p className="text-[0.9rem] leading-relaxed text-ink-2">
                        {selected.originText}
                      </p>
                    </div>

                    <div className="pt-4 border-t border-line space-y-1.5">
                      <p className="text-[0.875rem] font-semibold text-ink">
                        Why it reads clearer
                      </p>
                      <p className="text-[0.9rem] leading-relaxed text-ink-2">
                        {selected.whyClearer}
                      </p>
                    </div>

                    <div className="pt-4 border-t border-line space-y-2">
                      <p className="text-[0.875rem] font-semibold text-ink">
                        Ready to speak (R-STAR-L)
                      </p>
                      <p className="text-[0.9rem] leading-relaxed text-ink-2">
                        {selected.talkingPoint}
                      </p>
                      <p className="text-[0.875rem] leading-relaxed text-ink-3">
                        <strong className="font-semibold text-ink-2">Reflection:</strong>{" "}
                        {selected.reflection}
                      </p>
                      <p className="text-[0.875rem] leading-relaxed text-ink-3">
                        <strong className="font-semibold text-accent">Link back:</strong>{" "}
                        {selected.linkBack}
                      </p>
                    </div>
                  </motion.div>
                </AnimatePresence>
              </div>
            </motion.div>
          ) : (
            <motion.div
              key="workspace-view"
              initial={reduceMotion ? false : { opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={reduceMotion ? undefined : { opacity: 0, y: -4 }}
              transition={transition}
              className="p-3 sm:p-4 bg-inset"
            >
              <img
                src="/images/canto-workspace.png"
                alt="Canto Craft workspace showing a clipped job posting beside the candidate baseline resume"
                width="1280"
                height="800"
                className="w-full h-auto rounded-md2 border border-line block"
              />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
