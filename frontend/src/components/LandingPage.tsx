import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  ArrowRight,
  BookOpen,
  Check,
  Code2,
  FileText,
  MessageSquare,
  Moon,
  Search,
  Sun,
} from "lucide-react";
import { useTheme } from "../context/ThemeContext";
import { SOURCE_TILE } from "../lib/sourceBrands";
import type { BrandSource } from "../lib/sourceBrands";
import { BujhaMark } from "./BujhaMark";
import { SourceLogo } from "./SourceLogo";

interface LandingPageProps {
  onTryDemo: () => void;
  onSignIn: () => void;
}

/** Shared focus ring for every control on the page. */
const FOCUS =
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]";

const PRIMARY_BUTTON = [
  "group inline-flex items-center justify-center gap-2 rounded-md bg-[var(--ink)] text-sm font-medium text-[var(--paper)] shadow-sm",
  "transition-[transform,box-shadow,background-color] duration-200 hover:-translate-y-px hover:shadow-md",
  "hover:bg-[color-mix(in_oklab,var(--ink)_88%,var(--accent))] active:translate-y-0",
  FOCUS,
].join(" ");

const NAV_LINK = [
  "rounded-sm font-[family-name:var(--font-mono)] text-[11px] uppercase tracking-[0.1em] text-[var(--ink-soft)]",
  "transition-colors duration-200 hover:text-[var(--ink)]",
  FOCUS,
].join(" ");

function prefersReducedMotion() {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

export function LandingPage({ onTryDemo, onSignIn }: LandingPageProps) {
  const workflowRef = useRef<HTMLElement | null>(null);
  const capabilitiesRef = useRef<HTMLElement | null>(null);

  // Sections reveal once and then stay put. Without IntersectionObserver
  // (or with reduced motion) they start visible, so content is never hidden.
  const revealUpFront = typeof IntersectionObserver === "undefined" || prefersReducedMotion();
  const [workflowVisible, setWorkflowVisible] = useState(revealUpFront);
  const [capabilitiesVisible, setCapabilitiesVisible] = useState(revealUpFront);
  const [capabilitiesInView, setCapabilitiesInView] = useState(false);
  const [activeCapability, setActiveCapability] = useState(1);
  const [autoplay, setAutoplay] = useState(!prefersReducedMotion());
  const { theme, toggleTheme } = useTheme();

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.target === workflowRef.current && entry.isIntersecting) {
            setWorkflowVisible(true);
          }
          if (entry.target === capabilitiesRef.current) {
            setCapabilitiesInView(entry.isIntersecting);
            if (entry.isIntersecting) setCapabilitiesVisible(true);
          }
        });
      },
      { threshold: 0.18 },
    );

    if (workflowRef.current) observer.observe(workflowRef.current);
    if (capabilitiesRef.current) observer.observe(capabilitiesRef.current);

    return () => observer.disconnect();
  }, []);

  // Rotate the capability preview while it is on screen, until the visitor
  // picks one themselves.
  useEffect(() => {
    if (!capabilitiesInView || !autoplay) return;
    const interval = window.setInterval(() => {
      setActiveCapability((current) => (current + 1) % 3);
    }, 4600);
    return () => window.clearInterval(interval);
  }, [capabilitiesInView, autoplay]);

  const selectCapability = (index: number) => {
    setAutoplay(false);
    setActiveCapability(index);
  };

  return (
    <div
      className="min-h-screen overflow-x-hidden bg-[var(--paper)] text-[var(--ink)] transition-colors duration-300"
    >
      {/* ======================================================
          NAVIGATION
      ====================================================== */}

      <header className="sticky top-0 z-50 border-b border-[var(--line)] bg-[var(--paper)]/90 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6 lg:px-8">
          <button
            onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
            aria-label="Bujha AI, back to top"
            className={`flex items-center gap-1.5 rounded-md ${FOCUS}`}
          >
            <BujhaMark title="" className="h-9 w-9" />
            <span className="font-[family-name:var(--font-display)] text-[15px] font-semibold tracking-[-0.02em]">
              Bujha AI
            </span>
          </button>

          <nav aria-label="Page sections" className="hidden items-center gap-7 md:flex">
            <a href="#product" className={NAV_LINK}>
              Product
            </a>
            <a href="#workflow" className={NAV_LINK}>
              How it works
            </a>
            <a href="#capabilities" className={NAV_LINK}>
              Capabilities
            </a>
          </nav>

          <div className="flex items-center gap-2">
            <button
              onClick={toggleTheme}
              aria-label={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
              className={`inline-flex h-9 w-9 items-center justify-center rounded-md border border-[var(--line)] text-[var(--ink-soft)] transition-colors duration-200 hover:bg-[var(--paper-dim)] hover:text-[var(--ink)] ${FOCUS}`}
            >
              {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
            </button>

            <button
              onClick={onSignIn}
              className={`hidden rounded-md px-3.5 py-2 text-sm font-medium text-[var(--ink-soft)] transition-colors duration-200 hover:bg-[var(--paper-dim)] hover:text-[var(--ink)] sm:inline-flex ${FOCUS}`}
            >
              Sign in
            </button>
            <button
              onClick={onTryDemo}
              className={`${PRIMARY_BUTTON} px-4 py-2.5`}
            >
              Try demo
              <ArrowRight size={15} className="transition-transform duration-200 group-hover:translate-x-0.5" />
            </button>
          </div>
        </div>
      </header>

      <main>
        {/* ======================================================
            HERO
        ====================================================== */}

        <section id="product" className="relative scroll-mt-16 border-b border-[var(--line)]">
          {/* Blueprint grid backdrop, faded at the edges */}
          <div
            aria-hidden
            className="pointer-events-none absolute inset-0"
            style={{
              backgroundImage:
                "linear-gradient(var(--line-soft) 1px, transparent 1px), linear-gradient(90deg, var(--line-soft) 1px, transparent 1px)",
              backgroundSize: "34px 34px",
              WebkitMaskImage:
                "radial-gradient(ellipse 70% 55% at 50% 20%, black 40%, transparent 85%)",
              maskImage:
                "radial-gradient(ellipse 70% 55% at 50% 20%, black 40%, transparent 85%)",
            }}
          />

          <div className="relative mx-auto max-w-7xl px-6 pb-24 pt-20 lg:px-8 lg:pb-32 lg:pt-28">
            <div className="mx-auto max-w-4xl text-center">
              <h1 className="animate-[fadeUp_0.75s_cubic-bezier(0.16,1,0.3,1)_both] text-balance font-[family-name:var(--font-display)] text-[44px] font-semibold leading-[1] tracking-[-0.035em] text-[var(--ink)] sm:text-6xl lg:text-[76px]">
                Trace the sources.
                <br />
                <span className="text-[var(--accent)]">Reach</span> the answer.
              </h1>

              {/* Description */}
              <p className="mx-auto mt-7 max-w-2xl animate-[fadeUp_0.75s_0.08s_cubic-bezier(0.16,1,0.3,1)_both] text-pretty text-base leading-7 text-[var(--ink-soft)] sm:text-lg">
                Discover research, organize the sources that matter, and ask
                grounded questions across your documents and code — all in one
                focused workspace.
              </p>

              {/* CTA */}
              <div className="mt-9 flex animate-[fadeUp_0.75s_0.16s_cubic-bezier(0.16,1,0.3,1)_both] flex-col justify-center gap-3 sm:flex-row">
                <button onClick={onTryDemo} className={`${PRIMARY_BUTTON} px-5 py-3`}>
                  Try the demo
                  <ArrowRight size={16} className="transition-transform duration-200 group-hover:translate-x-0.5" />
                </button>
                <button
                  onClick={onSignIn}
                  className={`inline-flex items-center justify-center rounded-md border border-[var(--line)] bg-[var(--paper)] px-5 py-3 text-sm font-medium text-[var(--ink)] transition-[transform,background-color] duration-200 hover:-translate-y-px hover:bg-[var(--paper-dim)] active:translate-y-0 ${FOCUS}`}
                >
                  Sign in
                </button>
              </div>

              <p className="mt-4 animate-[fadeIn_0.7s_0.3s_ease-out_both] font-[family-name:var(--font-mono)] text-[11px] text-[var(--muted)]">
                No account required for the demo.
              </p>
            </div>

            {/* ==================================================
                PRODUCT SHOWCASE — framed like a pinned spec sheet
            ================================================== */}

            {/* Decorative picture of the app: hidden from assistive tech so its
                fake headings and buttons don't pollute the page outline. */}
            <div aria-hidden className="relative mx-auto mt-16 max-w-6xl select-none lg:mt-20">
              <div className="relative animate-[previewIn_1s_0.22s_cubic-bezier(0.16,1,0.3,1)_both]">
                <CornerBrackets color="var(--accent)" size={18} />
                <div
                  className="overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--paper)]"
                  style={{ boxShadow: "var(--shadow-lg)" }}
                >
                  {/* Browser top */}
                  <div className="flex h-11 items-center border-b border-[var(--line-soft)] px-4">
                    <div className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full border border-[var(--line)]" />
                      <span className="h-2.5 w-2.5 rounded-full border border-[var(--line)]" />
                      <span className="h-2.5 w-2.5 rounded-full border border-[var(--line)]" />
                    </div>
                    <div className="mx-auto hidden rounded-md border border-[var(--line-soft)] bg-[var(--paper-dim)] px-16 py-1.5 font-[family-name:var(--font-mono)] text-[10px] text-[var(--muted)] sm:block">
                      bujha.vercel.app
                    </div>
                    <span className="ml-auto hidden font-[family-name:var(--font-mono)] text-[9px] uppercase tracking-[0.12em] text-[var(--muted)] sm:block">
                      REF—014
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-[190px_1fr]">
                    {/* App sidebar */}
                    <div className="hidden border-r border-[var(--line-soft)] bg-[var(--paper-dim)] p-4 md:block">
                      <div className="flex items-center gap-1.5">
                        <BujhaMark title="" className="h-7 w-7" />
                        <span className="font-[family-name:var(--font-display)] text-[11px] font-semibold">
                          Bujha AI
                        </span>
                      </div>

                      <div className="mt-8">
                        <p className="px-2 font-[family-name:var(--font-mono)] text-[9px] uppercase tracking-[0.16em] text-[var(--muted)]">
                          Workspace
                        </p>
                        <div className="mt-2 space-y-1">
                          <MiniNav icon={<div className="h-3 w-3 rounded-sm bg-[var(--ink)]" />} label="Overview" active />
                          <MiniNav icon={<FileText size={12} />} label="Sources" />
                          <MiniNav icon={<Search size={12} />} label="Discover" />
                          <MiniNav icon={<BookOpen size={12} />} label="Chat" />
                        </div>
                      </div>

                      <div className="mt-10">
                        <p className="px-2 font-[family-name:var(--font-mono)] text-[9px] uppercase tracking-[0.16em] text-[var(--muted)]">
                          Active
                        </p>
                        <div className="mt-3 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-3">
                          <p className="truncate text-[10px] font-medium">Vision Mamba Research</p>
                          <p className="mt-1 font-[family-name:var(--font-mono)] text-[9px] text-[var(--muted)]">21 sources</p>
                        </div>
                      </div>
                    </div>

                    {/* App content */}
                    <div className="min-h-[460px] p-5 sm:p-7">
                      <div className="flex items-start justify-between gap-4">
                        <div>
                          <p className="font-[family-name:var(--font-mono)] text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">
                            Research workspace
                          </p>
                          <h2 className="mt-1.5 font-[family-name:var(--font-display)] text-xl font-semibold tracking-tight">
                            Vision Mamba Research
                          </h2>
                          <p className="mt-1 text-xs text-[var(--ink-soft)]">
                            Understanding Vision Mamba, ViT, and state space models.
                          </p>
                        </div>
                        <span className="hidden shrink-0 rounded-md border border-[var(--line)] px-3 py-1.5 text-[10px] font-medium text-[var(--ink-soft)] sm:block">
                          View sources
                        </span>
                      </div>

                      {/* Metrics */}
                      <div className="mt-7 grid grid-cols-3 divide-x divide-[var(--line-soft)] rounded-xl border border-[var(--line)]">
                        <Metric value="21" label="Sources" />
                        <Metric value="12" label="Papers" />
                        <Metric value="4" label="Repositories" />
                      </div>

                      {/* Source list */}
                      <div className="mt-5 overflow-hidden rounded-xl border border-[var(--line)]">
                        <div className="flex items-center justify-between border-b border-[var(--line-soft)] px-4 py-3">
                          <span className="text-[11px] font-semibold">Recently added</span>
                          <span className="font-[family-name:var(--font-mono)] text-[10px] text-[var(--muted)]">View all</span>
                        </div>
                        <SourceRow brand="arxiv" title="Vision Mamba: Efficient Visual Representation Learning" meta="arXiv · 2024" />
                        <SourceRow brand="github" title="Vim" meta="GitHub · hustvl/Vim" />
                        <SourceRow icon={<FileText size={14} />} title="thesis-draft-ch3.pdf" meta="Document · PDF" />
                      </div>

                      {/* AI interaction */}
                      <div className="mt-5 rounded-xl border border-[var(--line)] bg-[var(--paper-dim)] p-4">
                        <div className="flex gap-3">
                          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--paper)] shadow-sm">
                            <MessageSquare size={14} className="text-[var(--cyan)]" />
                          </div>
                          <div className="min-w-0">
                            <p className="font-[family-name:var(--font-mono)] text-[10px] uppercase tracking-[0.1em] text-[var(--muted)]">
                              Ask your sources
                            </p>
                            <p className="mt-1.5 text-xs leading-5 text-[var(--ink-soft)]">
                              How does the repository implementation differ from
                              the approach described in the paper?
                            </p>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ======================================================
            WORKFLOW
        ====================================================== */}

        <section ref={workflowRef} id="workflow" className="scroll-mt-16 border-b border-[var(--line)]">
          <div className="mx-auto max-w-7xl px-6 py-20 lg:px-8 lg:py-24">
            <SectionIntro visible={workflowVisible} title="Four steps, one straight line.">
              Keep discovery, sources, and questions together instead of
              spreading your research across different tools.
            </SectionIntro>

            <div className="relative mt-12">
              {/* Connector line with a traveling pulse once visible */}
              {/* Runs from the centre of step 01 to the centre of step 04
                  (column 4 starts at 75% + 0.75 × the 24px gap; box is 40px). */}
              <div aria-hidden className="pointer-events-none absolute left-5 right-[calc(25%-38px)] top-5 hidden h-px overflow-hidden md:block">
                <div
                  className={[
                    "h-full origin-left bg-[var(--line)]",
                    "transition-transform duration-[1400ms] ease-out",
                    workflowVisible ? "scale-x-100" : "scale-x-0",
                  ].join(" ")}
                />
                {workflowVisible && (
                  <div
                    className="absolute top-0 h-px w-24 bg-gradient-to-r from-transparent via-[var(--accent)] to-transparent [animation:travel_3.2s_ease-in-out_1.2s_infinite]"
                  />
                )}
              </div>

              <div className="grid gap-8 sm:grid-cols-2 md:grid-cols-4 md:gap-6">
                <WorkflowStep number="01" title="Discover" description="Find papers, repositories, models, and datasets relevant to your topic." visible={workflowVisible} delay="0ms" />
                <WorkflowStep number="02" title="Collect" description="Bring the sources that matter into one research workspace." visible={workflowVisible} delay="120ms" />
                <WorkflowStep number="03" title="Ask" description="Ask questions about your documents and repositories." visible={workflowVisible} delay="240ms" />
                <WorkflowStep number="04" title="Connect" description="Compare evidence and understand relationships across sources." visible={workflowVisible} delay="360ms" />
              </div>
            </div>
          </div>
        </section>

        {/* ======================================================
            CAPABILITIES
        ====================================================== */}

        <section ref={capabilitiesRef} id="capabilities" className="scroll-mt-16 border-b border-[var(--line)]">
          <div className="mx-auto max-w-7xl px-6 py-20 lg:px-8 lg:py-24">
            <SectionIntro visible={capabilitiesVisible} title="Every source, one map.">
              A focused set of tools for finding information, understanding
              it, and tracing the connections between different sources.
            </SectionIntro>

            <div
              className={[
                "mt-12 grid gap-4 md:grid-cols-[0.85fr_1.15fr]",
                "transition-all duration-700 delay-200",
                capabilitiesVisible ? "translate-y-0 opacity-100" : "translate-y-5 opacity-0",
              ].join(" ")}
            >
              {/* Capability navigation */}
              <div className="space-y-2">
                <CapabilitySelector icon={<Search size={17} />} title="Research discovery" description="Find what matters." active={activeCapability === 0} onClick={() => selectCapability(0)} />
                <CapabilitySelector icon={<BookOpen size={17} />} title="Source-grounded AI" description="Understand your material." active={activeCapability === 1} onClick={() => selectCapability(1)} />
                <CapabilitySelector icon={<Code2 size={17} />} title="Cross-source thinking" description="Connect research and implementation." active={activeCapability === 2} onClick={() => selectCapability(2)} />
              </div>

              {/* Capability preview — the signature connection diagram.
                  Announced only once the visitor drives it, not on autoplay. */}
              <div
                aria-live={autoplay ? "off" : "polite"}
                className="relative min-h-[300px] rounded-2xl border border-[var(--line)] bg-[var(--paper-dim)]"
              >
                <CornerBrackets color="var(--cyan)" size={16} inset={0} />
                <div className="h-full overflow-hidden rounded-2xl p-6 sm:p-8">
                  <CapabilityPreview active={activeCapability} visible={capabilitiesVisible} />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ======================================================
            SOURCES
        ====================================================== */}

        <section className="border-b border-[var(--line)]">
          <div className="mx-auto max-w-7xl px-6 py-16 lg:px-8 lg:py-20">
            <div className="rounded-2xl border border-[var(--line)] bg-[var(--paper-dim)] p-7 sm:p-10">
              <div className="flex flex-col gap-8 lg:flex-row lg:items-center lg:justify-between">
                <div className="max-w-md">
                  <h2 className="text-balance font-[family-name:var(--font-display)] text-2xl font-semibold tracking-[-0.02em] sm:text-[28px]">
                    Keep everything together.
                  </h2>
                  <p className="mt-3 text-sm leading-6 text-[var(--ink-soft)]">
                    Bring together the material that helps you understand your
                    problem and keep your research organized as it grows.
                  </p>
                </div>

                <ul aria-label="Supported sources" className="flex flex-wrap gap-2 lg:max-w-[460px] lg:justify-end">
                  <SourceBadge icon={<FileText size={14} />} label="PDF, DOCX, XLSX, PPTX" />
                  <SourceBadge icon={<BookOpen size={14} />} label="Publications" />
                  <SourceBadge brand="arxiv" label="arXiv" />
                  <SourceBadge brand="github" label="GitHub" />
                  <SourceBadge brand="huggingface" label="Hugging Face" />
                </ul>
              </div>
            </div>
          </div>
        </section>

        {/* ======================================================
            FINAL CTA
        ====================================================== */}

        <section>
          <div className="mx-auto max-w-3xl px-6 py-20 text-center lg:px-8 lg:py-28">
            <BujhaMark title="" className="mx-auto h-14 w-14" />

            <h2 className="mt-7 text-balance font-[family-name:var(--font-display)] text-3xl font-semibold tracking-[-0.025em] sm:text-[44px] sm:leading-[1.05]">
              Start with your research.
            </h2>

            <p className="mx-auto mt-4 max-w-xl text-pretty text-base leading-7 text-[var(--ink-soft)]">
              Explore the workspace first. Create an account when you're ready
              to keep going.
            </p>

            <button onClick={onTryDemo} className={`${PRIMARY_BUTTON} mt-8 px-5 py-3`}>
              Try the demo
              <ArrowRight size={16} className="transition-transform duration-200 group-hover:translate-x-0.5" />
            </button>

            <div className="mt-5 flex items-center justify-center gap-2 font-[family-name:var(--font-mono)] text-[11px] text-[var(--muted)]">
              <Check size={13} />
              No account required
            </div>
          </div>
        </section>
      </main>

      {/* ========================================================
          FOOTER
      ======================================================== */}

      <footer className="border-t border-[var(--line)]">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-6 py-6 sm:flex-row sm:items-center sm:justify-between lg:px-8">
          <div className="flex items-center gap-1.5">
            <BujhaMark title="" className="h-6 w-6" />
            <span className="font-[family-name:var(--font-display)] text-[13px] font-semibold tracking-[-0.01em]">Bujha AI</span>
          </div>
          <p className="text-[13px] text-[var(--ink-soft)]">
            Designed and built by{" "}
            <a
              href="https://github.com/madaneeyy"
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-[var(--ink)] underline decoration-[var(--line)] underline-offset-4 transition-colors hover:decoration-[var(--accent)]"
            >
              Madan Pandey
            </a>
          </p>
          <div className="flex items-center gap-4 font-[family-name:var(--font-mono)] text-[11px] text-[var(--muted)]">
            <a
              href="https://github.com/madaneeyy/bujha-ai"
              target="_blank"
              rel="noopener noreferrer"
              className="transition-colors hover:text-[var(--ink)]"
            >
              Source on GitHub
            </a>
            <span aria-hidden="true">·</span>
            <span>Research, understood.</span>
          </div>
        </div>
      </footer>

      {/* ========================================================
          GLOBAL STYLES
      ======================================================== */}

      <style>{`
        @keyframes fadeUp {
          from { opacity: 0; transform: translateY(14px); }
          to { opacity: 1; transform: translateY(0); }
        }
        @keyframes fadeIn {
          from { opacity: 0; }
          to { opacity: 1; }
        }
        @keyframes previewIn {
          from { opacity: 0; transform: translateY(22px) scale(0.985); }
          to { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes travel {
          0% { left: -10%; }
          100% { left: 110%; }
        }
        @keyframes dashFlow {
          to { stroke-dashoffset: -24; }
        }
        @keyframes pulseRing {
          0%, 100% { opacity: 0.35; transform: scale(1); }
          50% { opacity: 0.9; transform: scale(1.12); }
        }
      `}</style>
    </div>
  );
}

/* ============================================================
   SMALL UI COMPONENTS
   ============================================================ */

function CornerBrackets({
  color,
  size = 16,
  inset = -1,
}: {
  color: string;
  size?: number;
  /** Distance the bracket sits from the parent's edge. Use 0+ when the
   *  parent (or a sibling) clips with overflow-hidden + rounded corners,
   *  so the bracket isn't cut off by the curve. */
  inset?: number;
}) {
  const base = "pointer-events-none absolute border-current";
  return (
    <div style={{ color }} className="absolute inset-0 z-10">
      <span className={base} style={{ top: inset, left: inset, width: size, height: size, borderTop: "2px solid", borderLeft: "2px solid" }} />
      <span className={base} style={{ top: inset, right: inset, width: size, height: size, borderTop: "2px solid", borderRight: "2px solid" }} />
      <span className={base} style={{ bottom: inset, left: inset, width: size, height: size, borderBottom: "2px solid", borderLeft: "2px solid" }} />
      <span className={base} style={{ bottom: inset, right: inset, width: size, height: size, borderBottom: "2px solid", borderRight: "2px solid" }} />
    </div>
  );
}

const REVEAL = "transition-[opacity,transform] duration-700 ease-[cubic-bezier(0.16,1,0.3,1)]";

function SectionIntro({ title, children, visible }: { title: string; children: ReactNode; visible: boolean }) {
  const state = visible ? "translate-y-0 opacity-100" : "translate-y-4 opacity-0";
  return (
    <div className="max-w-xl">
      <h2
        className={`text-balance font-[family-name:var(--font-display)] text-3xl font-semibold tracking-[-0.025em] sm:text-[40px] sm:leading-[1.08] ${REVEAL} ${state}`}
      >
        {title}
      </h2>
      <p className={`mt-4 text-pretty text-base leading-7 text-[var(--ink-soft)] delay-100 ${REVEAL} ${state}`}>
        {children}
      </p>
    </div>
  );
}

interface MiniNavProps {
  icon: ReactNode;
  label: string;
  active?: boolean;
}

function MiniNav({ icon, label, active = false }: MiniNavProps) {
  return (
    <div
      className={[
        "flex items-center gap-2 rounded-md px-2.5 py-2",
        "text-[10px] font-medium transition-colors duration-200",
        active ? "bg-[var(--paper)] text-[var(--ink)] shadow-sm" : "text-[var(--muted)]",
      ].join(" ")}
    >
      <span className="text-[var(--ink-soft)]">{icon}</span>
      {label}
    </div>
  );
}

interface MetricProps {
  value: string;
  label: string;
}

function Metric({ value, label }: MetricProps) {
  return (
    <div className="px-4 py-4">
      <p className="font-[family-name:var(--font-display)] text-lg font-semibold tracking-tight">{value}</p>
      <p className="mt-0.5 font-[family-name:var(--font-mono)] text-[10px] text-[var(--muted)]">{label}</p>
    </div>
  );
}

interface SourceRowProps {
  icon?: ReactNode;
  brand?: BrandSource;
  title: string;
  meta: string;
}

function SourceRow({ icon, brand, title, meta }: SourceRowProps) {
  return (
    <div className="flex items-center gap-3 border-b border-[var(--line-soft)] px-4 py-3 last:border-b-0">
      <div
        className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-md ${
          brand ? SOURCE_TILE[brand] : "bg-[var(--paper-dim)] text-[var(--ink-soft)]"
        }`}
      >
        {brand ? <SourceLogo source={brand} size={14} /> : icon}
      </div>
      <div className="min-w-0">
        <p className="truncate text-[10px] font-medium text-[var(--ink)]">{title}</p>
        <p className="mt-0.5 font-[family-name:var(--font-mono)] text-[9px] text-[var(--muted)]">{meta}</p>
      </div>
    </div>
  );
}

interface WorkflowStepProps {
  number: string;
  title: string;
  description: string;
  visible: boolean;
  delay: string;
}

function WorkflowStep({ number, title, description, visible, delay }: WorkflowStepProps) {
  return (
    <div
      style={{ transitionDelay: delay }}
      className={`relative ${REVEAL} ${visible ? "translate-y-0 opacity-100" : "translate-y-6 opacity-0"}`}
    >
      <div className="relative z-10 flex h-10 w-10 items-center justify-center rounded-md border border-[var(--line)] bg-[var(--paper)] font-[family-name:var(--font-mono)] text-[11px] font-semibold tabular-nums text-[var(--ink-soft)] shadow-sm">
        {number}
      </div>
      <h3 className="mt-5 font-[family-name:var(--font-display)] text-lg font-semibold tracking-[-0.01em]">{title}</h3>
      <p className="mt-1.5 max-w-xs text-sm leading-6 text-[var(--ink-soft)]">{description}</p>
    </div>
  );
}

interface CapabilitySelectorProps {
  icon: ReactNode;
  title: string;
  description: string;
  active: boolean;
  onClick: () => void;
}

function CapabilitySelector({ icon, title, description, active, onClick }: CapabilitySelectorProps) {
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      className={[
        "group w-full rounded-xl border p-4 text-left transition-[border-color,background-color,box-shadow] duration-300",
        active ? "border-[var(--accent)]/40 bg-[var(--paper)] shadow-sm" : "border-transparent bg-transparent hover:border-[var(--line)] hover:bg-[var(--paper-dim)]",
        FOCUS,
      ].join(" ")}
    >
      <div className="flex items-start gap-3">
        <div
          className={[
            "flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-colors duration-300",
            active ? "bg-[var(--accent)] text-[var(--paper)]" : "bg-[var(--paper-dim)] text-[var(--ink-soft)] group-hover:bg-[var(--paper)]",
          ].join(" ")}
        >
          {icon}
        </div>
        <div>
          <p className="text-sm font-semibold">{title}</p>
          <p className="mt-1 text-xs leading-5 text-[var(--ink-soft)]">{description}</p>
        </div>
      </div>
    </button>
  );
}

interface CapabilityPreviewProps {
  active: number;
  visible: boolean;
}

// All positions share one 0–100 coordinate space that maps 1:1 to percentages,
// so the SVG paths and the HTML icon overlays always line up regardless of
// the container's actual pixel aspect ratio (see preserveAspectRatio="none" below).
const ICON_LEFT = 10; // % — left edge of each source icon
const ICON_SIZE = 15; // % — icon box width/height, used to start the line at its edge
const HUB_X = 84; // % — x position of the central "answer" node
const HUB_Y = 50; // % — y position of the central "answer" node

const NODES = [
  { key: "papers", label: "Papers", icon: FileText, top: 15 },
  { key: "repos", label: "Repos", icon: Code2, top: 50 },
  { key: "docs", label: "Docs", icon: BookOpen, top: 85 },
];

function CapabilityPreview({ active, visible }: CapabilityPreviewProps) {
  const previews = [
    { eyebrow: "DISCOVER", title: "Find the sources that matter.", description: "Search across research and collect useful material into one focused workspace.", glow: 0 },
    { eyebrow: "UNDERSTAND", title: "Ask questions grounded in your sources.", description: "Get answers based on the documents and repositories you've actually collected.", glow: 2 },
    { eyebrow: "CONNECT", title: "Understand how ideas connect.", description: "Compare research with implementations and reason across multiple sources.", glow: -1 },
  ];
  const preview = previews[active];

  return (
    <div
      className={[
        "flex h-full flex-col gap-8 sm:flex-row sm:items-center",
        "transition-all duration-700",
        visible ? "translate-y-0 opacity-100" : "translate-y-5 opacity-0",
      ].join(" ")}
    >
      {/* Diagram — a single 0–100 coordinate space shared by the SVG lines
          and the HTML icon overlays, stretched to fill the box exactly
          (preserveAspectRatio="none") so nothing drifts out of alignment. */}
      <div aria-hidden className="relative h-44 w-full max-w-[200px] shrink-0 sm:h-full sm:w-44 sm:max-w-none">
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="absolute inset-0 h-full w-full overflow-visible"
        >
          {NODES.map((node, i) => {
            const isGlowing = preview.glow === -1 || preview.glow === i;
            const startX = ICON_LEFT + ICON_SIZE;
            const midX = (startX + HUB_X) / 2;
            return (
              <path
                key={node.key}
                d={`M ${startX} ${node.top} C ${midX} ${node.top}, ${midX} ${HUB_Y}, ${HUB_X} ${HUB_Y}`}
                fill="none"
                stroke={isGlowing ? "var(--accent)" : "var(--line)"}
                strokeWidth={isGlowing ? 1.4 : 1}
                strokeLinecap="round"
                strokeDasharray="3 4"
                vectorEffect="non-scaling-stroke"
                style={{
                  animation: isGlowing ? "dashFlow 0.9s linear infinite" : undefined,
                  transition: "stroke 0.4s ease, stroke-width 0.4s ease",
                }}
              />
            );
          })}

          {/* Connect view also traces the source-to-source relationships,
              since that capability is specifically about cross-source links. */}
          {preview.glow === -1 && (
            <path
              d={`M ${ICON_LEFT + ICON_SIZE} ${NODES[0].top} L ${ICON_LEFT + ICON_SIZE} ${NODES[2].top}`}
              fill="none"
              stroke="var(--cyan)"
              strokeWidth={1}
              strokeLinecap="round"
              strokeDasharray="1 4"
              vectorEffect="non-scaling-stroke"
              opacity={0.7}
            />
          )}
        </svg>

        {NODES.map((node, i) => {
          const Icon = node.icon;
          const isGlowing = preview.glow === -1 || preview.glow === i;
          return (
            <div
              key={node.key}
              className="absolute flex -translate-y-1/2 items-center gap-1.5"
              style={{ left: `${ICON_LEFT}%`, top: `${node.top}%` }}
            >
              <div
                className="flex h-7 w-7 items-center justify-center rounded-md border bg-[var(--paper)] shadow-sm transition-all duration-300"
                style={{
                  borderColor: isGlowing ? "var(--accent)" : "var(--line)",
                  color: isGlowing ? "var(--accent)" : "var(--ink-soft)",
                }}
              >
                <Icon size={12} />
              </div>
            </div>
          );
        })}

        {/* Answer node */}
        <div
          className="absolute flex -translate-x-1/2 -translate-y-1/2 items-center justify-center"
          style={{ left: `${HUB_X}%`, top: `${HUB_Y}%` }}
        >
          <span className="absolute h-9 w-9 rounded-full bg-[var(--accent)]/25 [animation:pulseRing_2.4s_ease-in-out_infinite]" />
          <div className="relative flex h-8 w-8 items-center justify-center rounded-full bg-[var(--ink)] text-[var(--paper)] shadow-sm">
            <MessageSquare size={13} />
          </div>
        </div>
      </div>

      {/* Text */}
      <div className="min-w-0">
        <div className="flex items-center justify-between gap-4 sm:justify-start">
          <span className="font-[family-name:var(--font-mono)] text-[10px] font-semibold uppercase tracking-[0.16em] text-[var(--accent)]">
            {preview.eyebrow}
          </span>
          <span className="font-[family-name:var(--font-mono)] text-[10px] text-[var(--muted)] sm:ml-3">0{active + 1} / 03</span>
        </div>
        <h3 className="mt-4 font-[family-name:var(--font-display)] text-xl font-semibold tracking-[-0.02em] text-[var(--ink)] sm:text-2xl">
          {preview.title}
        </h3>
        <p className="mt-3 max-w-md text-sm leading-6 text-[var(--ink-soft)]">{preview.description}</p>

        <div className="mt-6 h-px w-full max-w-[220px] bg-[var(--line)]">
          <div
            className="h-px bg-[var(--accent)] transition-all duration-700"
            style={{ width: `${((active + 1) / 3) * 100}%` }}
          />
        </div>
      </div>
    </div>
  );
}

interface SourceBadgeProps {
  icon?: ReactNode;
  brand?: BrandSource;
  label: string;
}

/** A static label for a supported source: not interactive, so no hover. */
function SourceBadge({ icon, brand, label }: SourceBadgeProps) {
  return (
    <li className="flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--paper)] py-2 pl-2 pr-3.5">
      <span
        aria-hidden
        className={`flex h-6 w-6 items-center justify-center rounded-md ${
          brand ? SOURCE_TILE[brand] : "bg-[var(--paper-dim)] text-[var(--ink-soft)]"
        }`}
      >
        {brand ? <SourceLogo source={brand} size={13} /> : icon}
      </span>
      <span className="text-[13px] font-medium text-[var(--ink)]">{label}</span>
    </li>
  );
}