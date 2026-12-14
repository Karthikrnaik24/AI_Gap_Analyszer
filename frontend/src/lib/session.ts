import type {
  MentorGapAnalysisResult,
  StudentProfileDocument,
} from "@/lib/api";

const STORAGE_KEY = "skill_gap_analyzer_session_v1";

export interface AnalyzerSession {
  studentId: string;
  targetRoleId: string;
  profile: StudentProfileDocument | null;
  analysis: MentorGapAnalysisResult | null;
}

export function loadSession(): AnalyzerSession {
  if (typeof window === "undefined") {
    return { studentId: "", targetRoleId: "", profile: null, analysis: null };
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return { studentId: "", targetRoleId: "", profile: null, analysis: null };
    }
    const parsed = JSON.parse(raw) as Partial<AnalyzerSession>;
    return {
      studentId: parsed.studentId ?? "",
      targetRoleId: parsed.targetRoleId ?? "",
      profile: parsed.profile ?? null,
      analysis: parsed.analysis ?? null,
    };
  } catch {
    return { studentId: "", targetRoleId: "", profile: null, analysis: null };
  }
}

export function saveSession(session: AnalyzerSession): void {
  if (typeof window === "undefined") {
    return;
  }
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
}
