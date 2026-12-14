import axios from "axios";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") ||
  "http://localhost:8000/api/v1";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
});

export type VerificationStatus =
  | "verified_by_code"
  | "discovered_in_code"
  | "resume_only";

export interface MergedSkill {
  skill_id: string;
  display_name: string;
  category: string;
  resume_confidence: number;
  ast_confidence: number;
  merged_confidence: number;
  verification_status: VerificationStatus;
  evidence: string[];
}

export interface StudentProfileDocument {
  student_id: string;
  github_username: string | null;
  candidate_name: string | null;
  target_role: string | null;
  summary: string;
  education: string[];
  projects: string[];
  skills: MergedSkill[];
  analyzed_repositories: string[];
  updated_at: string;
}

export interface IndexJobRequest {
  role_id: string;
  role_title: string;
  job_description: string;
  company?: string;
  namespace?: string;
}

export interface UpsertedSkillVector {
  vector_id: string;
  skill_id: string;
  skill_name: string;
  category: string;
  requirement_level: string;
  importance_weight: number;
  embedding_dimension: number;
}

export interface IndustryIngestionResult {
  role_id: string;
  role_title: string;
  company: string | null;
  namespace: string;
  extracted_count: number;
  upserted_count: number;
  embedding_model: string;
  skills: UpsertedSkillVector[];
}

export interface VerifiedResource {
  title: string;
  url: string;
  provider: string;
  resource_type: string;
}

export interface RoadmapStep {
  order: number;
  phase: number;
  skill_id: string;
  display_name: string;
  category: string;
  estimated_hours: number;
  prerequisites: string[];
  completed_prerequisites: string[];
  is_critical_path: boolean;
  priority: string;
  resources: VerifiedResource[];
}

export interface RoadmapEdge {
  source: string;
  target: string;
}

export interface LearningRoadmap {
  is_acyclic: boolean;
  target_skills: string[];
  ordered_steps: RoadmapStep[];
  phases: Record<string, string[]>;
  edges: RoadmapEdge[];
  critical_path: string[];
  total_estimated_hours: number;
}

export interface SkillGapItem {
  skill_id: string;
  skill_name: string;
  category: string;
  requirement_level: string;
  importance_weight: number;
  semantic_similarity: number;
  student_confidence: number;
  effective_coverage: number;
  gap_severity: number;
  priority: "critical" | "moderate";
}

export interface MentorGapAnalysisResult {
  student_id: string;
  target_role_id: string;
  similarity_threshold: number;
  coverage_threshold: number;
  overall_readiness_score: number;
  matched_skills: string[];
  critical_gaps: SkillGapItem[];
  moderate_gaps: SkillGapItem[];
  roadmap: LearningRoadmap;
}

export interface GenerateRoadmapRequest {
  student_id: string;
  target_role_id: string;
  namespace?: string;
  top_k?: number;
  similarity_threshold?: number;
  coverage_threshold?: number;
}

export interface HealthResponse {
  status: string;
  service: string;
  environment: string;
}

export async function analyzeStudentProfile(
  formData: FormData
): Promise<StudentProfileDocument> {
  const response = await apiClient.post<StudentProfileDocument>(
    "/profile/analyze",
    formData,
    {
      headers: { "Content-Type": "multipart/form-data" },
    }
  );
  return response.data;
}

export async function getStudentProfile(
  studentId: string
): Promise<StudentProfileDocument> {
  const response = await apiClient.get<StudentProfileDocument>(
    `/profile/${encodeURIComponent(studentId)}`
  );
  return response.data;
}

export async function indexJobRequirements(
  payload: IndexJobRequest
): Promise<IndustryIngestionResult> {
  const response = await apiClient.post<IndustryIngestionResult>(
    "/market/index-job",
    payload
  );
  return response.data;
}

export async function generateRoadmap(
  payload: GenerateRoadmapRequest
): Promise<MentorGapAnalysisResult> {
  const response = await apiClient.post<MentorGapAnalysisResult>(
    "/roadmap/generate",
    payload
  );
  return response.data;
}

export async function checkBackendHealth(): Promise<HealthResponse> {
  const rootUrl = API_BASE_URL.replace(/\/api\/v1$/, "");
  const response = await axios.get<HealthResponse>(`${rootUrl}/health`, {
    timeout: 5000,
  });
  return response.data;
}

export function extractApiErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail = (err.response?.data as { detail?: unknown } | undefined)
      ?.detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (err.message) {
      return err.message;
    }
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "An unexpected API error occurred.";
}
