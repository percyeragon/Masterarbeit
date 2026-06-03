"""Matching service orchestrating the semantic search pipeline."""

from typing import List, Tuple
from loguru import logger

from src.models import JobPosting, CandidateProfile
from src.pipelines import EmbeddingPipeline
from src.retrieval import HybridRetrieval


class MatchingService:
    """Service orchestrating complete matching pipeline."""
    
    def __init__(self, model_name: str = "sentence-transformers/multilingual-e5-base", alpha: float = 0.5):
        """Initialize matching service."""
        self.embedding_pipeline = EmbeddingPipeline(model_name)
        self.retriever = HybridRetrieval(alpha=alpha)
        self.candidates = {}
        self.candidate_ids = []
        self.candidate_texts = []
        self.candidate_embeddings = None
        logger.info("MatchingService initialized")
    
    def index_candidates(self, candidates: List[CandidateProfile]) -> None:
        """Index candidate profiles for searching."""
        logger.info(f"Indexing {len(candidates)} candidates")
        
        self.candidates = {c.candidate_id: c for c in candidates}
        
        candidate_ids, embeddings = self.embedding_pipeline.embed_candidate_profiles(candidates)
        self.candidate_ids = candidate_ids
        self.candidate_embeddings = embeddings
        self.candidate_texts = [c.get_full_text() for c in candidates]
        
        self.retriever.build_index(candidate_ids, embeddings, self.candidate_texts)
        logger.info(f"Indexed {len(candidates)} candidates successfully")
    
    def find_matching_candidates(self, job: JobPosting, top_k: int = 5) -> List[Tuple[CandidateProfile, float]]:
        """Find top-k best matching candidates for a job posting."""
        if not self.candidates:
            raise ValueError("No candidates indexed. Call index_candidates() first.")
        
        job_id, job_embedding = self.embedding_pipeline.embed_job_posting(job)
        job_text = job.get_full_text()
        
        results = self.retriever.search(job_embedding, job_text, top_k=top_k)
        
        matching_candidates = [
            (self.candidates[cand_id], float(score)) 
            for cand_id, score in results
        ]
        
        return matching_candidates
    
    def find_matching_jobs(self, candidate: CandidateProfile, jobs: List[JobPosting], top_k: int = 5) -> List[Tuple[JobPosting, float]]:
        """Find top-k best matching jobs for a candidate."""
        job_ids = [j.job_id for j in jobs]
        job_ids_result, job_embeddings = self.embedding_pipeline.embed_job_postings(jobs)
        job_texts = [j.get_full_text() for j in jobs]
        
        retriever = HybridRetrieval(alpha=self.retriever.alpha)
        retriever.build_index(job_ids_result, job_embeddings, job_texts)
        
        cand_id, cand_embedding = self.embedding_pipeline.embed_candidate_profile(candidate)
        cand_text = candidate.get_full_text()
        
        results = retriever.search(cand_embedding, cand_text, top_k=top_k)
        
        job_dict = {j.job_id: j for j in jobs}
        matching_jobs = [
            (job_dict[job_id], float(score)) 
            for job_id, score in results
        ]
        
        return matching_jobs
