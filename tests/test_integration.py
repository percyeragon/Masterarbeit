"""Integration tests for the semantic matching system."""

import pytest
from src.models import JobPosting, CandidateProfile
from src.services import MatchingService


@pytest.fixture
def sample_job():
    """Create sample job posting."""
    return JobPosting(
        job_id="job_001",
        title="Senior Data Scientist",
        company="Tech Corp",
        description="Build ML models for production systems",
        requirements="5+ years Python, ML, Deep Learning, SQL, Statistics",
        location="Berlin",
        contract_type="full-time",
        benefits="Remote work, Health insurance",
        salary_range="€80,000 - €120,000"
    )


@pytest.fixture
def sample_candidates():
    """Create sample candidate profiles."""
    return [
        CandidateProfile(
            candidate_id="cand_001",
            name="Alice Johnson",
            summary="Senior Data Scientist with 7 years experience",
            experience="7 years ML at BigTech, 2 years StartUp",
            skills="Python, TensorFlow, PyTorch, SQL, Statistics, AWS",
            education="MSc Computer Science",
            certifications="TensorFlow Certified",
            languages="English, German"
        ),
        CandidateProfile(
            candidate_id="cand_002",
            name="Bob Smith",
            summary="Junior Python Developer",
            experience="3 years Backend Python",
            skills="Python, Django, SQL, Basic Statistics",
            education="BSc Mathematics"
        ),
        CandidateProfile(
            candidate_id="cand_003",
            name="Carol Williams",
            summary="ML Engineer with CV and NLP focus",
            experience="6 years ML, 4 years Computer Vision, 2 years NLP",
            skills="Python, PyTorch, TensorFlow, OpenCV, NLP, Docker",
            education="PhD Machine Learning"
        )
    ]


class TestMatchingService:
    """Integration tests for MatchingService."""
    
    def test_index_and_search(self, sample_job, sample_candidates):
        """Test indexing candidates and searching."""
        service = MatchingService()
        service.index_candidates(sample_candidates)
        
        results = service.find_matching_candidates(sample_job, top_k=3)
        
        assert len(results) == 3
        assert all(isinstance(r[0], CandidateProfile) for r in results)
        assert all(isinstance(r[1], float) for r in results)
        
        # Best match should be Alice (senior with relevant skills)
        best_candidate, score = results[0]
        assert best_candidate.candidate_id == "cand_001"
        assert score > 0
    
    def test_find_matching_jobs(self, sample_job, sample_candidates):
        """Test finding matching jobs for a candidate."""
        service = MatchingService()
        alice = sample_candidates[0]
        
        results = service.find_matching_jobs(alice, [sample_job], top_k=1)
        
        assert len(results) == 1
        job, score = results[0]
        assert job.job_id == "job_001"
        assert score > 0
