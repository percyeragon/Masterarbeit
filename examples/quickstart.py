"""
Quick Start Example: Semantic Matching Pipeline
================================================

Demonstrates how to use the semantic matching pipeline to find the best matching candidates for a job.
"""

import sys
from pathlib import Path

# Add parent directory to path so we can import src module
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import JobPosting, CandidateProfile
from src.services import MatchingService


def main():
    # Step 1: Create sample job posting
    job = JobPosting(
        job_id="job_001",
        title="Senior Data Scientist",
        company="Tech Corp",
        description="We are looking for an experienced Data Scientist to build ML systems for production. You'll work with large-scale datasets and develop cutting-edge machine learning models.",
        requirements="5+ years experience with Python, Machine Learning, Deep Learning, SQL, Statistics, experience with distributed systems is a plus",
        location="Berlin, Germany",
        contract_type="full-time",
        benefits="Remote work, Health insurance, Professional development budget, 30 days PTO",
        salary_range="€80,000 - €120,000"
    )
    
    # Step 2: Create sample candidates
    candidates = [
        CandidateProfile(
            candidate_id="cand_001",
            name="Alice Johnson",
            summary="Senior Data Scientist with 7 years experience in ML and Deep Learning",
            experience="7 years at BigTech building production ML pipelines, 2 years at StartUp leading ML initiatives",
            skills="Python, TensorFlow, PyTorch, SQL, Statistics, Kubernetes, AWS, Spark",
            education="MSc in Computer Science from TU Berlin",
            certifications="TensorFlow Developer Certificate, AWS ML Specialty Certificate",
            languages="English, German",
            desired_roles="Senior Data Scientist, ML Engineer, Principal ML Engineer"
        ),
        CandidateProfile(
            candidate_id="cand_002",
            name="Bob Smith",
            summary="Junior Python Developer transitioning to Data Science",
            experience="3 years as Backend Developer with Python at Web StartUp",
            skills="Python, Django, SQL, Basic Statistics, HTML/CSS",
            education="BSc in Mathematics",
            languages="English"
        ),
        CandidateProfile(
            candidate_id="cand_003",
            name="Carol Williams",
            summary="ML Engineer with focus on Computer Vision and NLP",
            experience="6 years in ML and Data Science, 4 years specialized in Computer Vision, 2 years in NLP",
            skills="Python, PyTorch, TensorFlow, OpenCV, NLTK, SQL, Docker, Kubernetes",
            education="PhD in Machine Learning from Stanford",
            languages="English, Spanish, French",
            desired_roles="ML Engineer, Senior Data Scientist"
        ),
        CandidateProfile(
            candidate_id="cand_004",
            name="David Brown",
            summary="Data Engineer with some ML experience",
            experience="5 years Data Engineering, 1 year ML projects",
            skills="Python, SQL, Spark, Hadoop, Kafka, Basic Machine Learning",
            education="BSc Computer Science",
            languages="English"
        )
    ]
    
    # Step 3: Initialize matching service and index candidates
    print("=" * 60)
    print("SEMANTIC MATCHING PIPELINE - QUICK START")
    print("=" * 60)
    print("\n1. Initializing Matching Service...")
    print("   - Loading Sentence-Transformers model...")
    print("   - Setting up hybrid retrieval (Dense + Sparse)...\n")
    
    service = MatchingService(alpha=0.5)  # 50% dense, 50% sparse
    
    print("2. Indexing candidates...")
    print(f"   - Embedding {len(candidates)} candidates...")
    service.index_candidates(candidates)
    print("   ✓ Candidates indexed successfully\n")
    
    # Step 4: Find matching candidates for the job
    print("3. Finding matching candidates for job posting...")
    print(f"   Job: {job.title} at {job.company}")
    print(f"   Location: {job.location}\n")
    
    top_matches = service.find_matching_candidates(job, top_k=4)
    
    print("   Top Matching Candidates:")
    print("   " + "-" * 56)
    for rank, (candidate, score) in enumerate(top_matches, 1):
        print(f"   {rank}. {candidate.name:20} | Score: {score:.4f}")
        print(f"      Summary: {candidate.summary[:50]}...")
        print()
    
    # Step 5: Find matching jobs for a candidate
    print("\n4. Finding matching jobs for Alice Johnson...")
    print("   " + "-" * 56)
    
    alice = candidates[0]
    job_matches = service.find_matching_jobs(alice, [job], top_k=1)
    
    for rank, (matched_job, score) in enumerate(job_matches, 1):
        print(f"   {rank}. {matched_job.title} at {matched_job.company}")
        print(f"      Score: {score:.4f}")
        print(f"      Salary: {matched_job.salary_range}")
    
    print("\n" + "=" * 60)
    print("Pipeline execution completed successfully! ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
