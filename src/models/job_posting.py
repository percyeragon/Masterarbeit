"""JobPosting data model."""

from typing import Optional
from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    """Represents a job posting for semantic matching."""
    
    job_id: str = Field(..., description="Unique job ID")
    title: str = Field(..., description="Job title")
    company: str = Field(..., description="Company name")
    description: str = Field(..., description="Job description")
    requirements: str = Field(..., description="Required skills and qualifications")
    location: str = Field(..., description="Job location")
    contract_type: str = Field("full-time", description="Contract type")
    benefits: Optional[str] = None
    salary_range: Optional[str] = None
    
    def get_full_text(self) -> str:
        """Combine all textual information for embedding."""
        parts = [
            f"Title: {self.title}",
            f"Company: {self.company}",
            f"Description: {self.description}",
            f"Requirements: {self.requirements}",
            f"Location: {self.location}",
            f"Contract: {self.contract_type}",
        ]
        if self.benefits:
            parts.append(f"Benefits: {self.benefits}")
        if self.salary_range:
            parts.append(f"Salary: {self.salary_range}")
        return " | ".join(parts)
