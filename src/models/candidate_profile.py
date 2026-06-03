"""CandidateProfile data model."""

from typing import Optional
from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    """Represents a candidate profile for semantic matching."""
    
    candidate_id: str = Field(..., description="Unique candidate ID")
    name: str = Field(..., description="Candidate name")
    summary: str = Field(..., description="Professional summary")
    experience: str = Field(..., description="Work experience")
    skills: str = Field(..., description="Skills and competencies")
    education: str = Field(..., description="Educational background")
    certifications: Optional[str] = None
    languages: Optional[str] = None
    desired_roles: Optional[str] = None
    
    def get_full_text(self) -> str:
        """Combine all textual information for embedding."""
        parts = [
            f"Name: {self.name}",
            f"Summary: {self.summary}",
            f"Experience: {self.experience}",
            f"Skills: {self.skills}",
            f"Education: {self.education}",
        ]
        if self.certifications:
            parts.append(f"Certifications: {self.certifications}")
        if self.languages:
            parts.append(f"Languages: {self.languages}")
        if self.desired_roles:
            parts.append(f"Desired Roles: {self.desired_roles}")
        return " | ".join(parts)
