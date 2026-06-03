#!/usr/bin/env python3
"""Test script to verify imports work correctly."""
import sys
sys.path.insert(0, '/home/beichew/github-repos/Masterarbeit')

try:
    from src.models import JobPosting, CandidateProfile
    print("✓ Successfully imported JobPosting and CandidateProfile")
    
    from src.services import MatchingService
    print("✓ Successfully imported MatchingService")
    
    print("\n✅ All imports working! The module path issue is resolved.")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)
