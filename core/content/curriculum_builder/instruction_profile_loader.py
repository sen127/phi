import os
import yaml
import hashlib
from typing import Dict, Any, Optional
from .instruction_profiles import InstructionProfile, SemanticCriticProfile

# Cache loaded profiles for immutable re-use in a run
_PROFILE_CACHE = {}

def get_profile_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "instruction_profiles")

def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def load_profile(profile_id: str, version: str = "v1") -> Any:
    cache_key = (profile_id, version)
    if cache_key in _PROFILE_CACHE:
        return _PROFILE_CACHE[cache_key]
        
    profile_dir = get_profile_dir()
    filename = f"{profile_id}_{version}.yaml"
    filepath = os.path.join(profile_dir, filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Instruction profile file not found: {filepath}")
        
    with open(filepath, "r", encoding="utf-8") as f:
        raw_content = f.read()
        
    content_hash = compute_content_hash(raw_content)
    
    try:
        data = yaml.safe_load(raw_content)
    except Exception as e:
        raise ValueError(f"Malformed instruction profile YAML at {filepath}: {str(e)}")
        
    if not isinstance(data, dict):
        raise ValueError(f"Malformed instruction profile structure: expected dictionary in {filepath}")
        
    # Validate required fields
    if "profile_id" not in data or "version" not in data:
        raise ValueError(f"Missing required fields ('profile_id', 'version') in {filepath}")
        
    if data["profile_id"] != profile_id:
        raise ValueError(f"Profile ID mismatch: expected '{profile_id}', got '{data['profile_id']}' in {filepath}")
        
    if "dimensions" in data:
        # Critic profile
        profile = SemanticCriticProfile(
            profile_id=data["profile_id"],
            version=data["version"],
            description=data.get("description", ""),
            dimensions=data.get("dimensions", {}),
            content_hash=content_hash
        )
    else:
        # Instruction profile
        requirements = list(data.get("requirements", []))
        
        # Check extends
        extends = data.get("extends")
        if extends:
            base_profile = load_profile(extends, version)
            requirements = base_profile.requirements + requirements
            
        profile = InstructionProfile(
            profile_id=data["profile_id"],
            version=data["version"],
            description=data.get("description", ""),
            requirements=requirements,
            extends=extends,
            content_hash=content_hash
        )
        
    _PROFILE_CACHE[cache_key] = profile
    return profile

def clear_profile_cache():
    _PROFILE_CACHE.clear()
